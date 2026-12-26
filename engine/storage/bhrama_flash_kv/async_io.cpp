#include "async_io.hpp"

#include <chrono>
#include <cstring>

namespace bhrama::flash_kv {

AsyncIOScheduler::AsyncIOScheduler(SSDStorageBackend& ssd) : ssd_(ssd) {}

AsyncIOScheduler::~AsyncIOScheduler() {
    shutdown();
}

bool AsyncIOScheduler::initialize(const AsyncIOConfig& cfg) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (running_) return true;
    cfg_ = cfg;
    if (cfg_.worker_count == 0) cfg_.worker_count = 1;
    if (cfg_.max_queue_size == 0) cfg_.max_queue_size = 1;

    stopping_ = false;
    running_ = true;
    stats_ = AsyncIOStats{};
    read_count_ = 0;
    write_count_ = 0;
    total_read_ms_ = 0.0;
    total_write_ms_ = 0.0;

    workers_.reserve(cfg_.worker_count);
    for (size_t i = 0; i < cfg_.worker_count; ++i) {
        workers_.emplace_back([this]() { worker_loop(); });
    }
    return true;
}

uint64_t AsyncIOScheduler::enqueue(std::shared_ptr<RequestState> req) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!running_ || stopping_) return 0;

    const size_t qdepth = queues_[0].size() + queues_[1].size() + queues_[2].size();
    if (qdepth + (req->hint.ordered && cfg_.max_queue_size > 1) >= cfg_.max_queue_size)
        return 0;

    const uint64_t id = next_req_id_.fetch_add(1, std::memory_order_relaxed);
    req->request_id = id;
    req->queued_at = now_ms();
    requests_.emplace(id, req);
    queues_[static_cast<size_t>(req->priority)].push_back(req);

    stats_.requests_submitted += 1;
    stats_.queue_depth = qdepth + 1;
    if (stats_.queue_depth > stats_.max_queue_depth) {
        stats_.max_queue_depth = stats_.queue_depth;
    }

    cv_.notify_one();
    return id;
}

uint64_t AsyncIOScheduler::submit_read(uint64_t block_id, size_t capacity, IOPriority priority, Forecast hint) {
    if (block_id == 0 || capacity == 0) return 0;
    auto req = std::make_shared<RequestState>();
    req->type = IORequestType::READ_BLOCK;
    req->priority = priority;
    req->block_id = block_id;
    req->read_capacity = capacity;
    req->hint = hint;
    return enqueue(std::move(req));
}

uint64_t AsyncIOScheduler::submit_read_into(uint64_t block_id,void* destination,size_t capacity,IOPriority priority,
        std::function<void(bool,size_t,double,double)> completion){
    if(!block_id || !destination || !capacity)return 0;
    auto req=std::make_shared<RequestState>();
    req->type=IORequestType::READ_BLOCK;req->priority=priority;req->block_id=block_id;
    req->read_capacity=capacity;req->read_destination=destination;
    req->read_completion=std::move(completion);
    return enqueue(std::move(req));
}

uint64_t AsyncIOScheduler::submit_write(
    const KVBlockMetadata& meta,
    const void* data,
    size_t size,
    IOPriority priority,
    KVDataType dtype
) {
    if (!data || size == 0 || meta.block_id == 0) return 0;
    auto req = std::make_shared<RequestState>();
    req->type = IORequestType::WRITE_BLOCK;
    req->priority = priority;
    req->block_id = meta.block_id;
    req->write_meta = meta;
    req->dtype = dtype;
    req->payload.resize(size);
    std::memcpy(req->payload.data(), data, size);
    return enqueue(std::move(req));
}

uint64_t AsyncIOScheduler::submit_delete(uint64_t block_id, IOPriority priority) {
    if (block_id == 0) return 0;
    auto req = std::make_shared<RequestState>();
    req->type = IORequestType::DELETE_BLOCK;
    req->priority = priority;
    req->block_id = block_id;
    return enqueue(std::move(req));
}

uint64_t AsyncIOScheduler::submit_flush(IOPriority priority) {
    auto req = std::make_shared<RequestState>();
    req->type = IORequestType::FLUSH_STORAGE;
    req->priority = priority;
    return enqueue(std::move(req));
}

std::optional<IORequestStatus> AsyncIOScheduler::get_request_status(uint64_t request_id) const {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = requests_.find(request_id);
    if (it == requests_.end()) return std::nullopt;
    return it->second->status;
}

IOResult AsyncIOScheduler::wait(uint64_t request_id, bool consume) {
    std::shared_ptr<RequestState> req;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        auto it = requests_.find(request_id);
        if (it == requests_.end()) {
            return IOResult{request_id, IORequestStatus::FAILED, {}, 0, "Unknown request ID"};
        }
        req = it->second;
    }
    {
        std::unique_lock<std::mutex> lk(req->done_mtx);
        req->done_cv.wait(lk, [&req]() { return req->finished; });
    }
    IOResult res;
    res.request_id = req->request_id;
    res.status = req->status;
    res.queued_at=req->queued_at;
    res.worker_start=req->worker_start;
    res.read_start=req->read_start;
    res.read_end=req->read_end;
    res.dispatch_order = req->dispatch_order;
    if (consume) {
        std::lock_guard<std::mutex> lock(mtx_);
        requests_.erase(request_id);
    }
    if(consume)res.data=std::move(req->payload);
    else res.data=req->payload;
    res.bytes_transferred = req->bytes_transferred;
    res.error = req->error;
    return res;
}

bool AsyncIOScheduler::cancel(uint64_t request_id) {
    std::shared_ptr<RequestState> req;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        auto it = requests_.find(request_id);
        if (it == requests_.end() || it->second->status != IORequestStatus::QUEUED) {
            return false;
        }
        req = it->second;
        req->status = IORequestStatus::CANCELLED;
        auto& q = queues_[static_cast<size_t>(req->priority)];
        for (auto qit = q.begin(); qit != q.end(); ++qit) {
            if ((*qit)->request_id == request_id) {
                q.erase(qit);
                break;
            }
        }
        stats_.queue_depth = queues_[0].size() + queues_[1].size() + queues_[2].size();
    }
    complete_request(req, IORequestStatus::CANCELLED, "Cancelled");
    return true;
}

void AsyncIOScheduler::complete_request(
    const std::shared_ptr<RequestState>& req,
    IORequestStatus final_status,
    const std::string& err
) {
    {
        std::lock_guard<std::mutex> lock(mtx_);
        req->status = final_status;
        req->error = err;
        if (final_status == IORequestStatus::COMPLETED) stats_.requests_completed += 1;
        else if (final_status == IORequestStatus::FAILED) stats_.failed_requests += 1;
        else if (final_status == IORequestStatus::CANCELLED) stats_.cancelled_requests += 1;
    }
    {
        std::lock_guard<std::mutex> lk(req->done_mtx);
        req->finished = true;
    }
    req->done_cv.notify_all();
}

void AsyncIOScheduler::worker_loop() {
    while (true) {
        std::shared_ptr<RequestState> req;
        {
            std::unique_lock<std::mutex> lock(mtx_);
            auto pick_ready = [&]() -> std::shared_ptr<RequestState> {
                // Preserve priority/FIFO for ordinary operations. Only rank speculation
                // when no ordinary operation is runnable.
                std::shared_ptr<RequestState> best;
                for (int p = 0; p < 3; ++p) {
                    auto& q = queues_[p];
                    for (auto it = q.begin(); it != q.end(); ++it) {
                        const auto& cand = *it;
                        const bool is_mutating = (cand->type == IORequestType::WRITE_BLOCK ||
                                                  cand->type == IORequestType::DELETE_BLOCK);
                        if (is_mutating && active_write_blocks_.count(cand->block_id) > 0) {
                            continue; // Serialize mutations to the same block_id
                        }
                        if (cand->hint.ordered) {
                            if (!best || earlier(cand->hint, cand->request_id, best->hint, best->request_id))
                                best = cand;
                            continue;
                        }
                        auto chosen = cand;
                        q.erase(it);
                        return chosen;
                    }
                }
                if (best) {
                    auto &q = queues_[static_cast<size_t>(best->priority)];
                    q.erase(std::find(q.begin(), q.end(), best));
                }
                return best;
            };

            cv_.wait(lock, [&]() {
                if (stopping_) return true;
                return (queues_[0].size() + queues_[1].size() + queues_[2].size()) > 0;
            });

            if (stopping_) return;
            req = pick_ready();
            if (!req) {
                // All queued items are blocked on active_write_blocks_; wait briefly
                cv_.wait_for(lock, std::chrono::milliseconds(1));
                continue;
            }

            req->status = IORequestStatus::RUNNING;
            req->worker_start=now_ms();
            req->dispatch_order = ++dispatched_;
            const auto delay = now_ms() - req->queued_at;
            stats_.queue_ms += delay;
            if (req->hint.layer >= 0)
                stats_.speculative_ms += delay;
            if (req->type == IORequestType::WRITE_BLOCK || req->type == IORequestType::DELETE_BLOCK) {
                active_write_blocks_.insert(req->block_id);
            }
            stats_.queue_depth = queues_[0].size() + queues_[1].size() + queues_[2].size();
            stats_.active_workers += 1;
        }

        // Execute SSD I/O outside global lock
        const auto t0 = std::chrono::steady_clock::now();
        bool ok = false;
        std::string err;

        if (req->type == IORequestType::READ_BLOCK) {
            try {
                size_t out_bytes = 0;
                req->read_start=now_ms();
                void* target=req->read_destination;
                if(!target){req->payload.resize(req->read_capacity);target=req->payload.data();}
                ok = ssd_.read_block(req->block_id, target, req->read_capacity, &out_bytes);
                req->read_end=now_ms();
                if (ok) {
                    if(!req->read_destination)req->payload.resize(out_bytes);
                    req->bytes_transferred = out_bytes;
                } else {
                    req->payload.clear();
                    err = "SSD read_block failed";
                }
            } catch (const std::bad_alloc&) { ok = false; err = "SSD allocation failed"; }
        } else if (req->type == IORequestType::WRITE_BLOCK) {
            ok = ssd_.write_block(req->write_meta, req->payload.data(), req->payload.size(), req->dtype);
            if (ok) {
                req->bytes_transferred = req->payload.size();
            } else {
                err = "SSD write_block failed";
            }
            req->payload.clear(); // Free write staging buffer immediately after SSD write
        } else if (req->type == IORequestType::DELETE_BLOCK) {
            ok = ssd_.delete_block(req->block_id);
            if (!ok) err = "SSD delete_block failed";
        } else if (req->type == IORequestType::FLUSH_STORAGE) {
            ssd_.flush();
            ok = true;
        }

        if(req->type==IORequestType::READ_BLOCK && req->read_completion){
            try{req->read_completion(ok,req->bytes_transferred,req->read_start,req->read_end);}
            catch(...){ok=false;err="SSD read completion callback failed";}
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        {
            std::lock_guard<std::mutex> lock(mtx_);
            if (req->type == IORequestType::WRITE_BLOCK || req->type == IORequestType::DELETE_BLOCK) {
                active_write_blocks_.erase(req->block_id);
            }
            if (stats_.active_workers > 0) stats_.active_workers -= 1;
            if (!ok && req->type == IORequestType::READ_BLOCK)
                ++stats_.failed_reads;
            if (ok && req->type == IORequestType::READ_BLOCK) {
                smooth(stats_.read_ema, ms);
                stats_.total_bytes_read += req->bytes_transferred;
                read_count_ += 1;
                total_read_ms_ += ms;
                stats_.avg_read_latency_ms = total_read_ms_ / static_cast<double>(read_count_);
            } else if (ok && req->type == IORequestType::WRITE_BLOCK) {
                stats_.total_bytes_written += req->bytes_transferred;
                write_count_ += 1;
                total_write_ms_ += ms;
                stats_.avg_write_latency_ms = total_write_ms_ / static_cast<double>(write_count_);
            }
        }

        complete_request(req, ok ? IORequestStatus::COMPLETED : IORequestStatus::FAILED, err);
        cv_.notify_all();
    }
}

AsyncIOStats AsyncIOScheduler::get_statistics() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return stats_;
}

void AsyncIOScheduler::shutdown() {
    std::vector<std::shared_ptr<RequestState>> pending;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        if (!running_) return;
        stopping_ = true;
        for (int p = 0; p < 3; ++p) {
            while (!queues_[p].empty()) {
                queues_[p].front()->status = IORequestStatus::CANCELLED;
                pending.push_back(queues_[p].front());
                queues_[p].pop_front();
            }
        }
        stats_.queue_depth = 0;
    }
    for (const auto& r : pending) {
        complete_request(r, IORequestStatus::CANCELLED, "Shutdown");
    }
    cv_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
    workers_.clear();
    std::lock_guard<std::mutex> lock(mtx_);
    running_ = false;
}

} // namespace bhrama::flash_kv

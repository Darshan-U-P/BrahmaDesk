#include "prefetch_engine.hpp"

#include <cstring>
#include <algorithm>

namespace bhrama::flash_kv {

PrefetchEngine::PrefetchEngine(
    KVBlockManager& block_mgr,
    MemoryTierManager& tier_mgr,
    EvictionManager& eviction_mgr,
    AsyncIOScheduler& io_scheduler,
    CUDATransferEngine* cuda_tx
)
    : block_mgr_(block_mgr),
      tier_mgr_(tier_mgr),
      eviction_mgr_(eviction_mgr),
      io_(io_scheduler),
      cuda_tx_(cuda_tx) {}

PrefetchEngine::~PrefetchEngine() {
    shutdown();
}

void PrefetchEngine::configure(const PrefetchConfig& cfg) {
    std::lock_guard<std::mutex> lock(mtx_);
    cfg_ = cfg;
}

void PrefetchEngine::set_enabled(bool enabled) {
    std::lock_guard<std::mutex> lock(mtx_);
    cfg_.enabled = enabled;
}

bool PrefetchEngine::is_enabled() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return cfg_.enabled;
}

size_t PrefetchEngine::pending_count_locked() const {
    size_t c = 0;
    for (const auto& [id, e] : entries_) {
        if (e.state == PrefetchState::QUEUED ||
            e.state == PrefetchState::READING_FROM_SSD ||
            e.state == PrefetchState::TRANSFERRING_TO_VRAM) {
            ++c;
        }
    }
    return c;
}

void PrefetchEngine::record_latency_locked(const PrefetchEntry& e) {
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - e.started_at
    ).count();
    total_latency_ms_ += ms;
    if (stats_.successful_prefetches > 0) {
        stats_.avg_prefetch_latency_ms = total_latency_ms_ / static_cast<double>(stats_.successful_prefetches);
    }
}

size_t PrefetchEngine::predict_and_prefetch(int32_t current_layer, int32_t total_layers, int32_t token_start) {
    int32_t depth = 0;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        if (!cfg_.enabled || shutting_down_) return 0;
        depth = cfg_.lookahead_layers;
    }

    size_t submitted = 0;
    for (int32_t d = 1; d <= depth; ++d) {
        const int32_t target_layer = current_layer + d;
        if (target_layer >= total_layers) break;
        auto bid = block_mgr_.find_block_id(target_layer, token_start);
        if (bid.has_value() && prefetch_block(*bid)) {
            ++submitted;
        }
    }
    return submitted;
}

bool PrefetchEngine::prefetch_block(uint64_t block_id, IOPriority priority, bool promote) {
    auto meta = block_mgr_.get_metadata(block_id);
    if (!meta.has_value()) return false;

    std::lock_guard<std::mutex> lock(mtx_);
    if (!cfg_.enabled || shutting_down_) return false;

    ++stats_.attempted;
    auto it = entries_.find(block_id);
    if (it != entries_.end()) {
        const auto s = it->second.state;
        if (s == PrefetchState::QUEUED || s == PrefetchState::READING_FROM_SSD ||
            s == PrefetchState::AVAILABLE_IN_RAM || s == PrefetchState::TRANSFERRING_TO_VRAM ||
            s == PrefetchState::AVAILABLE_IN_VRAM) {
            stats_.duplicate_requests_avoided += 1;
            return false;
        }
    }

    // Already resident in target tier
    if (meta->tier == MemoryTier::VRAM ||
        (meta->tier == MemoryTier::RAM && (!cfg_.stage_to_vram || !cuda_tx_))) {
        ++stats_.resident;
        stats_.cache_hits += 1;
        return false;
    }

    if (pending_count_locked() >= cfg_.max_pending_requests) return false;
    if (cfg_.max_prefetched_bytes > 0 && staged_bytes_ + meta->block_bytes > cfg_.max_prefetched_bytes) {
        return false;
    }

    PrefetchEntry entry{};
    entry.promote = promote;
    entry.block_id = block_id;
    entry.bytes = meta->block_bytes;
    entry.started_at = std::chrono::steady_clock::now();

    if (meta->tier == MemoryTier::SSD) {
        if (!cfg_.managed && !tier_mgr_.can_fit(MemoryTier::RAM, meta->block_bytes)) {
            stats_.failed_prefetches += 1;
            entry.state = PrefetchState::FAILED;
            entries_[block_id] = entry;
            return false;
        }
        uint64_t io_id = io_.submit_read(block_id, meta->block_bytes, cfg_.managed ? priority : cfg_.priority);
        if (io_id == 0) {
            stats_.failed_prefetches += 1;
            entry.state = PrefetchState::FAILED;
            entries_[block_id] = entry;
            return false;
        }
        entry.io_req_id = io_id;
        entry.state = PrefetchState::QUEUED;
        stats_.total_requests += 1;
        staged_bytes_ += meta->block_bytes;
        entries_[block_id] = entry;
        return true;
    }

    // Already in RAM -> stage to VRAM if CUDA enabled
#ifdef BHRAMA_USE_CUDA
    if (meta->tier == MemoryTier::RAM && cfg_.stage_to_vram && cuda_tx_ && cuda_tx_->is_initialized()) {
        if (!tier_mgr_.can_fit(MemoryTier::VRAM, meta->block_bytes)) {
            stats_.failed_prefetches += 1;
            return false;
        }
        if (!meta->host_ptr || meta->ref_count || !block_mgr_.acquire_block(block_id)) return false;
        auto start = std::chrono::steady_clock::now();
        uint64_t p_id = cuda_tx_->allocate_pinned_host_block(meta->block_bytes);
        uint64_t d_id = cuda_tx_->allocate_device_block(meta->block_bytes);
        if (!p_id || !d_id) {
            block_mgr_.release_ref(block_id);
            ++stats_.transfer_failures;
            if (p_id) cuda_tx_->release_pinned_host_block(p_id);
            if (d_id) cuda_tx_->release_device_block(d_id);
            stats_.failed_prefetches += 1;
            return false;
        }
        void* p_ptr = cuda_tx_->get_pinned_ptr(p_id);
        if (meta->host_ptr && p_ptr) {
            std::memcpy(p_ptr, meta->host_ptr, meta->block_bytes);
        }
        stats_.staging_ms += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        uint64_t tx_id = p_ptr ? cuda_tx_->copy_host_to_device_async(p_id, d_id, meta->block_bytes,
            cfg_.managed ? nullptr : &tier_mgr_, block_id) : 0;
        if (!tx_id) {
            block_mgr_.release_ref(block_id);
            ++stats_.transfer_failures;
            cuda_tx_->release_pinned_host_block(p_id);
            cuda_tx_->release_device_block(d_id);
            stats_.failed_prefetches += 1;
            return false;
        }
        ++stats_.transfers;
        ++stats_.inflight;
        stats_.peak_inflight = std::max(stats_.peak_inflight,stats_.inflight);
        entry.pinned_alloc_id = p_id;
        entry.dev_alloc_id = d_id;
        entry.cuda_tx_id = tx_id;
        entry.state = PrefetchState::TRANSFERRING_TO_VRAM;
        stats_.total_requests += 1;
        staged_bytes_ += meta->block_bytes;
        entries_[block_id] = entry;
        return true;
    }
#endif
    return false;
}

PrefetchState PrefetchEngine::poll(uint64_t block_id, bool wait_for_completion) {
    PrefetchEntry local{};
    {
        std::lock_guard<std::mutex> lock(mtx_);
        auto it = entries_.find(block_id);
        if (it == entries_.end()) return PrefetchState::NOT_REQUESTED;
        local = it->second;
    }

    if (local.state == PrefetchState::QUEUED || local.state == PrefetchState::READING_FROM_SSD) {
        auto start = std::chrono::steady_clock::now();
        if (cfg_.managed && !wait_for_completion && !tier_mgr_.can_fit(MemoryTier::RAM,local.bytes))
            return local.state;
        IOResult io_res{};
        bool ready = false;
        if (wait_for_completion) {
            io_res = io_.wait(local.io_req_id, true);
            ready = true;
        } else {
            auto st = io_.get_request_status(local.io_req_id);
            if (st.has_value() && *st != IORequestStatus::QUEUED && *st != IORequestStatus::RUNNING) {
                io_res = io_.wait(local.io_req_id, true);
                ready = true;
            } else if (st.has_value() && *st == IORequestStatus::RUNNING) {
                std::lock_guard<std::mutex> lock(mtx_);
                entries_[block_id].state = PrefetchState::READING_FROM_SSD;
                return PrefetchState::READING_FROM_SSD;
            }
        }
        if (!ready) return local.state;

        if (io_res.status != IORequestStatus::COMPLETED || io_res.data.size() != local.bytes) {
            std::lock_guard<std::mutex> lock(mtx_);
            auto& e = entries_[block_id];
            if (io_res.status == IORequestStatus::CANCELLED) {
                e.state = PrefetchState::CANCELLED;
                stats_.cancelled_prefetches += 1;
            } else {
                e.state = PrefetchState::FAILED;
                stats_.failed_prefetches += 1;
            }
            return e.state;
        }

        {
            std::lock_guard lock(mtx_);
            ++stats_.reads;
            stats_.ssd_bytes_loaded += local.bytes;
            if (wait_for_completion) stats_.blocked_ssd_ms += std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-start).count();
        }
        start = std::chrono::steady_clock::now();
        // Only demand may evict for a ready read. Until then the queue owns the payload.
        if (cfg_.managed && wait_for_completion) eviction_mgr_.ensure_ram_capacity(local.bytes);
        // Attach restored buffer to RAM
        void* ram_buf = KVAllocator::alloc_aligned(local.bytes);
        if (!ram_buf || !tier_mgr_.move_block(block_id, MemoryTier::RAM) ||
            !block_mgr_.attach_host_buffer(block_id, ram_buf)) {
            if (ram_buf) KVAllocator::free_aligned(ram_buf);
            tier_mgr_.move_block(block_id, MemoryTier::SSD);
            std::lock_guard<std::mutex> lock(mtx_);
            entries_[block_id].state = PrefetchState::FAILED;
            stats_.failed_prefetches += 1;
            return PrefetchState::FAILED;
        }
        std::memcpy(ram_buf, io_res.data.data(), local.bytes);
        block_mgr_.set_tier_and_state(block_id, MemoryTier::RAM, BlockState::ALLOCATED);
        eviction_mgr_.touch(block_id);

        {
            std::lock_guard<std::mutex> lock(mtx_);
            auto& e = entries_[block_id];
            e.state = PrefetchState::AVAILABLE_IN_RAM;
            stats_.staging_ms += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            stats_.ram_bytes_staged += local.bytes;
            stats_.successful_prefetches += 1;
            record_latency_locked(e);
            local = e;
        }
    }

#ifdef BHRAMA_USE_CUDA
    if (local.state == PrefetchState::AVAILABLE_IN_RAM && local.promote && !wait_for_completion && cuda_tx_ &&
        tier_mgr_.can_fit(MemoryTier::VRAM,2*local.bytes)) {
        // Continue the same logical request. Failed promotion leaves a usable RAM copy.
        {
            std::lock_guard lock(mtx_);
            entries_.erase(block_id);
            staged_bytes_ -= local.bytes;
        }
        bool queued = prefetch_block(block_id);
        std::lock_guard lock(mtx_);
        --stats_.attempted;
        if (queued) {
            --stats_.total_requests;
            --stats_.successful_prefetches;
            return PrefetchState::TRANSFERRING_TO_VRAM;
        }
        entries_[block_id] = local;
        staged_bytes_ += local.bytes;
    }
    if (local.state == PrefetchState::TRANSFERRING_TO_VRAM && cuda_tx_) {
        auto start = std::chrono::steady_clock::now();
        bool done = false;
        bool ok = false;
        if (wait_for_completion) {
            ok = cuda_tx_->wait_for_transfer(local.cuda_tx_id, true);
            done = true;
        } else {
            auto st = cuda_tx_->get_transfer_status(local.cuda_tx_id);
            if (st.has_value() && *st != TransferStatus::PENDING) {
                done = true;
                ok = cuda_tx_->wait_for_transfer(local.cuda_tx_id, true);
            }
        }
        if (done) {
            block_mgr_.release_ref(block_id);
            if (local.pinned_alloc_id) cuda_tx_->release_pinned_host_block(local.pinned_alloc_id);
            std::lock_guard<std::mutex> lock(mtx_);
            auto& e = entries_[block_id];
            --stats_.inflight;
            if (wait_for_completion) stats_.blocked_h2d_ms += std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-start).count();
            e.pinned_alloc_id = 0;
            if (ok) {
                e.state = PrefetchState::AVAILABLE_IN_VRAM;
                stats_.vram_bytes_staged += e.bytes;
                stats_.successful_prefetches += 1;
                record_latency_locked(e);
            } else {
                ++stats_.transfer_failures;
                if (e.dev_alloc_id) { cuda_tx_->release_device_block(e.dev_alloc_id); e.dev_alloc_id = 0; }
                e.state = PrefetchState::FAILED;
                stats_.failed_prefetches += 1;
            }
            return e.state;
        }
    }
#endif

    return local.state;
}

uint64_t PrefetchEngine::take_device(uint64_t id) {
    std::lock_guard lock(mtx_);
    auto it = entries_.find(id);
    if (it == entries_.end() || it->second.state != PrefetchState::AVAILABLE_IN_VRAM) return 0;
    auto allocation = it->second.dev_alloc_id;
    it->second.dev_alloc_id = 0;
    return allocation;
}

bool PrefetchEngine::consume_block(uint64_t block_id) {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = entries_.find(block_id);
    if (it != entries_.end() &&
        (it->second.state == PrefetchState::AVAILABLE_IN_RAM ||
         it->second.state == PrefetchState::AVAILABLE_IN_VRAM)) {
        stats_.cache_hits += 1;
        if (!it->second.consumed) {
            it->second.consumed = true;
            stats_.useful_prefetches += 1;
        }
        return true;
    }
    stats_.cache_misses += 1;
    return false;
}

void PrefetchEngine::notify_evicted(uint64_t block_id) {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = entries_.find(block_id);
    if (it != entries_.end()) {
        if (it->second.state == PrefetchState::QUEUED || it->second.state == PrefetchState::READING_FROM_SSD ||
            it->second.state == PrefetchState::TRANSFERRING_TO_VRAM) return;
        if (!it->second.consumed && !it->second.wasted_counted &&
            (it->second.state == PrefetchState::AVAILABLE_IN_RAM ||
             it->second.state == PrefetchState::AVAILABLE_IN_VRAM)) {
            it->second.wasted_counted = true;
            stats_.wasted_prefetches += 1;
        }
        staged_bytes_ = (staged_bytes_ >= it->second.bytes) ? (staged_bytes_ - it->second.bytes) : 0;
        entries_.erase(it);
    }
}

bool PrefetchEngine::cancel(uint64_t block_id) {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = entries_.find(block_id);
    if (it == entries_.end()) return false;
    if (it->second.io_req_id > 0 && io_.cancel(it->second.io_req_id)) {
        io_.wait(it->second.io_req_id, true);
        it->second.state = PrefetchState::CANCELLED;
        stats_.cancelled_prefetches += 1;
        return true;
    }
    return false;
}

void PrefetchEngine::cancel_all() {
    std::vector<uint64_t> ids;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        for (const auto& [id, e] : entries_) ids.push_back(id);
    }
    for (uint64_t id : ids) cancel(id);
}

void PrefetchEngine::shutdown() {
    {
        std::lock_guard<std::mutex> lock(mtx_);
        if (shutting_down_) return;
        shutting_down_ = true;
    }
    cancel_all();
    std::vector<uint64_t> drain;
    for (auto& [id,e] : entries_) drain.push_back(id);
    for (auto id : drain) poll(id,true);
    std::lock_guard<std::mutex> lock(mtx_);
    for (auto& [id, e] : entries_) {
        if (!e.consumed && !e.wasted_counted &&
            (e.state == PrefetchState::AVAILABLE_IN_RAM || e.state == PrefetchState::AVAILABLE_IN_VRAM)) {
            e.wasted_counted = true;
            stats_.wasted_prefetches += 1;
        }
    }
}

PrefetchState PrefetchEngine::get_state(uint64_t block_id) const {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = entries_.find(block_id);
    return it == entries_.end() ? PrefetchState::NOT_REQUESTED : it->second.state;
}

PrefetchStats PrefetchEngine::get_statistics() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return stats_;
}

} // namespace bhrama::flash_kv

#pragma once

#include <algorithm>
#include <chrono>
#include <set>
#include <functional>
#include "flash_weight.hpp"
#include "io_metrics.hpp"
#include <condition_variable>
#include <cstdint>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace bhrama::weights {

// One caller (the inference owner), one persistent I/O worker. The callback
// must finish using each tile before returning. No file-sized allocations.
inline double clock_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
struct ReadStats {
    double read_ms = 0, queue_ms = 0, wait_ms = 0, allocation_ms = 0, callback_overlap_ms = 0;
    size_t operations = 0, requested = 0, repeat = 0, peak = 0, reused = 0;
};
// One outstanding request on the existing worker. A Windows tile is read
// directly to its leased slot instead of passing through the CRT filebuf.
class TileFile {
#ifdef _WIN32
    HANDLE handle=INVALID_HANDLE_VALUE;
#else
    std::ifstream file;
#endif
    uint64_t cursor=UINT64_MAX;
public:
    uint64_t size=0;
    explicit TileFile(const std::string &path) {
#ifdef _WIN32
        handle=CreateFileA(path.c_str(),GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
        LARGE_INTEGER length{};
        if(handle==INVALID_HANDLE_VALUE)throw std::runtime_error("Cannot open weight stream");
        if(!GetFileSizeEx(handle,&length)) {
            CloseHandle(handle);
            throw std::runtime_error("Cannot size weight stream");
        }
        size=uint64_t(length.QuadPart);
#else
        file.open(path,std::ios::binary|std::ios::ate);
        if(!file || file.tellg()<0)throw std::runtime_error("Cannot open weight stream");
        size=uint64_t(file.tellg());
#endif
    }
    TileFile(const TileFile&)=delete;
    TileFile& operator=(const TileFile&)=delete;
    ~TileFile(){
#ifdef _WIN32
        CloseHandle(handle);
#endif
    }
    bool read(uint64_t offset,uint8_t *dst,size_t bytes) {
        if(offset>size || bytes>size-offset || bytes>INT32_MAX)return false;
#ifdef _WIN32
        LARGE_INTEGER position{};position.QuadPart=offset;
        DWORD got=0;
        bool ok=(cursor==offset || SetFilePointerEx(handle,position,nullptr,FILE_BEGIN)) &&
                ReadFile(handle,dst,DWORD(bytes),&got,nullptr) && got==bytes;
#else
        file.clear();
        if(cursor!=offset)file.seekg(std::streamoff(offset));
        bool ok=bool(file.read(reinterpret_cast<char*>(dst),std::streamsize(bytes)));
#endif
        cursor=ok?offset+bytes:UINT64_MAX;
        return ok;
    }
};
class WeightStream {
    ReadStats stats_;
    LatencyHistogram read_latency_, queue_latency_, demand_wait_, staging_wait_;
    double queued_ = 0, begin_ = 0, end_ = 0, callback_begin_ = 0, callback_end_ = 0;
    std::set<std::pair<uint64_t, size_t>> seen_;
    bool touched_[2]{};
    bool measure_ = false;
    TileFile file_;
    std::uint64_t size_ = 0;
    std::vector<std::uint8_t> buffers_[2];
    std::uint8_t *data_[2]{};
    size_t cap_ = 0;
    bool active_ = false, hint_ = false;
    TilePlan forecast_{};
    TilePlan current_{};
    std::function<void(size_t)> before_write_;
    BhramaWeightPredictor *predictor_ = nullptr;
    // One projection owns both alternating leases until its callbacks return.
    // Never let a speculative caller wait ahead of a demand projection.
    std::mutex owner_;
    std::mutex mutex_;
    std::condition_variable event_;
    bool stop_ = false, pending_ = false, failed_ = false;
    std::uint64_t offset_ = 0;
    std::size_t bytes_ = 0, slot_ = 0;
    std::uint64_t reads_ = 0, delivered_ = 0;
    std::thread worker_;

    void run() {
        // Only this worker accesses the stream. Preserve its position for adjacent tiles.
        std::unique_lock lock(mutex_);
        for (;;) {
            event_.wait(lock, [&] { return stop_ || pending_; });
            if (stop_)
                return;
            active_ = true;
            lock.unlock();
            if (measure_)
                begin_ = clock_ms();
            bool ok=file_.read(offset_,data_[slot_],bytes_);
            if (measure_)
                end_ = clock_ms();
            lock.lock();
            active_ = false;
            failed_ = !ok;
            pending_ = false;
            event_.notify_one();
        }
    }

    void schedule(std::size_t slot, std::uint64_t offset, std::size_t bytes) {
        if (before_write_) {
            auto start=measure_ ? clock_ms() : 0;
            before_write_(slot);
            if(measure_) staging_wait_.add(clock_ms()-start);
        }
        std::lock_guard lock(mutex_);
        if (measure_) {
            stats_.requested += bytes;
            stats_.reused += touched_[slot];
            touched_[slot] = true;
            if (seen_.contains({offset, bytes}))
                ++stats_.repeat;
            else if (seen_.size() < 8192)
                seen_.emplace(offset, bytes);
            queued_ = clock_ms();
        }
        slot_ = slot;
        offset_ = offset;
        bytes_ = bytes;
        pending_ = true;
        event_.notify_one();
    }

    void wait() {
        double start = measure_ ? clock_ms() : 0;
        std::unique_lock lock(mutex_);
        event_.wait(lock, [&] { return !pending_; });
        if (measure_) {
            ++stats_.operations;
            stats_.wait_ms += clock_ms() - start;
            queue_latency_.add(begin_-queued_);
            read_latency_.add(end_-begin_);
            demand_wait_.add(clock_ms()-start);
            stats_.queue_ms += begin_ - queued_;
            stats_.read_ms += end_ - begin_;
            if (predictor_)
                BhramaWeightPredictor::sample(predictor_->read, end_ - begin_);
            stats_.callback_overlap_ms +=
                std::max(0., std::min(end_, callback_end_) - std::max(begin_, callback_begin_));
        }
        if (failed_)
            throw std::runtime_error("Weight read failed at byte " + std::to_string(offset_));
    }

  public:
    const ReadStats &stats() const { return stats_; }
    const LatencyHistogram &read_latency() const { return read_latency_; }
    const LatencyHistogram &queue_latency() const { return queue_latency_; }
    const LatencyHistogram &demand_wait() const { return demand_wait_; }
    const LatencyHistogram &staging_wait() const { return staging_wait_; }
    WeightStream(const std::string &path, std::size_t budget, bool measure = false,
                 uint8_t *external = nullptr)
        : file_(path) {
        if (budget < 2 || budget / 2 > INT32_MAX)
            throw std::invalid_argument("Invalid weight stream budget");
        size_ = file_.size;
        measure_ = measure;
        auto start = clock_ms();
        cap_ = budget / 2;
        for (size_t i = 0; i < 2; ++i) {
            if (!external)
                buffers_[i].resize(cap_);
            data_[i] = external ? external + i * cap_ : buffers_[i].data();
        }
        stats_.allocation_ms = clock_ms() - start;
        worker_ = std::thread([this] { run(); });
    }
    ~WeightStream() {
        {
            std::lock_guard lock(mutex_);
            stop_ = true;
        }
        event_.notify_one();
        worker_.join();
    }
    std::size_t tile_bytes() const { return cap_; }
    std::uint64_t file_size() const { return size_; }
    std::uint64_t reads() const { return reads_; }
    std::uint64_t delivered_bytes() const { return delivered_; }

    void coordinate(std::function<void(size_t)> fence, BhramaWeightPredictor *predictor) {
        before_write_ = std::move(fence);
        predictor_ = predictor;
    }
    size_t slot_of(const void *p) const { return p == data_[0] ? 0 : p == data_[1] ? 1 : 2; }
    bool predict(TilePlan plan) {
        std::unique_lock lease(owner_, std::try_to_lock);
        if (!lease || !predictor_)
            return false;
        auto &p = *predictor_;
        ++p.attempts;
        if (plan.resident || !plan.rows || !plan.stride || plan.stride > cap_ || plan.offset > size_ ||
            plan.rows > (size_ - plan.offset) / plan.stride)
            return false;
        if (hint_) {
            if (plan.offset == forecast_.offset) {
                ++p.duplicates;
                return false;
            }
            if (!BhramaWeightPredictor::ahead(plan, forecast_))
                return false;
            // An active read cannot be preempted by speculation.
            std::lock_guard lock(mutex_);
            if (active_ || !pending_)
                return false;
            pending_ = false;
            hint_ = false;
            ++p.cancelled;
        }
        size_t bytes = std::min(cap_ / plan.stride, plan.rows) * plan.stride;
        schedule(0, plan.offset, bytes);
        forecast_ = plan;
        hint_ = true;
        ++p.accepted;
        return true;
    }
    void discard_hint() {
        std::lock_guard lease(owner_);
        discard_locked();
    }

  private:
    void discard_locked() {
        if (!hint_)
            return;
        hint_ = false;
        {
            std::lock_guard lock(mutex_);
            if (pending_ && !active_) {
                pending_ = false;
                ++predictor_->cancelled;
                return;
            }
        }
        wait();
        ++reads_;
        delivered_ += bytes_;
        ++predictor_->discarded;
    }

  public:
    template <class Consume>
    void rows(std::uint64_t start, std::size_t stride, std::size_t count, Consume consume) {
        std::lock_guard lease(owner_);
        if (!stride || stride > tile_bytes() || start > size_ || count > (size_ - start) / stride)
            throw std::out_of_range("Invalid weight span or row exceeds weight tile");
        if (!count)
            return;
        const auto capacity = tile_bytes() / stride;
        std::size_t slot = 0, first = 0, n = std::min(count, capacity);
        current_ = {start, stride, count};
        if (hint_ && start == forecast_.offset && n * stride == bytes_) {
            std::lock_guard lock(mutex_);
            current_ = forecast_;
            hint_ = false;
            ++predictor_->useful;
            predictor_->late += pending_;
            predictor_->missed += clock_ms() > forecast_.due;
        } else {
            discard_locked();
            schedule(slot, start, n * stride);
        }
        while (first < count) {
            if (first && predictor_) {
                std::lock_guard lock(mutex_);
                predictor_->tile_late += pending_;
            }
            wait();
            const auto next = std::min(capacity, count - first - n);
            if (next) {
                auto offset = start + (first + n) * stride;
                if (predictor_) {
                    ++current_.index;
                    current_.offset = offset;
                    current_ = predictor_->plan(current_, clock_ms(), 1);
                    ++predictor_->tiles;
                }
                schedule(1 - slot, offset, next * stride);
            }
            if (measure_)
                stats_.peak = std::max(stats_.peak, (n + next) * stride);
            ++reads_;
            delivered_ += n * stride;
            try {
                if (measure_)
                    callback_begin_ = clock_ms();
                consume(first, n, static_cast<const std::uint8_t *>(data_[slot]));
                if (measure_)
                    callback_end_ = clock_ms();
            } catch (...) {
                if (next)
                    wait(); // drain the outstanding read before reuse
                throw;
            }
            first += n;
            n = next;
            slot = 1 - slot;
        }
    }
};
} // namespace bhrama::weights

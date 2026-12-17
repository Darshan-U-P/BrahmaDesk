#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace bhrama::weights {

// One caller (the inference owner), one persistent I/O worker. The callback
// must finish using each tile before returning. No file-sized allocations.
class WeightStream {
    std::ifstream file_;
    std::uint64_t size_ = 0;
    std::vector<std::uint8_t> buffers_[2];
    std::mutex mutex_;
    std::condition_variable event_;
    bool stop_ = false, pending_ = false, failed_ = false;
    std::uint64_t offset_ = 0;
    std::size_t bytes_ = 0, slot_ = 0;
    std::uint64_t reads_ = 0, delivered_ = 0;
    std::thread worker_;

    void run() {
        std::unique_lock lock(mutex_);
        for (;;) {
            event_.wait(lock, [&]{ return stop_ || pending_; });
            if (stop_) return;
            lock.unlock();
            file_.seekg(static_cast<std::streamoff>(offset_));
            file_.read(reinterpret_cast<char*>(buffers_[slot_].data()),
                       static_cast<std::streamsize>(bytes_));
            lock.lock();
            failed_ = !file_;
            pending_ = false;
            event_.notify_one();
        }
    }

    void schedule(std::size_t slot, std::uint64_t offset, std::size_t bytes) {
        std::lock_guard lock(mutex_);
        slot_ = slot;
        offset_ = offset;
        bytes_ = bytes;
        pending_ = true;
        event_.notify_one();
    }

    void wait() {
        std::unique_lock lock(mutex_);
        event_.wait(lock, [&]{ return !pending_; });
        if (failed_) throw std::runtime_error("Weight read failed at byte " + std::to_string(offset_));
    }

public:
    WeightStream(const std::string& path, std::size_t budget)
        : file_(path, std::ios::binary | std::ios::ate) {
        if (!file_ || file_.tellg() < 0) throw std::runtime_error("Cannot open weight stream");
        if (budget < 2 || budget / 2 > INT32_MAX) throw std::invalid_argument("Invalid weight stream budget");
        size_ = static_cast<std::uint64_t>(file_.tellg());
        for (auto& b : buffers_) b.resize(budget / 2);
        worker_ = std::thread([this]{ run(); });
    }
    ~WeightStream() {
        {
            std::lock_guard lock(mutex_);
            stop_ = true;
        }
        event_.notify_one();
        worker_.join();
    }
    std::size_t tile_bytes() const { return buffers_[0].size(); }
    std::uint64_t file_size() const { return size_; }
    std::uint64_t reads() const { return reads_; }
    std::uint64_t delivered_bytes() const { return delivered_; }

    template<class Consume>
    void rows(std::uint64_t start, std::size_t stride, std::size_t count, Consume consume) {
        if (!stride || stride > tile_bytes() || start > size_ || count > (size_ - start) / stride)
            throw std::out_of_range("Invalid weight span or row exceeds weight tile");
        if (!count) return;
        const auto capacity = tile_bytes() / stride;
        std::size_t slot = 0, first = 0, n = std::min(count, capacity);
        schedule(slot, start, n * stride);
        while (first < count) {
            wait();
            const auto next = std::min(capacity, count - first - n);
            if (next) schedule(1-slot, start + (first+n)*stride, next*stride);
            ++reads_;
            delivered_ += n*stride;
            try {
                consume(first, n, static_cast<const std::uint8_t*>(buffers_[slot].data()));
            } catch (...) {
                if (next) wait(); // drain the outstanding read before reuse
                throw;
            }
            first += n;
            n = next;
            slot = 1-slot;
        }
    }
};
} // namespace bhrama::weights

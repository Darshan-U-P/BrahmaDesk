#pragma once
#include "weight_stream.hpp"
#include "../memory/stream_budget.hpp"
#include <cuda_runtime_api.h>
#include <array>
#include <memory>

namespace bhrama::weights {
inline void require_cuda(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("FlashWeight: ") + cudaGetErrorString(e));
}

// Two exclusive leases. The single reader owns a lease until it hands the tile
// to the copy stream. Only a completed copy permits another write to the slot.
class PinnedPool {
    uint8_t *data_ = nullptr;
    size_t bytes_ = 0;
    double ms_ = 0;

  public:
    PinnedPool(size_t budget, bool enable, bool inject_failure = false) {
        if (!enable || budget < 2 || inject_failure)
            return;
        auto start = clock_ms();
        if (cudaHostAlloc(reinterpret_cast<void **>(&data_), budget, cudaHostAllocDefault) == cudaSuccess)
            bytes_ = budget;
        else {
            data_ = nullptr;
            cudaGetLastError();
        }
        ms_ = clock_ms() - start;
    }
    PinnedPool(const PinnedPool &) = delete;
    PinnedPool &operator=(const PinnedPool &) = delete;
    ~PinnedPool() {
        if (data_)
            cudaFreeHost(data_);
    }
    uint8_t *data() const { return data_; }
    double elapsed() const { return ms_; }
    size_t bytes() const { return bytes_; }
};
struct WeightEvent {
    cudaEvent_t handle{};
    WeightEvent() { require_cuda(cudaEventCreate(&handle)); }
    WeightEvent(const WeightEvent &) = delete;
    ~WeightEvent() { cudaEventDestroy(handle); }
    void mark(cudaStream_t stream = nullptr) { require_cuda(cudaEventRecord(handle, stream)); }
    void wait(cudaStream_t stream = nullptr) { require_cuda(cudaStreamWaitEvent(stream, handle, 0)); }
    double since(const WeightEvent &origin) const {
        float ms = 0;
        require_cuda(cudaEventElapsedTime(&ms, origin.handle, handle));
        return ms;
    }
};
struct TransferStats {
    double gap = 0;
    double copy = 0, compute = 0, overlap = 0, blocked = 0, fence = 0, completion = 0;
    size_t stalls = 0, peak = 0;
};
// All submissions belong to one inference owner (or its joined prediction worker).
// Event intervals use the same GPU clock, independent of CPU launch latency.
class WeightPipeline {
    struct Sample {
        WeightEvent start, end, before, after;
        bool copy = false;
    };
    std::array<Sample, 16> samples_;
    WeightEvent origin_, host_[2], device_[2];
    cudaStream_t stream_{};
    bool held_[2]{}, busy_[2]{};
    size_t head_ = 0, count_ = 0, depth_ = 0;
    double last_compute_end_ = 0, last_compute_start_ = 0;
    BhramaWeightPredictor &predictor_;
    StreamBudget *budget_;
    size_t pending_copies_ = 0;
    bool async_, failed_ = false;
    // A submission may fail between enqueue and event recording. Fence both
    // streams before propagating and require a fresh pipeline on model reload.
    void fail_closed() noexcept {
        failed_ = true;
        if (stream_)
            cudaStreamSynchronize(stream_);
        cudaStreamSynchronize(nullptr);
    }
    void healthy() const {
        if (failed_)
            throw std::runtime_error("Weight pipeline failed, reload the model");
    }
    void sync(WeightEvent &e) {
        auto code = cudaEventQuery(e.handle);
        if (code == cudaSuccess)
            return;
        if (code != cudaErrorNotReady)
            require_cuda(code);
        auto start = clock_ms();
        require_cuda(cudaEventSynchronize(e.handle));
        stats.fence += clock_ms() - start;
        ++stats.stalls;
    }
    void retire() {
        auto &s = samples_[head_];
        sync(s.copy ? s.after : s.end);
        double a = s.start.since(origin_), b = s.end.since(origin_);
        if (s.copy) {
            if (budget_) {
                budget_->end(false);
                --pending_copies_;
            }
            stats.copy += b - a;
            stats.blocked += s.after.since(s.before);
            stats.completion += s.after.since(s.start);
            BhramaWeightPredictor::sample(predictor_.copy, b - a);
            // Copy i+1 can overlap only the preceding GEMV when streamed
            // tile by tile. Count intersections with the last compute interval.
            stats.overlap += std::max(0., std::min(b, last_compute_end_) - std::max(a, last_compute_start_));
        } else {
            stats.compute += b - a;
            if (last_compute_end_ > 0) stats.gap += std::max(0., a - last_compute_end_);
            BhramaWeightPredictor::sample(predictor_.compute, b - a);
            last_compute_start_ = a;
            last_compute_end_ = b;
        }
        head_ = (head_ + 1) % samples_.size();
        --count_;
    }
    Sample &reserve(bool copy) {
        if (count_ == samples_.size())
            retire();
        auto &s = samples_[(head_ + count_) % samples_.size()];
        ++count_;
        s.copy = copy;
        return s;
    }

  public:
    TransferStats stats;
    WeightPipeline(BhramaWeightPredictor &p, bool async, StreamBudget *budget = nullptr)
        : predictor_(p), budget_(budget), async_(async) {
        origin_.mark();
        require_cuda(cudaEventSynchronize(origin_.handle));
        if (async_)
            require_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    }
    WeightPipeline(const WeightPipeline &) = delete;
    ~WeightPipeline() {
        // Also drain submissions for which a later event record failed.
        if (stream_)
            cudaStreamSynchronize(stream_);
        cudaStreamSynchronize(nullptr);
        if (stream_)
            cudaStreamDestroy(stream_);
        while (pending_copies_) {
            budget_->end(false);
            --pending_copies_;
        }
    }
    bool host_ready(size_t i) const {
        healthy();
        if (i >= 2)
            return false;
        if (!held_[i])
            return true;
        auto status = cudaEventQuery(host_[i].handle);
        if (status == cudaErrorNotReady)
            return false;
        require_cuda(status);
        return true;
    }
    void release_host(size_t i) {
        healthy();
        if (i < 2 && held_[i]) {
            sync(host_[i]);
            held_[i] = false;
            --depth_;
        }
    }
    void copy(void *dst, const void *src, size_t bytes, size_t slot, int scratch = -1,
              bool immutable = false) try {
        healthy();
        if (!src || !dst || !bytes || slot > 2 || scratch > 1)
            throw std::invalid_argument("invalid weight tile");
        if (slot < 2)
            release_host(slot);
        if (scratch >= 0 && busy_[scratch])
            device_[scratch].wait(stream_);
        auto &s = reserve(true);
        if (!async_)
            s.before.mark();
        s.start.mark(stream_);
        if (async_)
            require_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream_));
        else
            require_cuda(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
        s.end.mark(stream_);
        if (budget_) {
            budget_->begin(false);
            ++pending_copies_;
        }
        if (slot < 2) {
            host_[slot].mark(stream_);
            held_[slot] = true;
            stats.peak = std::max(stats.peak, ++depth_);
        }
        if (async_) {
            s.before.mark();
            s.end.wait();
        }
        s.after.mark();
        // A host-cache pointer has no reader lease. Do not let LRU evict it
        // while CUDA may still be using it.
        if (slot == 2 && !immutable)
            sync(s.end);
    } catch (...) {
        fail_closed();
        throw;
    }
    template <class Launch> void gemv(Launch launch, int scratch = -1) try {
        healthy();
        if (scratch > 1)
            throw std::invalid_argument("invalid device slot");
        auto &s = reserve(false);
        s.start.mark();
        launch();
        s.end.mark();
        if (scratch >= 0) {
            device_[scratch].mark();
            busy_[scratch] = true;
        }
    } catch (...) {
        fail_closed();
        throw;
    }
    void drain() {
        healthy();
        while (count_)
            retire();
        for (size_t i = 0; i < 2; ++i)
            release_host(i);
    }
};
} // namespace bhrama::weights

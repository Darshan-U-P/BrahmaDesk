#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace bhrama::cuda_attention {

struct AttentionTiming {
    double write_ms = 0.0;
    double h2d_ms = 0.0;
    double kernel_ms = 0.0;
    double d2h_ms = 0.0;
    bool detail = false;
    double score_ms = 0, wait_ms = 0, launch_ms = 0, staging_ms = 0;
    double softmax_cycles = 0, aggregation_cycles = 0;
};

// KV pointers refer to FlashKV blocks laid out as [K plane | V plane]. The
// caller must keep each block alive and immutable until run() returns.
class CUDAAttentionEngine {
public:
    CUDAAttentionEngine();
    ~CUDAAttentionEngine();
    CUDAAttentionEngine(const CUDAAttentionEngine&) = delete;
    CUDAAttentionEngine& operator=(const CUDAAttentionEngine&) = delete;

    bool initialize(int n_heads, int n_kv_heads, int head_dim, int max_context, int block_tokens);
    bool run(
        const float* query_host,
        const float* const* kv_block_device_ptrs,
        size_t num_blocks,
        int context_len,
        float* output_host,
        AttentionTiming* timing = nullptr,
        // When supplied, Q, K, V and output are device pointers on the default stream.
        const float* key = nullptr, const float* value = nullptr, int batch = 1, float* peaks = nullptr,
        void* const* ready_events = nullptr, size_t event_count = 0, bool shared_softmax = false
    );
    void shutdown();
    bool is_initialized() const noexcept;
    uint64_t allocated_device_bytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace bhrama::cuda_attention

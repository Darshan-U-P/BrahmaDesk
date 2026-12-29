#pragma once
#include <cstddef>
#include <cstdint>

namespace bhrama_cuda {

struct Profile {
    double expert_copy_ms = 0;
    size_t h2d = 0, d2h = 0, uploads = 0, downloads = 0, kernels = 0;
    double upload_ms = 0, download_ms = 0, kernel_ms = 0, wait_ms = 0;
    bool failed = false, counts_only = false;
};
void profile(Profile* destination);
bool init(size_t* free_bytes_out, size_t* total_bytes_out, char* device_name_out, size_t name_cap);
bool overwrite_expert(void* dst, const void* src, size_t bytes);
void* alloc_and_upload(const void* host_ptr, size_t bytes);
void* alloc_and_upload_async(const void* host_ptr, size_t bytes);
bool sync_prefetch_stream();
void* alloc_pinned(size_t bytes);
void free_pinned(void* ptr);
void* alloc_weight_tile(size_t bytes);
bool upload_weight_tile(void* dst, const void* src, size_t bytes);
void free_device(void* ptr);
bool supports_ggml_type(int ggml_type) noexcept;
bool alloc_scratch(size_t max_in_floats, size_t max_out_floats);
enum class ActivationSlot : int { X, XB, XB2, Q, K, V, HB, HB2, LOGITS, COUNT };
bool alloc_activations(
    size_t n_embd, size_t q_dim, size_t kv_dim, size_t n_ff, size_t n_vocab,
    size_t total_budget_bytes, size_t* allocated_bytes_out = nullptr
);
void* activation_buffer(ActivationSlot slot);
size_t activation_bytes() noexcept;
bool upload(void* device_dst, const float* host_src, size_t count);
bool download(float* host_dst, const void* device_src, size_t count);
bool add_bias_device(float* device_values, const float* device_bias, size_t count, int batch=1);
bool rms_norm_device(float* device_out, const float* device_x, const float* device_norm,
                     int row_width, int rows, float epsilon);
bool rope_device(float* device_values, const float* device_cos, const float* device_sin,
                 int n_heads, int head_dim, bool neox_style, int batch=1);
bool add_device(float* device_dst, const float* device_a, const float* device_b, size_t count);
bool add_scaled_device(float* device_dst, const float* device_src, float scale, size_t count);
bool zero_device(float* device_dst, size_t count, const char** error = nullptr);
bool silu_mul_device(float* device_a, const float* device_b, size_t count);
// Pass cached addresses by value so the launch owns its pointer table.
struct ExpertMatrices {
    const void* weights[8];
};
bool routed_gemv_device(const ExpertMatrices& weights, int count, int type, int rows, int cols,
                        size_t stride, const float* input, float* output, bool shared_input);
bool moe_route_topk_device(
    const float* d_x,
    const float* d_router_w,
    const float* d_router_bias,
    int n_embd,
    int n_expert,
    int top_k,
    bool norm_topk_prob,
    int32_t* d_indices_out,
    float* d_weights_out,
    int32_t* h_indices_pinned_out,
    int batch
);
bool moe_gate_up_silu_device(
    const void* d_gate, int gate_type,
    const void* d_up, int up_type,
    int64_t rows, int64_t cols, size_t gate_row_bytes, size_t up_row_bytes,
    const float* d_x_base,
    const int32_t* d_token_indices,
    int active_count,
    float* d_out
);
bool moe_down_add_device(
    const void* d_down, int down_type,
    int64_t rows, int64_t cols, size_t row_bytes,
    const float* d_hb,
    const int32_t* d_token_indices,
    const float* d_route_weights,
    const int32_t* d_weight_indices,
    int active_count,
    float* d_accum_base,
    float fixed_scale = 1.0f
);
bool matmul_vec_device(
    const void* d_weight, int ggml_type, int64_t rows, int64_t cols, size_t row_bytes,
    const float* d_x, float* d_out, int batch=1
);
bool synchronize();
void free_scratch();

// Runs y[rows] = W[rows, cols] * x[cols] on the GPU using quantized weights in VRAM.
// ggml_type matches GGMLType enum: 0=F32, 1=F16, 2=Q4_0, 8=Q8_0, 12=Q4_K, 14=Q6_K, 30=BF16.
bool matmul_vec(
    const void* d_weight,
    int ggml_type,
    int64_t rows,
    int64_t cols,
    size_t row_bytes,
    const float* h_x,
    float* h_out
);

} // namespace bhrama_cuda

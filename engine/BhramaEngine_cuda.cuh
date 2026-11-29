#pragma once
#include <cstddef>
#include <cstdint>

namespace bhrama_cuda {

bool init(size_t* free_bytes_out, size_t* total_bytes_out, char* device_name_out, size_t name_cap);
void* alloc_and_upload(const void* host_ptr, size_t bytes);
void free_device(void* ptr);
bool alloc_scratch(size_t max_in_floats, size_t max_out_floats);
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

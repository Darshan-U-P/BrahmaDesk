#include "BhramaEngine_cuda.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstring>

namespace bhrama_cuda {

static float* g_d_x = nullptr;
static float* g_d_out = nullptr;
static size_t g_max_x = 0;
static size_t g_max_out = 0;

#pragma pack(push, 1)
struct BlockQ4_0 { uint16_t d; uint8_t qs[16]; };
struct BlockQ8_0 { uint16_t d; int8_t qs[32]; };
struct BlockQ4_K { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct BlockQ6_K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
#pragma pack(pop)

__device__ __forceinline__ float d_fp16_to_fp32(uint16_t h) {
    __half hv;
    memcpy(&hv, &h, sizeof(hv));
    return __half2float(hv);
}

__device__ __forceinline__ float d_bf16_to_fp32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

// One warp (32 threads) computes one output row.
template <int WARPS_PER_BLOCK>
__global__ void kernel_gemv(
    const uint8_t* __restrict__ W,
    int ggml_type,
    int64_t rows,
    int64_t cols,
    size_t row_bytes,
    const float* __restrict__ x,
    float* __restrict__ out
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int64_t row = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_id;
    if (row >= rows) return;

    const uint8_t* row_ptr = W + static_cast<size_t>(row) * row_bytes;
    float sum = 0.0f;

    if (ggml_type == 0) { // F32
        const float* w = reinterpret_cast<const float*>(row_ptr);
        for (int64_t i = lane; i < cols; i += 32) sum += w[i] * x[i];
    } else if (ggml_type == 1) { // F16
        const uint16_t* w = reinterpret_cast<const uint16_t*>(row_ptr);
        for (int64_t i = lane; i < cols; i += 32) sum += d_fp16_to_fp32(w[i]) * x[i];
    } else if (ggml_type == 30) { // BF16
        const uint16_t* w = reinterpret_cast<const uint16_t*>(row_ptr);
        for (int64_t i = lane; i < cols; i += 32) sum += d_bf16_to_fp32(w[i]) * x[i];
    } else if (ggml_type == 8) { // Q8_0
        const BlockQ8_0* blocks = reinterpret_cast<const BlockQ8_0*>(row_ptr);
        int64_t nb = cols / 32;
        for (int64_t b = 0; b < nb; ++b) {
            float d = d_fp16_to_fp32(blocks[b].d);
            sum += d * static_cast<float>(blocks[b].qs[lane]) * x[b * 32 + lane];
        }
    } else if (ggml_type == 2) { // Q4_0
        const BlockQ4_0* blocks = reinterpret_cast<const BlockQ4_0*>(row_ptr);
        int64_t nb = cols / 32;
        if (lane < 16) {
            for (int64_t b = 0; b < nb; ++b) {
                float d = d_fp16_to_fp32(blocks[b].d);
                uint8_t q = blocks[b].qs[lane];
                int x0 = (q & 0x0F) - 8;
                int x1 = (q >> 4) - 8;
                sum += d * (static_cast<float>(x0) * x[b * 32 + lane] +
                            static_cast<float>(x1) * x[b * 32 + lane + 16]);
            }
        }
    } else if (ggml_type == 12) { // Q4_K (256 weights per block, 32 lanes -> 8 elements/lane)
        const BlockQ4_K* blocks = reinterpret_cast<const BlockQ4_K*>(row_ptr);
        int64_t nb = cols / 256;
        for (int64_t b = 0; b < nb; ++b) {
            const float d = d_fp16_to_fp32(blocks[b].d);
            const float dmin = d_fp16_to_fp32(blocks[b].dmin);
            const uint8_t* sc_arr = blocks[b].scales;
            const uint8_t* qs = blocks[b].qs;
            const float* xb = x + b * 256;

            for (int k = 0; k < 4; ++k) {
                int j0 = k * 2;
                int j1 = k * 2 + 1;
                uint8_t sc1, m1, sc2, m2;
                if (j0 < 4) {
                    sc1 = sc_arr[j0] & 63; m1 = sc_arr[j0 + 4] & 63;
                } else {
                    sc1 = (sc_arr[j0 + 4] & 0xF) | ((sc_arr[j0 - 4] >> 6) << 4);
                    m1  = (sc_arr[j0 + 4] >> 4)  | ((sc_arr[j0] >> 6) << 4);
                }
                if (j1 < 4) {
                    sc2 = sc_arr[j1] & 63; m2 = sc_arr[j1 + 4] & 63;
                } else {
                    sc2 = (sc_arr[j1 + 4] & 0xF) | ((sc_arr[j1 - 4] >> 6) << 4);
                    m2  = (sc_arr[j1 + 4] >> 4)  | ((sc_arr[j1] >> 6) << 4);
                }
                uint8_t qbyte = qs[k * 32 + lane];
                float w0 = d * sc1 * static_cast<float>(qbyte & 0xF) - dmin * m1;
                float w1 = d * sc2 * static_cast<float>(qbyte >> 4)  - dmin * m2;
                sum += w0 * xb[k * 64 + lane] + w1 * xb[k * 64 + 32 + lane];
            }
        }
    } else if (ggml_type == 14) { // Q6_K (256 weights per block, 32 lanes -> 8 elements/lane)
        const BlockQ6_K* blocks = reinterpret_cast<const BlockQ6_K*>(row_ptr);
        int64_t nb = cols / 256;
        int is = lane / 16;
        for (int64_t b = 0; b < nb; ++b) {
            const float d = d_fp16_to_fp32(blocks[b].d);
            const uint8_t* ql = blocks[b].ql;
            const uint8_t* qh = blocks[b].qh;
            const int8_t* sc = blocks[b].scales;
            const float* xb = x + b * 256;

            for (int half = 0; half < 2; ++half) {
                const uint8_t* qlh = ql + half * 64;
                const uint8_t* qhh = qh + half * 32;
                const int8_t*  sch = sc + half * 8;
                const float*   xh  = xb + half * 128;

                int8_t q1 = static_cast<int8_t>((qlh[lane +  0] & 0xF) | (((qhh[lane] >> 0) & 3) << 4)) - 32;
                int8_t q2 = static_cast<int8_t>((qlh[lane + 32] & 0xF) | (((qhh[lane] >> 2) & 3) << 4)) - 32;
                int8_t q3 = static_cast<int8_t>((qlh[lane +  0] >> 4)  | (((qhh[lane] >> 4) & 3) << 4)) - 32;
                int8_t q4 = static_cast<int8_t>((qlh[lane + 32] >> 4)  | (((qhh[lane] >> 6) & 3) << 4)) - 32;

                sum += d * (sch[is + 0] * q1 * xh[lane +  0] +
                            sch[is + 2] * q2 * xh[lane + 32] +
                            sch[is + 4] * q3 * xh[lane + 64] +
                            sch[is + 6] * q4 * xh[lane + 96]);
            }
        }
    }

    sum = warp_reduce_sum(sum);
    if (lane == 0) out[row] = sum;
}

bool init(size_t* free_bytes_out, size_t* total_bytes_out, char* device_name_out, size_t name_cap) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return false;
    if (cudaSetDevice(0) != cudaSuccess) return false;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return false;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return false;
    if (free_bytes_out) *free_bytes_out = free_b;
    if (total_bytes_out) *total_bytes_out = total_b;
    if (device_name_out && name_cap > 0) {
        std::snprintf(device_name_out, name_cap, "%s", prop.name);
    }
    return true;
}

void* alloc_and_upload(const void* host_ptr, size_t bytes) {
    if (!host_ptr || bytes == 0) return nullptr;
    void* d_ptr = nullptr;
    if (cudaMalloc(&d_ptr, bytes) != cudaSuccess) return nullptr;
    if (cudaMemcpy(d_ptr, host_ptr, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_ptr);
        return nullptr;
    }
    return d_ptr;
}

void free_device(void* ptr) {
    if (ptr) cudaFree(ptr);
}

bool alloc_scratch(size_t max_in_floats, size_t max_out_floats) {
    free_scratch();
    if (cudaMalloc(&g_d_x, max_in_floats * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&g_d_out, max_out_floats * sizeof(float)) != cudaSuccess) {
        cudaFree(g_d_x);
        g_d_x = nullptr;
        return false;
    }
    g_max_x = max_in_floats;
    g_max_out = max_out_floats;
    return true;
}

void free_scratch() {
    if (g_d_x) { cudaFree(g_d_x); g_d_x = nullptr; }
    if (g_d_out) { cudaFree(g_d_out); g_d_out = nullptr; }
    g_max_x = 0;
    g_max_out = 0;
}

bool matmul_vec(
    const void* d_weight,
    int ggml_type,
    int64_t rows,
    int64_t cols,
    size_t row_bytes,
    const float* h_x,
    float* h_out
) {
    if (!d_weight || !g_d_x || !g_d_out) return false;
    if (static_cast<size_t>(cols) > g_max_x || static_cast<size_t>(rows) > g_max_out) return false;

    if (cudaMemcpy(g_d_x, h_x, static_cast<size_t>(cols) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
        return false;

    constexpr int WARPS_PER_BLOCK = 4;
    int threads = WARPS_PER_BLOCK * 32;
    int blocks = static_cast<int>((rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    kernel_gemv<WARPS_PER_BLOCK><<<blocks, threads>>>(
        static_cast<const uint8_t*>(d_weight),
        ggml_type,
        rows,
        cols,
        row_bytes,
        g_d_x,
        g_d_out
    );
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cudaMemcpy(h_out, g_d_out, static_cast<size_t>(rows) * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        return false;
    return true;
}

} // namespace bhrama_cuda

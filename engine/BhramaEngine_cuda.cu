#include "BhramaEngine_cuda.cuh"
#include "core/extra_quant.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstring>
#include <limits>
#include <chrono>

namespace bhrama_cuda {

static thread_local Profile* metrics = nullptr;
void profile(Profile* destination) { metrics = destination; }

// Diagnostic mode only. Serialize samples to keep event intervals disjoint.
struct Sample {
    cudaEvent_t start{}, end{};
    Profile* m = metrics;
    size_t bytes;
    bool up;
    explicit Sample(size_t n = 0, bool upload = false) : bytes(n), up(upload) {
        if (m && m->counts_only) {
            if (!bytes) ++m->kernels;
            else if (up) { ++m->uploads; m->h2d += bytes; }
            else { ++m->downloads; m->d2h += bytes; }
            m = nullptr;
        }
        if (m && (cudaEventCreate(&start) != cudaSuccess || cudaEventCreate(&end) != cudaSuccess ||
                  cudaEventRecord(start) != cudaSuccess)) m->failed = true;
    }
    ~Sample() {
        if (!m) return;
        float ms = 0;
        if (!m->failed && cudaEventRecord(end) == cudaSuccess) {
            auto t = std::chrono::steady_clock::now();
            auto status = cudaEventSynchronize(end);
            m->wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-t).count();
            if (status != cudaSuccess || cudaEventElapsedTime(&ms,start,end) != cudaSuccess) m->failed = true;
            else if (!bytes) { ++m->kernels; m->kernel_ms += ms; }
            else if (up) { ++m->uploads; m->h2d += bytes; m->upload_ms += ms; }
            else { ++m->downloads; m->d2h += bytes; m->download_ms += ms; }
        } else m->failed = true;
        if (start) cudaEventDestroy(start);
        if (end) cudaEventDestroy(end);
    }
};

static float* g_d_x = nullptr;
static float* g_d_out = nullptr;
static size_t g_max_x = 0;
static size_t g_max_out = 0;
static float* g_activations[static_cast<int>(ActivationSlot::COUNT)] = {};
static size_t g_activation_sizes[static_cast<int>(ActivationSlot::COUNT)] = {};
static size_t g_activation_bytes = 0;
static cudaStream_t g_prefetch_stream = nullptr;
static float* g_d_router_logits = nullptr;
static size_t g_d_router_logits_cap = 0;

static cudaStream_t get_prefetch_stream() {
    if (!g_prefetch_stream) {
        cudaStreamCreateWithFlags(&g_prefetch_stream, cudaStreamNonBlocking);
    }
    return g_prefetch_stream;
}

__global__ void add_bias_kernel(float* x, const float* bias, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[blockIdx.y*n+i] += bias[i];
}

__global__ void add_kernel(float* dst, const float* a, const float* b, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = a[i] + b[i];
}

__global__ void silu_mul_kernel(float* a, const float* b, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float x = a[i];
        a[i] = (x / (1.0f + expf(-x))) * b[i];
    }
}

__global__ void rms_norm_kernel(float* out, const float* x, const float* norm,
                                int row_width, int rows, float epsilon) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    __shared__ float partial[256];
    float sum = 0.0f;
    const float* row_x = x + static_cast<size_t>(row) * row_width;
    for (int i = static_cast<int>(threadIdx.x); i < row_width; i += static_cast<int>(blockDim.x)) sum += row_x[i] * row_x[i];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }
    const float scale = rsqrtf(partial[0] / static_cast<float>(row_width) + epsilon);
    float* row_out = out + static_cast<size_t>(row) * row_width;
    for (int i = static_cast<int>(threadIdx.x); i < row_width; i += static_cast<int>(blockDim.x)) row_out[i] = row_x[i] * scale * norm[i];
}

__global__ void rope_kernel(float* values, const float* cos_row, const float* sin_row,
                            int n_heads, int head_dim, bool neox_style) {
    const int half = head_dim / 2;
    const int pair = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int pairs = n_heads * half;
    if (pair >= pairs) return;
    const int head = pair / half;
    const int i = pair - head * half;
    cos_row += blockIdx.y * half;
    sin_row += blockIdx.y * half;
    float* h = values + (blockIdx.y*n_heads + head) * head_dim;
    const int i0 = neox_style ? i : 2 * i;
    const int i1 = neox_style ? i + half : 2 * i + 1;
    const float x0 = h[i0], x1 = h[i1], c = cos_row[i], s = sin_row[i];
    h[i0] = x0 * c - x1 * s;
    h[i1] = x0 * s + x1 * c;
}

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

struct PackedHalf {
    __host__ __device__ float operator()(const uint8_t* p) const {
        uint16_t bits=uint16_t(p[0]) | uint16_t(p[1]<<8);
        __half h;
        memcpy(&h,&bits,2);
        return __half2float(h);
    }
};

// Q5_0 prompt projection. Keep the same lane-to-column mapping as GEMV,
// but unpack the block only once for up to eight activation vectors.
__global__ void q5_zero_prompt(const uint8_t* weights, int64_t rows, int64_t cols,
                                size_t stride, const float* x, float* out, int batch) {
    const int lane = threadIdx.x & 31;
    const int64_t row = int64_t(blockIdx.x)*4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int first = blockIdx.y * 8;
    float sums[8] = {};
    auto block = weights + row * stride;
    for (int64_t c = 0; c < cols; c += 32, block += 22) {
        const int lo = (block[6 + (lane & 15)] >> ((lane >> 4)*4)) & 15;
        const int hi = (block[2 + (lane >> 3)] >> (lane & 7)) & 1;
        float w = PackedHalf{}(block) * (lo + hi*16 - 16);
        #pragma unroll
        for (int j=0; j<8; ++j)
            if (first+j < batch) sums[j] += w * x[(first+j)*cols + c + lane];
    }
    #pragma unroll
    for (int j=0; j<8; ++j) {
        float value = warp_reduce_sum(sums[j]);
        if (!lane && first+j < batch) out[(first+j)*rows + row] = value;
    }
}

// One warp (32 threads) computes one output row.
template <int WARPS_PER_BLOCK, int TILE>
__device__ __forceinline__ void gemv_body(
    const uint8_t* __restrict__ W,
    int ggml_type,
    int64_t rows,
    int64_t cols,
    size_t row_bytes,
    const float* __restrict__ x,
    float* __restrict__ out, int batch=1
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int64_t row = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_id;
    if (row >= rows) return;

    const int first = blockIdx.y*TILE;
    x += size_t(first)*cols;
    float sums[TILE] = {};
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
                #pragma unroll
                for (int j=0; j<TILE; ++j) {
                    const float* in = xb + (first+j < batch ? j*cols : 0);
                    sums[j] += w0*in[k*64+lane] + w1*in[k*64+32+lane];
                }
            }
        }
    } else if (ggml_type == 13) { // Q5_K. Reuse each unpacked value across a prompt tile.
        for (int64_t start=0; start<cols; start+=256,row_ptr+=176) {
            const float d=PackedHalf{}(row_ptr), m=PackedHalf{}(row_ptr+2);
            const auto s=row_ptr+4;
            const unsigned high=row_ptr[16+lane];
            #pragma unroll
            for (int g=0;g<8;++g) {
                const int sc=g<4 ? s[g]&63 : (s[g+4]&15)|((s[g-4]>>6)<<4);
                const int mn=g<4 ? s[g+4]&63 : (s[g+4]>>4)|((s[g]>>6)<<4);
                const int q=((row_ptr[48+32*(g/2)+lane]>>(4*(g&1)))&15)|(((high>>g)&1)<<4);
                const float value=d*sc*q-m*mn;
                #pragma unroll
                for(int j=0;j<TILE;++j)
                    if(first+j<batch) sums[j]+=value*x[j*cols+start+g*32+lane];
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

                #pragma unroll
                for (int j=0; j<TILE; ++j) {
                    const float* in = xh + (first+j < batch ? j*cols : 0);
                    sums[j] += d * (sch[is + 0] * q1 * in[lane +  0] +
                            sch[is + 2] * q2 * in[lane + 32] +
                            sch[is + 4] * q3 * in[lane + 64] +
                            sch[is + 6] * q4 * in[lane + 96]);
                }
            }
        }
    } else {
        const auto format=bhrama::quant::layout(ggml_type);
        if(!format.width) return;
        for(int64_t start=0;start<cols;start+=format.width,row_ptr+=format.bytes)
            for(int i=lane;i<format.width;i+=32)
                sum+=bhrama::quant::element(ggml_type,row_ptr,i,PackedHalf{})*x[start+i];
    }

    if(ggml_type!=12 && ggml_type!=13 && ggml_type!=14) sums[0]=sum;
    #pragma unroll
    for (int j=0; j<TILE; ++j) {
        float result = warp_reduce_sum(sums[j]);
        if (!lane && first+j < batch) out[(first+j)*rows+row] = result;
    }
}

template <int WARPS_PER_BLOCK, int TILE=1>
__global__ void kernel_gemv(const uint8_t* W, int type, int64_t rows, int64_t cols,
                            size_t stride, const float* x, float* out, int batch=1) {
    gemv_body<WARPS_PER_BLOCK,TILE>(W,type,rows,cols,stride,x,out,batch);
}

// Each Z slice runs the same single-token reduction as kernel_gemv.
__global__ void routed_gemv(ExpertMatrices matrices, int type, int rows, int cols,
                            size_t stride, const float* x, float* out, bool shared_input) {
    const size_t i = blockIdx.z;
    gemv_body<4,1>(static_cast<const uint8_t*>(matrices.weights[i]),type,rows,cols,stride,
                   x+(shared_input ? 0 : i*cols),out+i*rows,1);
}

bool routed_gemv_device(const ExpertMatrices& matrices, int count, int type, int rows, int cols,
                        size_t stride, const float* input, float* output, bool shared_input) {
    if (count < 1 || count > 8 || !input || !output || !stride || rows <= 0 || cols <= 0 ||
        !supports_ggml_type(type)) return false;
    for (int i=0; i<count; ++i) if (!matrices.weights[i]) return false;
    Sample sample;
    routed_gemv<<<dim3((rows+3)/4,1,count),128>>>(matrices,type,rows,cols,stride,input,output,shared_input);
    return cudaGetLastError()==cudaSuccess;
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
    auto allocation = cudaMalloc(&d_ptr, bytes);
    if (allocation != cudaSuccess) {
        if (allocation == cudaErrorMemoryAllocation) cudaGetLastError();
        return nullptr;
    }
    if (!overwrite_expert(d_ptr, host_ptr, bytes)) {
        cudaFree(d_ptr);
        return nullptr;
    }
    return d_ptr;
}

// Expert GEMVs and synchronous copies share the default CUDA stream.
bool overwrite_expert(void* d_ptr, const void* host_ptr, size_t bytes) {
    const auto start = metrics ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (cudaMemcpy(d_ptr, host_ptr, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }
    if (metrics) metrics->expert_copy_ms += std::chrono::duration<double,std::milli>(
        std::chrono::steady_clock::now()-start).count();
    return true;
}

void* alloc_pinned(size_t bytes) {
    if (!bytes) return nullptr;
    void* ptr = nullptr;
    if (cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    return ptr;
}

void free_pinned(void* ptr) {
    if (ptr) cudaFreeHost(ptr);
}

void* alloc_and_upload_async(const void* host_ptr, size_t bytes) {
    if (!host_ptr || bytes == 0) return nullptr;
    void* d_ptr = nullptr;
    auto allocation = cudaMalloc(&d_ptr, bytes);
    if (allocation != cudaSuccess) {
        if (allocation == cudaErrorMemoryAllocation) cudaGetLastError();
        return nullptr;
    }
    cudaStream_t stream = get_prefetch_stream();
    if (!stream || cudaMemcpyAsync(d_ptr, host_ptr, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        cudaFree(d_ptr);
        return nullptr;
    }
    return d_ptr;
}

bool sync_prefetch_stream() {
    if (!g_prefetch_stream) return true;
    return cudaStreamSynchronize(g_prefetch_stream) == cudaSuccess;
}

void* alloc_weight_tile(size_t bytes) {
    void* tile = nullptr;
    if (!bytes || cudaMalloc(&tile, bytes) != cudaSuccess) return nullptr;
    return tile;
}

bool upload_weight_tile(void* dst, const void* src, size_t bytes) {
    Sample sample(bytes, true);
    return cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
}

void free_device(void* ptr) {
    if (ptr) cudaFree(ptr);
}

bool supports_ggml_type(int ggml_type) noexcept {
    return ggml_type == 0 || ggml_type == 1 || ggml_type == 2 || ggml_type == 8 ||
           ggml_type == 12 || ggml_type == 13 || ggml_type == 14 || ggml_type == 30 || bhrama::quant::layout(ggml_type).width!=0;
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

bool alloc_activations(
    size_t n_embd, size_t q_dim, size_t kv_dim, size_t n_ff, size_t n_vocab,
    size_t total_budget_bytes, size_t* allocated_bytes_out
) {
    const size_t counts[static_cast<int>(ActivationSlot::COUNT)] = {
        n_embd, n_embd, q_dim, q_dim, kv_dim, kv_dim, n_ff, n_ff, n_vocab
    };
    size_t requested = 0;
    for (size_t count : counts) {
        if (count > (std::numeric_limits<size_t>::max() - requested) / sizeof(float)) return false;
        requested += count * sizeof(float);
    }
    const size_t staging = (g_max_x + g_max_out) * sizeof(float);
    if (total_budget_bytes && (staging > total_budget_bytes || requested > total_budget_bytes - staging)) return false;
    for (int i = 0; i < static_cast<int>(ActivationSlot::COUNT); ++i) {
        if (!counts[i]) continue;
        if (cudaMalloc(&g_activations[i], counts[i] * sizeof(float)) != cudaSuccess) {
            for (float*& ptr : g_activations) { if (ptr) cudaFree(ptr); ptr = nullptr; }
            for (size_t& bytes : g_activation_sizes) bytes = 0;
            g_activation_bytes = 0;
            return false;
        }
        g_activation_sizes[i] = counts[i] * sizeof(float);
    }
    g_activation_bytes = requested;
    if (allocated_bytes_out) *allocated_bytes_out = staging + requested;
    return true;
}

void* activation_buffer(ActivationSlot slot) {
    const int i = static_cast<int>(slot);
    if (i < 0 || i >= static_cast<int>(ActivationSlot::COUNT)) return nullptr;
    return g_activations[i];
}

size_t activation_bytes() noexcept { return g_activation_bytes; }

bool upload(void* device_dst, const float* host_src, size_t count) {
    if (!device_dst || !host_src || !count) return false;
    Sample sample(count * sizeof(float), true);
    return cudaMemcpy(device_dst, host_src, count * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
}

bool download(float* host_dst, const void* device_src, size_t count) {
    if (!host_dst || !device_src || !count) return false;
    Sample sample(count * sizeof(float), false);
    return cudaMemcpy(host_dst, device_src, count * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool add_bias_device(float* device_values, const float* device_bias, size_t count, int batch) {
    if (!count) return true;
    if (!device_values || !device_bias) return false;
    Sample sample;
    add_bias_kernel<<<dim3((count+255)/256,batch), 256>>>(device_values, device_bias, count);
    return cudaGetLastError() == cudaSuccess;
}

bool rms_norm_device(float* device_out, const float* device_x, const float* device_norm,
                     int row_width, int rows, float epsilon) {
    if (!device_out || !device_x || !device_norm || row_width <= 0 || rows <= 0 || !(epsilon > 0.0f)) return false;
    Sample sample;
    rms_norm_kernel<<<rows, 256>>>(device_out, device_x, device_norm, row_width, rows, epsilon);
    return cudaGetLastError() == cudaSuccess;
}

bool rope_device(float* device_values, const float* device_cos, const float* device_sin,
                 int n_heads, int head_dim, bool neox_style, int batch) {
    if (!device_values || !device_cos || !device_sin || n_heads <= 0 || head_dim <= 0 || (head_dim & 1)) return false;
    const int pairs = n_heads * (head_dim / 2);
    Sample sample;
    rope_kernel<<<dim3((pairs+255)/256,batch), 256>>>(device_values, device_cos, device_sin, n_heads, head_dim, neox_style);
    return cudaGetLastError() == cudaSuccess;
}

__global__ void add_scaled_kernel(float* dst, const float* src, float scale, size_t count) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) dst[i] += scale * src[i];
}

bool add_device(float* device_dst, const float* device_a, const float* device_b, size_t count) {
    if (!count) return true;
    if (!device_dst || !device_a || !device_b) return false;
    Sample sample;
    add_kernel<<<static_cast<unsigned>((count + 255) / 256), 256>>>(device_dst, device_a, device_b, count);
    return cudaGetLastError() == cudaSuccess;
}

bool add_scaled_device(float* device_dst, const float* device_src, float scale, size_t count) {
    if (!count) return true;
    if (!device_dst || !device_src) return false;
    Sample sample;
    add_scaled_kernel<<<static_cast<unsigned>((count + 255) / 256), 256>>>(device_dst, device_src, scale, count);
    return cudaGetLastError() == cudaSuccess;
}

bool zero_device(float* device_dst, size_t count, const char** error) {
    if (!count) return true;
    if (!device_dst) return false;
    const auto status = cudaMemset(device_dst, 0, count * sizeof(float));
    if (status != cudaSuccess && error) *error = cudaGetErrorString(status);
    return status == cudaSuccess;
}

bool silu_mul_device(float* device_a, const float* device_b, size_t count) {
    if (!count) return true;
    if (!device_a || !device_b) return false;
    Sample sample;
    silu_mul_kernel<<<static_cast<unsigned>((count + 255) / 256), 256>>>(device_a, device_b, count);
    return cudaGetLastError() == cudaSuccess;
}

void free_scratch() {
    cudaDeviceSynchronize();
    if (g_prefetch_stream) { cudaStreamDestroy(g_prefetch_stream); g_prefetch_stream = nullptr; }
    if (g_d_router_logits) { cudaFree(g_d_router_logits); g_d_router_logits = nullptr; }
    g_d_router_logits_cap = 0;
    if (g_d_x) { cudaFree(g_d_x); g_d_x = nullptr; }
    if (g_d_out) { cudaFree(g_d_out); g_d_out = nullptr; }
    for (float*& ptr : g_activations) { if (ptr) cudaFree(ptr); ptr = nullptr; }
    for (size_t& bytes : g_activation_sizes) bytes = 0;
    g_activation_bytes = 0;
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
    if (!d_weight || !g_d_x || !g_d_out || !supports_ggml_type(ggml_type)) return false;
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

bool matmul_vec_device(
    const void* d_weight, int ggml_type, int64_t rows, int64_t cols, size_t row_bytes,
    const float* d_x, float* d_out, int batch
) {
    if (!d_weight || !d_x || !d_out || rows <= 0 || cols <= 0 || !supports_ggml_type(ggml_type)) return false;
    constexpr int WARPS_PER_BLOCK = 4;
    const int threads = WARPS_PER_BLOCK * 32;
    const int blocks = static_cast<int>((rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    Sample sample;
    if (batch > 1 && ggml_type == 6 && cols%32 == 0) {
        q5_zero_prompt<<<dim3(blocks,(batch+7)/8),128>>>(
            static_cast<const uint8_t*>(d_weight),rows,cols,row_bytes,d_x,d_out,batch);
    } else if (batch > 1 && (ggml_type == 12 || ggml_type == 13 || ggml_type == 14)) {
        kernel_gemv<WARPS_PER_BLOCK,8><<<dim3(blocks,(batch+7)/8),threads>>>(
            static_cast<const uint8_t*>(d_weight),ggml_type,rows,cols,row_bytes,d_x,d_out,batch);
    } else {
        kernel_gemv<WARPS_PER_BLOCK><<<dim3(blocks,batch),threads>>>(
            static_cast<const uint8_t*>(d_weight),ggml_type,rows,cols,row_bytes,d_x,d_out,batch);
    }
    return cudaGetLastError() == cudaSuccess;
}

__device__ __forceinline__ float dot_row_device(
    const uint8_t* __restrict__ row_ptr, int ggml_type, int64_t cols, const float* __restrict__ x, int lane
) {
    float sum = 0.0f;
    if (ggml_type == 0) {
        const float* w = reinterpret_cast<const float*>(row_ptr);
        for (int64_t i = lane; i < cols; i += 32) sum += w[i] * x[i];
    } else if (ggml_type == 1) {
        const uint16_t* w = reinterpret_cast<const uint16_t*>(row_ptr);
        for (int64_t i = lane; i < cols; i += 32) sum += d_fp16_to_fp32(w[i]) * x[i];
    } else if (ggml_type == 30) {
        const uint16_t* w = reinterpret_cast<const uint16_t*>(row_ptr);
        for (int64_t i = lane; i < cols; i += 32) sum += d_bf16_to_fp32(w[i]) * x[i];
    } else if (ggml_type == 8) {
        const BlockQ8_0* blocks = reinterpret_cast<const BlockQ8_0*>(row_ptr);
        const int64_t nb = cols / 32;
        for (int64_t b = 0; b < nb; ++b) {
            const float d = d_fp16_to_fp32(blocks[b].d);
            sum += d * static_cast<float>(blocks[b].qs[lane]) * x[b * 32 + lane];
        }
    } else if (ggml_type == 2) {
        const BlockQ4_0* blocks = reinterpret_cast<const BlockQ4_0*>(row_ptr);
        const int64_t nb = cols / 32;
        if (lane < 16) {
            for (int64_t b = 0; b < nb; ++b) {
                const float d = d_fp16_to_fp32(blocks[b].d);
                const uint8_t q = blocks[b].qs[lane];
                const int x0 = (q & 0x0F) - 8;
                const int x1 = (q >> 4) - 8;
                sum += d * (static_cast<float>(x0) * x[b * 32 + lane] +
                            static_cast<float>(x1) * x[b * 32 + lane + 16]);
            }
        }
    } else if (ggml_type == 12) {
        const BlockQ4_K* blocks = reinterpret_cast<const BlockQ4_K*>(row_ptr);
        const int64_t nb = cols / 256;
        for (int64_t b = 0; b < nb; ++b) {
            const float d = d_fp16_to_fp32(blocks[b].d);
            const float dmin = d_fp16_to_fp32(blocks[b].dmin);
            const uint8_t* sc_arr = blocks[b].scales;
            const uint8_t* qs = blocks[b].qs;
            const float* xb = x + b * 256;
            for (int k = 0; k < 4; ++k) {
                const int j0 = k * 2, j1 = k * 2 + 1;
                uint8_t sc1, m1, sc2, m2;
                if (j0 < 4) { sc1 = sc_arr[j0] & 63; m1 = sc_arr[j0 + 4] & 63; }
                else { sc1 = (sc_arr[j0 + 4] & 0xF) | ((sc_arr[j0 - 4] >> 6) << 4); m1 = (sc_arr[j0 + 4] >> 4) | ((sc_arr[j0] >> 6) << 4); }
                if (j1 < 4) { sc2 = sc_arr[j1] & 63; m2 = sc_arr[j1 + 4] & 63; }
                else { sc2 = (sc_arr[j1 + 4] & 0xF) | ((sc_arr[j1 - 4] >> 6) << 4); m2 = (sc_arr[j1 + 4] >> 4) | ((sc_arr[j1] >> 6) << 4); }
                const uint8_t qbyte = qs[k * 32 + lane];
                const float w0 = d * sc1 * static_cast<float>(qbyte & 0xF) - dmin * m1;
                const float w1 = d * sc2 * static_cast<float>(qbyte >> 4)  - dmin * m2;
                sum += w0 * xb[k * 64 + lane] + w1 * xb[k * 64 + 32 + lane];
            }
        }
    } else if (ggml_type == 14) {
        const BlockQ6_K* blocks = reinterpret_cast<const BlockQ6_K*>(row_ptr);
        const int64_t nb = cols / 256;
        const int is = lane / 16;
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
                const int8_t q1 = static_cast<int8_t>((qlh[lane +  0] & 0xF) | (((qhh[lane] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = static_cast<int8_t>((qlh[lane + 32] & 0xF) | (((qhh[lane] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = static_cast<int8_t>((qlh[lane +  0] >> 4)  | (((qhh[lane] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = static_cast<int8_t>((qlh[lane + 32] >> 4)  | (((qhh[lane] >> 6) & 3) << 4)) - 32;
                sum += d * (sch[is + 0] * q1 * xh[lane +  0] +
                            sch[is + 2] * q2 * xh[lane + 32] +
                            sch[is + 4] * q3 * xh[lane + 64] +
                            sch[is + 6] * q4 * xh[lane + 96]);
            }
        }
    } else {
        const auto format = bhrama::quant::layout(ggml_type);
        if (!format.width) return 0.0f;
        for (int64_t start = 0; start < cols; start += format.width, row_ptr += format.bytes)
            for (int i = lane; i < format.width; i += 32)
                sum += bhrama::quant::element(ggml_type, row_ptr, i, PackedHalf{}) * x[start + i];
    }
    return sum;
}

__global__ void moe_router_logits_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    int n_embd, int n_expert,
    float* __restrict__ logits
) {
    const int token = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int expert = blockIdx.x * 4 + warp_id;
    if (expert >= n_expert) return;
    const float* xt = x + static_cast<size_t>(token) * n_embd;
    const float* we = w + static_cast<size_t>(expert) * n_embd;
    float sum = 0.0f;
    for (int i = lane; i < n_embd; i += 32) sum += xt[i] * we[i];
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        if (bias) sum += bias[expert];
        logits[static_cast<size_t>(token) * n_expert + expert] = sum;
    }
}

__global__ void moe_router_topk_kernel(
    const float* __restrict__ logits,
    int n_expert,
    int top_k,
    bool norm_topk_prob,
    int32_t* __restrict__ indices_out,
    float* __restrict__ weights_out
) {
    const int token = blockIdx.x;
    if (threadIdx.x != 0) return;
    const float* row = logits + static_cast<size_t>(token) * n_expert;

    float max_val = row[0];
    for (int e = 1; e < n_expert; ++e) {
        if (row[e] > max_val) max_val = row[e];
    }
    float sum_exp = 0.0f;
    for (int e = 0; e < n_expert; ++e) {
        sum_exp += expf(row[e] - max_val);
    }
    const float inv_sum = 1.0f / sum_exp;

    int32_t* out_idx = indices_out + static_cast<size_t>(token) * top_k;
    float* out_w = weights_out + static_cast<size_t>(token) * top_k;
    float selected_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        int best_e = -1;
        float best_s = -1.0f;
        for (int e = 0; e < n_expert; ++e) {
            bool already = false;
            for (int prev = 0; prev < k; ++prev) {
                if (out_idx[prev] == e) { already = true; break; }
            }
            if (already) continue;
            const float s = expf(row[e] - max_val) * inv_sum;
            if (best_e < 0 || s > best_s) {
                best_e = e;
                best_s = s;
            }
        }
        out_idx[k] = best_e;
        out_w[k] = best_s;
        selected_sum += best_s;
    }
    if (norm_topk_prob && selected_sum > 0.0f) {
        const float inv_sel = 1.0f / selected_sum;
        for (int k = 0; k < top_k; ++k) out_w[k] *= inv_sel;
    }
}

template <int WARPS_PER_BLOCK>
__global__ void moe_gate_up_silu_kernel(
    const uint8_t* __restrict__ W_gate, int gate_type, size_t gate_stride,
    const uint8_t* __restrict__ W_up,   int up_type,   size_t up_stride,
    int64_t rows, int64_t cols,
    const float* __restrict__ x_base,
    const int32_t* __restrict__ token_indices,
    float* __restrict__ out
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_id;
    if (row >= rows) return;
    const int active_idx = blockIdx.y;
    const int tok = token_indices ? token_indices[active_idx] : active_idx;
    const float* x = x_base + static_cast<size_t>(tok) * cols;

    const float g = warp_reduce_sum(dot_row_device(W_gate + static_cast<size_t>(row) * gate_stride, gate_type, cols, x, lane));
    const float u = warp_reduce_sum(dot_row_device(W_up   + static_cast<size_t>(row) * up_stride,   up_type,   cols, x, lane));
    if (lane == 0) {
        const float sv = g / (1.0f + expf(-g));
        out[static_cast<size_t>(active_idx) * rows + row] = sv * u;
    }
}

template <int WARPS_PER_BLOCK>
__global__ void moe_down_add_kernel(
    const uint8_t* __restrict__ W_down, int down_type, size_t row_bytes,
    int64_t rows, int64_t cols,
    const float* __restrict__ hb,
    const int32_t* __restrict__ token_indices,
    const float* __restrict__ route_weights,
    const int32_t* __restrict__ weight_indices,
    float fixed_scale,
    float* __restrict__ accum_base
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_id;
    if (row >= rows) return;
    const int active_idx = blockIdx.y;
    const int tok = token_indices ? token_indices[active_idx] : active_idx;
    const float* h = hb + static_cast<size_t>(active_idx) * cols;
    const float d = warp_reduce_sum(dot_row_device(W_down + static_cast<size_t>(row) * row_bytes, down_type, cols, h, lane));
    if (lane == 0) {
        const float scale = route_weights
            ? route_weights[weight_indices ? weight_indices[active_idx] : active_idx]
            : fixed_scale;
        accum_base[static_cast<size_t>(tok) * rows + row] += scale * d;
    }
}

bool moe_route_topk_device(
    const float* d_x, const float* d_router_w, const float* d_router_bias,
    int n_embd, int n_expert, int top_k, bool norm_topk_prob,
    int32_t* d_indices_out, float* d_weights_out,
    int32_t* h_indices_pinned_out, int batch
) {
    if (!d_x || !d_router_w || !d_indices_out || !d_weights_out || n_embd <= 0 || n_expert <= 0 || top_k <= 0 || batch <= 0)
        return false;
    const size_t need = static_cast<size_t>(batch) * static_cast<size_t>(n_expert);
    if (need > g_d_router_logits_cap) {
        if (g_d_router_logits) { cudaFree(g_d_router_logits); g_d_router_logits = nullptr; }
        if (cudaMalloc(&g_d_router_logits, need * sizeof(float)) != cudaSuccess) {
            g_d_router_logits_cap = 0;
            return false;
        }
        g_d_router_logits_cap = need;
    }
    {
        Sample sample;
        moe_router_logits_kernel<<<dim3((n_expert + 3) / 4, batch), 128>>>(
            d_x, d_router_w, d_router_bias, n_embd, n_expert, g_d_router_logits);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    {
        Sample sample;
        moe_router_topk_kernel<<<batch, 1>>>(
            g_d_router_logits, n_expert, top_k, norm_topk_prob, d_indices_out, d_weights_out);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (h_indices_pinned_out) {
        const size_t idx_bytes = static_cast<size_t>(batch) * static_cast<size_t>(top_k) * sizeof(int32_t);
        Sample sample(idx_bytes, false);
        if (cudaMemcpyAsync(h_indices_pinned_out, d_indices_out, idx_bytes, cudaMemcpyDeviceToHost, 0) != cudaSuccess ||
            cudaStreamSynchronize(0) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

bool moe_gate_up_silu_device(
    const void* d_gate, int gate_type,
    const void* d_up, int up_type,
    int64_t rows, int64_t cols, size_t gate_row_bytes, size_t up_row_bytes,
    const float* d_x_base, const int32_t* d_token_indices, int active_count, float* d_out
) {
    if (!d_gate || !d_up || !d_x_base || !d_out || rows <= 0 || cols <= 0 || active_count <= 0) return false;
    if (!supports_ggml_type(gate_type) || !supports_ggml_type(up_type)) return false;
    constexpr int WARPS_PER_BLOCK = 4;
    const int blocks = static_cast<int>((rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    Sample sample;
    moe_gate_up_silu_kernel<WARPS_PER_BLOCK><<<dim3(blocks, active_count), WARPS_PER_BLOCK * 32>>>(
        static_cast<const uint8_t*>(d_gate), gate_type, gate_row_bytes,
        static_cast<const uint8_t*>(d_up),   up_type,   up_row_bytes,
        rows, cols, d_x_base, d_token_indices, d_out);
    return cudaGetLastError() == cudaSuccess;
}

bool moe_down_add_device(
    const void* d_down, int down_type,
    int64_t rows, int64_t cols, size_t row_bytes,
    const float* d_hb, const int32_t* d_token_indices,
    const float* d_route_weights, const int32_t* d_weight_indices,
    int active_count, float* d_accum_base, float fixed_scale
) {
    if (!d_down || !d_hb || !d_accum_base || rows <= 0 || cols <= 0 || active_count <= 0) return false;
    if (!supports_ggml_type(down_type)) return false;
    constexpr int WARPS_PER_BLOCK = 4;
    const int blocks = static_cast<int>((rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    Sample sample;
    moe_down_add_kernel<WARPS_PER_BLOCK><<<dim3(blocks, active_count), WARPS_PER_BLOCK * 32>>>(
        static_cast<const uint8_t*>(d_down), down_type, row_bytes,
        rows, cols, d_hb, d_token_indices, d_route_weights, d_weight_indices, fixed_scale, d_accum_base);
    return cudaGetLastError() == cudaSuccess;
}

bool synchronize() { return cudaDeviceSynchronize() == cudaSuccess; }

} // namespace bhrama_cuda

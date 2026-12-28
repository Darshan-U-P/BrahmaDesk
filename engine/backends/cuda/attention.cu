#include "attention.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cstring>
#include <limits>
#include <vector>

namespace bhrama::cuda_attention {
namespace {

__global__ void attention_scores_kernel(
    const float* query,
    const float* const* blocks,
    float* scores,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int kv_dim,
    int block_tokens,
    int context_len,
    float scale
) {
    const int token = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int query_row = blockIdx.z;
    const int visible = context_len - gridDim.z + query_row + 1;
    if (token >= visible || head >= n_heads) return;
    query += size_t(query_row)*n_heads*head_dim;
    scores += size_t(query_row)*n_heads*context_len;
    const int kv_head = head / (n_heads / n_kv_heads);
    const int local_token = token % block_tokens;
    const float* block = blocks[token / block_tokens];
    const float* kh = block + local_token * kv_dim + kv_head * head_dim;
    const float* qh = query + head * head_dim;

    __shared__ float partial[256];
    float value = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < head_dim; i += static_cast<int>(blockDim.x)) {
        value += qh[i] * kh[i];
    }
    partial[threadIdx.x] = value;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) scores[head * context_len + token] = partial[0] * scale;
}

// One warp per 128-wide key. Match the tree of the 256-thread reference.
__global__ void attention_scores128(const float* query, const float* const* blocks, float* scores,
                                 int heads, int kv_heads, int block_tokens, int length, float scale) {
    const int head=blockIdx.y, row=blockIdx.z, lane=threadIdx.x%32;
    const int t=blockIdx.x*8+threadIdx.x/32;
    if (t>=length-int(gridDim.z)+1+row) return;
    const float* k=blocks[t/block_tokens]+((t%block_tokens)*kv_heads+head/(heads/kv_heads))*128+lane;
    const float* q=query+(row*heads+head)*128+lane;
    const float a=__fmul_rn(q[0],k[0])+__fmul_rn(q[64],k[64]);
    const float b=__fmul_rn(q[32],k[32])+__fmul_rn(q[96],k[96]);
    float v=a+b;
    for(int d=16;d;d/=2) v+=__shfl_down_sync(0xffffffff,v,d);
    if(!lane) scores[(row*heads+head)*length+t]=v*scale;
}

__global__ void attention_values_kernel(
    const float* scores,
    const float* const* blocks,
    float* output,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int kv_dim,
    int block_tokens,
    int context_len
) {
    const int head = static_cast<int>(blockIdx.x);
    if (head >= n_heads) return;
    const int kv_head = head / (n_heads / n_kv_heads);
    const int query_row = blockIdx.y;
    const float* head_scores = scores + (size_t(query_row)*n_heads+head)*context_len;
    output += size_t(query_row)*n_heads*head_dim;
    context_len -= gridDim.y-1-query_row;

    float max_score = -FLT_MAX;
    for (int token = 0; token < context_len; ++token) max_score = fmaxf(max_score, head_scores[token]);
    float denom = 0.0f;
    for (int token = 0; token < context_len; ++token) denom += expf(head_scores[token] - max_score);

    for (int d = static_cast<int>(threadIdx.x); d < head_dim; d += static_cast<int>(blockDim.x)) {
        float sum = 0.0f;
        for (int token = 0; token < context_len; ++token) {
            const float weight = expf(head_scores[token] - max_score) / denom;
            const int local_token = token % block_tokens;
            const float* block = blocks[token / block_tokens];
            const size_t v_base = static_cast<size_t>(block_tokens) * static_cast<size_t>(kv_dim);
            const size_t v_offset = v_base + static_cast<size_t>(local_token) * kv_dim + kv_head * head_dim + d;
            sum += weight * block[v_offset];
        }
        output[head * head_dim + d] = sum;
    }
}

// Exact short-context variant. Share exponentials across the 128 value
// channels while retaining token order for both floating-point sums.
template<bool Measure=false>
__global__ void shared_values128(const float* scores, const float* const* blocks,
                                float* output, int heads, int kv_heads, int block_tokens, int length,
                                float* phase_cycles) {
    const auto begin = Measure ? clock64() : 0;
    const int head = blockIdx.x, row = blockIdx.y, d = threadIdx.x;
    const int visible = length - int(gridDim.y) + 1 + row;
    const float* logits = scores + (row*heads+head)*length;
    extern __shared__ float probabilities[];
    __shared__ float scratch[128];
    float local = -FLT_MAX;
    for (int t = d; t < visible; t += 128) local = fmaxf(local, logits[t]);
    scratch[d] = local;
    __syncthreads();
    for (int n = 64; n; n >>= 1) {
        if (d < n) scratch[d] = fmaxf(scratch[d], scratch[d+n]);
        __syncthreads();
    }
    for (int t = d; t < visible; t += 128)
        probabilities[t] = expf(logits[t] - scratch[0]);
    __syncthreads();
    if (!d) {
        float sum = 0.f;
        for (int t = 0; t < visible; ++t) sum += probabilities[t];
        scratch[0] = sum;
    }
    __syncthreads();
    for (int t = d; t < visible; t += 128) probabilities[t] /= scratch[0];
    __syncthreads();
    const auto normalized = Measure ? clock64() : 0;
    const int group = head/(heads/kv_heads);
    float value = 0.f;
    for (int base = 0; base < visible; base += block_tokens) {
        auto v = blocks[base/block_tokens] + (size_t(block_tokens)*kv_heads+group)*128+d;
        const int count = min(block_tokens, visible-base);
        for (int k = 0; k < count; ++k) value += probabilities[base+k] * v[k*kv_heads*128];
    }
    output[(row*heads+head)*128+d] = value;
    if (Measure && !d) {
        const auto end = clock64();
        phase_cycles[2*head] = float(normalized-begin);
        phase_cycles[2*head+1] = float(end-normalized);
    }
}

// Summarize just the final prompt row, without copying its complete score matrix.
__global__ void block_peaks(const float* scores,float* out,int length,int width,int heads) {
    const int start=blockIdx.x*width, valid=min(width,length-start);
    float peak=-FLT_MAX;
    for(int j=threadIdx.x;j<valid*heads;j+=32) {
        float v=scores[(j/valid)*length+start+j%valid];
        peak=fmaxf(peak,v);
        if (!isfinite(v)) peak=CUDART_INF_F;
    }
    for(int d=16;d;d/=2) peak=fmaxf(peak,__shfl_down_sync(0xffffffff,peak,d));
    if (!threadIdx.x) out[blockIdx.x]=peak;
}

} // namespace

struct CUDAAttentionEngine::Impl {
    static constexpr int max_query_batch = 8;
    int n_heads = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    int max_context = 0;
    int block_tokens = 0;
    int max_blocks = 0;
    size_t device_bytes = 0;
    bool initialized = false;
    size_t score_capacity = 0;

    float* h_query = nullptr;
    const float** h_blocks = nullptr;
    float* h_output = nullptr;
    float* d_query = nullptr;
    const float** d_blocks = nullptr;
    float* d_scores = nullptr;
    float* d_output = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t write_start = nullptr, write_end = nullptr;
    cudaEvent_t h2d_start = nullptr, h2d_end = nullptr;
    cudaEvent_t kernel_start = nullptr, kernel_end = nullptr;
    cudaEvent_t d2h_start = nullptr, d2h_end = nullptr;
};

CUDAAttentionEngine::CUDAAttentionEngine() : impl_(std::make_unique<Impl>()) {}
CUDAAttentionEngine::~CUDAAttentionEngine() { shutdown(); }

bool CUDAAttentionEngine::initialize(int n_heads, int n_kv_heads, int head_dim, int max_context, int block_tokens) {
    shutdown();
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || max_context <= 0 || block_tokens <= 0 ||
        n_heads % n_kv_heads != 0) return false;
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0 || cudaSetDevice(0) != cudaSuccess) return false;

    auto& p = *impl_;
    p.n_heads = n_heads;
    p.n_kv_heads = n_kv_heads;
    p.head_dim = head_dim;
    p.max_context = max_context;
    p.block_tokens = block_tokens;
    p.max_blocks = (max_context + block_tokens - 1) / block_tokens;
    const size_t q_count = static_cast<size_t>(n_heads) * head_dim;
    const size_t score_count = q_count / static_cast<size_t>(head_dim) * max_context;
    const size_t ptr_bytes = static_cast<size_t>(p.max_blocks) * sizeof(float*);

    const size_t query_capacity = q_count * Impl::max_query_batch;
    if (cudaHostAlloc(&p.h_query, query_capacity * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&p.h_blocks, ptr_bytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&p.h_output, query_capacity * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&p.d_query, query_capacity * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&p.d_blocks, ptr_bytes) != cudaSuccess ||
        cudaMalloc(&p.d_scores, score_count * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&p.d_output, query_capacity * sizeof(float)) != cudaSuccess ||
        cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreate(&p.write_start)!=cudaSuccess || cudaEventCreate(&p.write_end)!=cudaSuccess ||
        cudaEventCreate(&p.h2d_start) != cudaSuccess || cudaEventCreate(&p.h2d_end) != cudaSuccess ||
        cudaEventCreate(&p.kernel_start) != cudaSuccess || cudaEventCreate(&p.kernel_end) != cudaSuccess ||
        cudaEventCreate(&p.d2h_start) != cudaSuccess || cudaEventCreate(&p.d2h_end) != cudaSuccess) {
        shutdown();
        cudaGetLastError(); // Do not propagate a handled allocation failure to the next GEMV.
        return false;
    }
    p.device_bytes = (query_capacity * 2 + static_cast<size_t>(p.max_blocks) * sizeof(float*) / sizeof(float) +
                      score_count) * sizeof(float);
    p.score_capacity = score_count;
    p.initialized = true;
    return true;
}

bool CUDAAttentionEngine::run(
    const float* query_host,
    const float* const* kv_block_device_ptrs,
    size_t num_blocks,
    int context_len,
    float* output_host,
    AttentionTiming* timing, const float* key, const float* value, int batch, float* peaks, void* const* ready_events, size_t event_count,
    bool shared_softmax
) {
    auto& p = *impl_;
    if (!p.initialized || !query_host || !kv_block_device_ptrs || !output_host || context_len <= 0 ||
        context_len > p.max_context) return false;
    const size_t needed_blocks = static_cast<size_t>((context_len + p.block_tokens - 1) / p.block_tokens);
    if (num_blocks != needed_blocks || num_blocks > static_cast<size_t>(p.max_blocks)) return false;
    for (size_t i = 0; i < num_blocks; ++i) if (!kv_block_device_ptrs[i]) return false;

    for(size_t i=0;i<event_count;++i)
        if(!ready_events || !ready_events[i] ||
           cudaStreamWaitEvent(p.stream,static_cast<cudaEvent_t>(ready_events[i]),0)!=cudaSuccess)return false;
    const size_t q_count = static_cast<size_t>(p.n_heads) * p.head_dim;
    if(peaks && (!key || num_blocks>q_count)) return false;
    const size_t ptr_bytes = num_blocks * sizeof(float*);
    const bool direct = key != nullptr;
    // Only host queries use the fixed-size pinned query and output buffers.
    // Direct prefill owns its activations and uses the bounded score allocation below.
    if (direct != (value != nullptr) || batch<1 || batch>context_len ||
        (!direct && batch>Impl::max_query_batch)) return false;
    const size_t scores = size_t(batch)*p.n_heads*context_len;
    if (scores > p.score_capacity) {
        if (scores > (64ull<<20)/sizeof(float)) return false;
        const size_t target = std::min<size_t>(size_t(batch)*p.max_context*p.n_heads,(64ull<<20)/sizeof(float));
        float* larger = nullptr;
        if (cudaMalloc(&larger,target*sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cudaFree(p.d_scores);
        p.d_scores = larger;
        p.device_bytes += (target-p.score_capacity)*sizeof(float);
        p.score_capacity = target;
    }
    const int kv_dim = p.n_kv_heads * p.head_dim;
    if (direct) {
        // The activation producer uses the default stream. The completion event below
        // protects both persistent slots and the pinned block table until return.
        if (cudaEventRecord(p.kernel_start, nullptr) != cudaSuccess ||
            cudaStreamWaitEvent(p.stream,p.kernel_start,0) != cudaSuccess) return false;
        if (timing && cudaEventRecord(p.write_start,p.stream)!=cudaSuccess) return false;
        for (int row=0; row<batch;) {
            const int pos = context_len-batch+row;
            const int offset = pos%p.block_tokens;
            const int count = std::min(batch-row,p.block_tokens-offset);
            float* dst = const_cast<float*>(kv_block_device_ptrs[pos/p.block_tokens])+size_t(offset)*kv_dim;
            const size_t bytes = size_t(count)*kv_dim*sizeof(float);
            if (cudaMemcpyAsync(dst,key+size_t(row)*kv_dim,bytes,cudaMemcpyDeviceToDevice,p.stream)!=cudaSuccess ||
                cudaMemcpyAsync(dst+size_t(p.block_tokens)*kv_dim,value+size_t(row)*kv_dim,bytes,
                                cudaMemcpyDeviceToDevice,p.stream)!=cudaSuccess) {
                cudaStreamSynchronize(p.stream);
                return false;
            }
            row += count;
        }
        if (timing && cudaEventRecord(p.write_end,p.stream)!=cudaSuccess) {
            cudaStreamSynchronize(p.stream);
            return false;
        }
    } else std::memcpy(p.h_query, query_host, q_count * size_t(batch) * sizeof(float));
    std::memcpy(p.h_blocks, kv_block_device_ptrs, ptr_bytes);
    if (cudaEventRecord(p.h2d_start, p.stream) != cudaSuccess ||
        (!direct && cudaMemcpyAsync(p.d_query, p.h_query, q_count * size_t(batch) * sizeof(float), cudaMemcpyHostToDevice, p.stream) != cudaSuccess) ||
        cudaMemcpyAsync(p.d_blocks, p.h_blocks, ptr_bytes, cudaMemcpyHostToDevice, p.stream) != cudaSuccess ||
        cudaEventRecord(p.h2d_end, p.stream) != cudaSuccess ||
        cudaEventRecord(p.kernel_start, p.stream) != cudaSuccess) {
        cudaStreamSynchronize(p.stream);
        return false;
    }

    constexpr int threads = 256;
    // Keep one CTA per key for short single-query contexts.
    using Clock = std::chrono::steady_clock;
    const bool detail = timing && timing->detail && !direct && batch==1;
    const bool measure_values = detail && shared_softmax && p.head_dim==128 && context_len<=2080;
    auto stamp = detail ? Clock::now() : Clock::time_point{};
    if (p.head_dim==128 && (batch>1 || context_len>=2048))
        attention_scores128<<<dim3((context_len+7)/8,p.n_heads,batch),threads,0,p.stream>>>(
            direct ? query_host : p.d_query,p.d_blocks,p.d_scores,p.n_heads,p.n_kv_heads,p.block_tokens,context_len,rsqrtf(128.f));
    else attention_scores_kernel<<<dim3(context_len, p.n_heads,batch), threads, 0, p.stream>>>(
        direct ? query_host : p.d_query, p.d_blocks, p.d_scores, p.n_heads, p.n_kv_heads, p.head_dim, kv_dim,
        p.block_tokens, context_len, rsqrtf(static_cast<float>(p.head_dim)));
    if (detail) {
        timing->launch_ms = std::chrono::duration<double,std::milli>(Clock::now()-stamp).count();
        // The write event is unused for host queries. No additional synchronization.
        if (cudaEventRecord(p.write_end,p.stream)!=cudaSuccess) {
            cudaStreamSynchronize(p.stream);
            return false;
        }
        stamp=Clock::now();
    }
    // Scores have consumed the query, so its staging space can now hold two
    // cycle samples per head without allocating another device buffer.
    if (measure_values)
        shared_values128<true><<<p.n_heads,128,context_len*sizeof(float),p.stream>>>(
            p.d_scores,p.d_blocks,p.d_output,p.n_heads,p.n_kv_heads,p.block_tokens,context_len,p.d_query);
    else if (shared_softmax && p.head_dim == 128 && context_len <= 2080)
        shared_values128<false><<<dim3(p.n_heads,batch),128,context_len*sizeof(float),p.stream>>>(
            p.d_scores,p.d_blocks,direct ? output_host : p.d_output,p.n_heads,p.n_kv_heads,p.block_tokens,context_len,nullptr);
    else attention_values_kernel<<<dim3(p.n_heads,batch), threads, 0, p.stream>>>(
        p.d_scores, p.d_blocks, direct ? output_host : p.d_output, p.n_heads, p.n_kv_heads, p.head_dim, kv_dim,
        p.block_tokens, context_len);
    // Direct mode leaves the host fallback output buffers available for metadata.
    if (detail) timing->launch_ms += std::chrono::duration<double,std::milli>(Clock::now()-stamp).count();
    if(peaks) block_peaks<<<unsigned(num_blocks),32,0,p.stream>>>(
        p.d_scores+size_t(batch-1)*p.n_heads*context_len,p.d_output,context_len,p.block_tokens,p.n_heads);
    if (cudaGetLastError() != cudaSuccess || cudaEventRecord(p.kernel_end, p.stream) != cudaSuccess ||
        cudaEventRecord(p.d2h_start, p.stream) != cudaSuccess ||
        (measure_values && cudaMemcpyAsync(p.h_query,p.d_query,2*p.n_heads*sizeof(float),cudaMemcpyDeviceToHost,p.stream)!=cudaSuccess) ||
        (peaks && cudaMemcpyAsync(p.h_output,p.d_output,num_blocks*sizeof(float),cudaMemcpyDeviceToHost,p.stream)!=cudaSuccess) ||
        (!direct && cudaMemcpyAsync(p.h_output, p.d_output, q_count * size_t(batch) * sizeof(float), cudaMemcpyDeviceToHost, p.stream) != cudaSuccess) ||
        cudaEventRecord(p.d2h_end, p.stream) != cudaSuccess) {
        cudaStreamSynchronize(p.stream);
        return false;
    }
    if (detail) stamp=Clock::now();
    if (cudaEventSynchronize(p.d2h_end) != cudaSuccess) {
        cudaStreamSynchronize(p.stream);
        return false;
    }
    if (detail) {
        timing->wait_ms=std::chrono::duration<double,std::milli>(Clock::now()-stamp).count();
        float score=0;
        if (cudaEventElapsedTime(&score,p.kernel_start,p.write_end)!=cudaSuccess) return false;
        timing->score_ms=score;
        timing->softmax_cycles=timing->aggregation_cycles=0;
        if (measure_values) for (int h=0; h<p.n_heads; ++h) {
            timing->softmax_cycles+=p.h_query[2*h]/p.n_heads;
            timing->aggregation_cycles+=p.h_query[2*h+1]/p.n_heads;
        }
    }
    if(peaks) std::memcpy(peaks,p.h_output,num_blocks*sizeof(float));
    if (!direct) std::memcpy(output_host, p.h_output, q_count * size_t(batch) * sizeof(float));
    if (timing) {
        float h2d = 0.0f, kernel = 0.0f, d2h = 0.0f;
        if (cudaEventElapsedTime(&h2d, p.h2d_start, p.h2d_end) != cudaSuccess ||
            cudaEventElapsedTime(&kernel, p.kernel_start, p.kernel_end) != cudaSuccess ||
            cudaEventElapsedTime(&d2h, p.d2h_start, p.d2h_end) != cudaSuccess) return false;
        float write = 0;
        if (direct && cudaEventElapsedTime(&write,p.write_start,p.write_end)!=cudaSuccess) return false;
        timing->write_ms = write;
        timing->h2d_ms = h2d;
        timing->kernel_ms = kernel;
        timing->d2h_ms = direct ? 0 : d2h;
    }
    return true;
}

void CUDAAttentionEngine::shutdown() {
    if (!impl_) return;
    auto& p = *impl_;
    if (p.stream) cudaStreamSynchronize(p.stream);
    if (p.write_start) cudaEventDestroy(p.write_start);
    if (p.write_end) cudaEventDestroy(p.write_end);
    if (p.h2d_start) cudaEventDestroy(p.h2d_start);
    if (p.h2d_end) cudaEventDestroy(p.h2d_end);
    if (p.kernel_start) cudaEventDestroy(p.kernel_start);
    if (p.kernel_end) cudaEventDestroy(p.kernel_end);
    if (p.d2h_start) cudaEventDestroy(p.d2h_start);
    if (p.d2h_end) cudaEventDestroy(p.d2h_end);
    if (p.stream) cudaStreamDestroy(p.stream);
    if (p.d_query) cudaFree(p.d_query);
    if (p.d_blocks) cudaFree(p.d_blocks);
    if (p.d_scores) cudaFree(p.d_scores);
    if (p.d_output) cudaFree(p.d_output);
    if (p.h_query) cudaFreeHost(p.h_query);
    if (p.h_blocks) cudaFreeHost(p.h_blocks);
    if (p.h_output) cudaFreeHost(p.h_output);
    p = Impl{};
}

bool CUDAAttentionEngine::is_initialized() const noexcept { return impl_ && impl_->initialized; }
uint64_t CUDAAttentionEngine::allocated_device_bytes() const noexcept { return impl_ ? impl_->device_bytes : 0; }

} // namespace bhrama::cuda_attention

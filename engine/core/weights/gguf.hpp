#pragma once
#include "../architecture/architecture_types.hpp"
#include "../extra_quant.hpp"
#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <chrono>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#if defined(__AVX2__) || defined(_MSC_VER)
#include <immintrin.h>
#endif
#ifdef _MSC_VER
#include <intrin.h>
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace bhrama {
// ---------------------------------------------------------------------------
// GGML Types & Block Formats
// ---------------------------------------------------------------------------
enum class GGMLType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    BF16    = 30,
    MXFP4   = 39,
};

static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp  = (h & 0x7C00u) >> 10;
    uint32_t mant = (h & 0x03FFu);
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline float bf16_to_fp32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

#pragma pack(push, 1)
struct BlockQ4_0 {
    uint16_t d;
    uint8_t qs[16];
};
struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
struct BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct BlockQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
#pragma pack(pop)

static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 size");
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 size");
static_assert(sizeof(BlockQ4_K) == 144, "BlockQ4_K size");
static_assert(sizeof(BlockQ6_K) == 210, "BlockQ6_K size");

static size_t ggml_block_size(GGMLType t) {
    switch (t) {
        case GGMLType::F32:  return 1;
        case GGMLType::F16:  return 1;
        case GGMLType::BF16: return 1;
        case GGMLType::Q4_0: return 32;
        case GGMLType::Q8_0: return 32;
        case GGMLType::Q4_K: return 256;
        case GGMLType::Q6_K: return 256;
        default: return quant::layout(int(t)).width;
    }
}

static size_t ggml_type_bytes(GGMLType t) {
    switch (t) {
        case GGMLType::F32:  return 4;
        case GGMLType::F16:  return 2;
        case GGMLType::BF16: return 2;
        case GGMLType::Q4_0: return sizeof(BlockQ4_0);
        case GGMLType::Q8_0: return sizeof(BlockQ8_0);
        case GGMLType::Q4_K: return sizeof(BlockQ4_K);
        case GGMLType::Q6_K: return sizeof(BlockQ6_K);
        default: return quant::layout(int(t)).bytes;
    }
}

static bool use_avx2_for_current_row();
#if defined(__AVX2__) || defined(_MSC_VER)
// Q5_0 has 16 packed low-nibble pairs and four bytes of sign bits.
// Keep the original accumulation order after parallel unpacking.
static inline void unpack_q5_zero(const uint8_t* b, float* dst) {
    const auto scale = _mm256_set1_ps(fp16_to_fp32(b[0] | (b[1] << 8)));
    const auto bits = _mm256_setr_epi32(1,2,4,8,16,32,64,128);
    for (int g = 0; g < 4; ++g) {
        auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b + 6 + 8*(g & 1)));
        auto low = _mm256_cvtepu8_epi32(bytes);
        if (g >= 2) low = _mm256_srli_epi32(low,4);
        auto sign = _mm256_cmpeq_epi32(_mm256_and_si256(bits,_mm256_set1_epi32(b[2+g])),
                                        _mm256_setzero_si256());
        auto q = _mm256_sub_epi32(_mm256_and_si256(low,_mm256_set1_epi32(15)),
                                  _mm256_and_si256(sign,_mm256_set1_epi32(16)));
        _mm256_storeu_ps(dst + 8*g, _mm256_mul_ps(scale,_mm256_cvtepi32_ps(q)));
    }
}
static inline void unpack_q5_group(const uint8_t *low,const uint8_t *high,int group,float scale,float bias,float *dst) {
    auto lo=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(low));
    auto hi=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(high));
    if(group&1)lo=_mm256_srli_epi16(lo,4);
    hi=_mm256_srl_epi16(hi,_mm_cvtsi32_si128(group));
    auto codes=_mm256_or_si256(_mm256_and_si256(lo,_mm256_set1_epi8(15)),
        _mm256_slli_epi16(_mm256_and_si256(hi,_mm256_set1_epi8(1)),4));
    auto store=[&](int i,__m128i q) {
        auto w=_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q));
        _mm256_storeu_ps(dst+i,_mm256_sub_ps(_mm256_mul_ps(w,_mm256_set1_ps(scale)),_mm256_set1_ps(bias)));
    };
    auto a=_mm256_castsi256_si128(codes),b=_mm256_extracti128_si256(codes,1);
    store(0,a);store(8,_mm_srli_si128(a,8));store(16,b);store(24,_mm_srli_si128(b,8));
}
#endif
// Dequantize one row of `n` elements into `dst`
static void dequantize_row(const void* src, GGMLType type, float* dst, int64_t n) {
    const auto packed=quant::layout(int(type));
#if defined(__AVX2__) || defined(_MSC_VER)
    if (type == GGMLType::Q5_0 && n % 32 == 0 && use_avx2_for_current_row()) {
        auto b = static_cast<const uint8_t*>(src);
        for (int64_t i=0; i<n; i+=32, b+=22) unpack_q5_zero(b,dst+i);
        return;
    }
#endif
    if(type==GGMLType::Q5_K) {
        // Each 32-code group shares the same affine transform.
        auto b=static_cast<const uint8_t*>(src);
        for(int64_t base=0;base<n;base+=256,b+=176) {
            float d=fp16_to_fp32(b[0]|(b[1]<<8)), m=fp16_to_fp32(b[2]|(b[3]<<8));
            auto s=b+4;
            for(int g=0;g<8;++g) {
                float scale=d*(g<4 ? s[g]&63 : (s[g+4]&15)|((s[g-4]>>6)<<4));
                float bias=m*(g<4 ? s[g+4]&63 : (s[g+4]>>4)|((s[g]>>6)<<4));
                auto low=b+48+32*(g/2);
#if defined(__AVX2__) || defined(_MSC_VER)
                if(use_avx2_for_current_row()) {
                    unpack_q5_group(low,b+16,g,scale,bias,dst+base+32*g);
                    continue;
                }
#endif
                for(int i=0;i<32;++i) {
                    int q=((low[i]>>(4*(g&1)))&15) | (((b[16+i]>>g)&1)<<4);
                    dst[base+32*g+i]=scale*q-bias;
                }
            }
        }
        return;
    }
    if(packed.width) {
        auto half=[](const uint8_t* b) {return fp16_to_fp32(uint16_t(b[0]) | uint16_t(b[1]<<8));};
        auto data=static_cast<const uint8_t*>(src);
        for(int64_t start=0;start<n;start+=packed.width,data+=packed.bytes)
            for(int i=0;i<packed.width;++i)
                dst[start+i]=quant::element(int(type),data,i,half);
        return;
    }
    switch (type) {
        case GGMLType::F32: {
            std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
            break;
        }
        case GGMLType::F16: {
            const auto* p = static_cast<const uint16_t*>(src);
            for (int64_t i = 0; i < n; ++i) dst[i] = fp16_to_fp32(p[i]);
            break;
        }
        case GGMLType::BF16: {
            const auto* p = static_cast<const uint16_t*>(src);
            for (int64_t i = 0; i < n; ++i) dst[i] = bf16_to_fp32(p[i]);
            break;
        }
        case GGMLType::Q8_0: {
            const auto* blocks = static_cast<const BlockQ8_0*>(src);
            int64_t nb = n / 32;
            for (int64_t b = 0; b < nb; ++b) {
                float d = fp16_to_fp32(blocks[b].d);
                for (int j = 0; j < 32; ++j) {
                    dst[b * 32 + j] = d * static_cast<float>(blocks[b].qs[j]);
                }
            }
            break;
        }
        case GGMLType::Q4_0: {
            const auto* blocks = static_cast<const BlockQ4_0*>(src);
            int64_t nb = n / 32;
            for (int64_t b = 0; b < nb; ++b) {
                float d = fp16_to_fp32(blocks[b].d);
                for (int j = 0; j < 16; ++j) {
                    int x0 = (blocks[b].qs[j] & 0x0F) - 8;
                    int x1 = (blocks[b].qs[j] >> 4) - 8;
                    dst[b * 32 + j]      = static_cast<float>(x0) * d;
                    dst[b * 32 + j + 16] = static_cast<float>(x1) * d;
                }
            }
            break;
        }
        case GGMLType::Q4_K: {
            const auto* blocks = static_cast<const BlockQ4_K*>(src);
            int64_t nb = n / 256;
            for (int64_t b = 0; b < nb; ++b) {
                const float d = fp16_to_fp32(blocks[b].d);
                const float min_val = fp16_to_fp32(blocks[b].dmin);
                const uint8_t* q = blocks[b].qs;
                int is = 0;
                auto get_scale_min = [&](int j, uint8_t& sc, uint8_t& m) {
                    if (j < 4) {
                        sc = blocks[b].scales[j] & 63;
                        m  = blocks[b].scales[j + 4] & 63;
                    } else {
                        sc = (blocks[b].scales[j + 4] & 0xF) | ((blocks[b].scales[j - 4] >> 6) << 4);
                        m  = (blocks[b].scales[j + 4] >> 4)  | ((blocks[b].scales[j] >> 6) << 4);
                    }
                };
                float* y = dst + b * 256;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min(is + 0, sc1, m1);
                    get_scale_min(is + 1, sc2, m2);
                    const float d1 = d * sc1, dm1 = min_val * m1;
                    const float d2 = d * sc2, dm2 = min_val * m2;
                    for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - dm1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4)  - dm2;
                    q += 32;
                    is += 2;
                }
            }
            break;
        }
        case GGMLType::Q6_K: {
            const auto* blocks = static_cast<const BlockQ6_K*>(src);
            int64_t nb = n / 256;
            for (int64_t b = 0; b < nb; ++b) {
                const float d = fp16_to_fp32(blocks[b].d);
                const uint8_t* ql = blocks[b].ql;
                const uint8_t* qh = blocks[b].qh;
                const int8_t* sc = blocks[b].scales;
                float* y = dst + b * 256;
                for (int n_blk = 0; n_blk < 256; n_blk += 128) {
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        const int8_t q1 = static_cast<int8_t>((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int8_t q3 = static_cast<int8_t>((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l +  0] = d * sc[is + 0] * q1;
                        y[l + 32] = d * sc[is + 2] * q2;
                        y[l + 64] = d * sc[is + 4] * q3;
                        y[l + 96] = d * sc[is + 6] * q4;
                    }
                    y  += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            break;
        }
        default:
            std::fill_n(dst, n, 0.0f);
            break;
    }
}

// Dot product between a quantized row `src` of type `type` and fp32 vector `x` of length `n`
// AVX-512 feature bits are useful only with complete OS register state.
static unsigned avx512_features() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int regs[4]={};
    __cpuid(regs,0);
    if(regs[0]<7)return 0;
    __cpuid(regs,1);
    if(!(regs[2]&(1<<27)) || (_xgetbv(0)&0xe6)!=0xe6)return 0;
    __cpuidex(regs,7,0);
    // Foundation, DQ, BW, VL
    return unsigned(regs[1]) & ((1u<<16)|(1u<<17)|(1u<<30)|(1u<<31));
#else
    return 0;
#endif
}
static bool supports_avx2_fma() {
    static const bool supported = []() -> bool {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
        int cpuInfo[4] = {0};
        __cpuid(cpuInfo, 0);
        if(cpuInfo[0]<7)return false;
        __cpuid(cpuInfo, 1);
        bool osxsave = (cpuInfo[2] & (1 << 27)) != 0;
        bool avx     = (cpuInfo[2] & (1 << 28)) != 0;
        bool fma     = (cpuInfo[2] & (1 << 12)) != 0;
        if (!osxsave || !avx || !fma) return false;
        unsigned long long xcr0 = _xgetbv(0);
        if ((xcr0 & 0x6) != 0x6) return false;
        __cpuidex(cpuInfo, 7, 0);
        return (cpuInfo[1] & (1 << 5)) != 0; // AVX2
#elif defined(__AVX2__) && defined(__FMA__)
        return true;
#else
        return false;
#endif
    }();
    return supported;
}

#ifdef BHRAMA_CPU_DIAGNOSTICS
static std::atomic<bool> g_cpu_diag_force_scalar{false};
static bool use_avx2_for_current_row() {
    return !g_cpu_diag_force_scalar.load(std::memory_order_relaxed) && supports_avx2_fma();
}
#if defined(_MSC_VER)
#define BHRAMA_DIAG_NO_VECTOR __pragma(loop(no_vector))
#else
#define BHRAMA_DIAG_NO_VECTOR
#endif
static uint64_t cpu_diag_process_time_100ns() {
#ifdef _WIN32
    FILETIME creation{}, exit{}, kernel{}, user{};
    if (!GetProcessTimes(GetCurrentProcess(), &creation, &exit, &kernel, &user)) return 0;
    ULARGE_INTEGER k{}, u{};
    k.LowPart = kernel.dwLowDateTime; k.HighPart = kernel.dwHighDateTime;
    u.LowPart = user.dwLowDateTime; u.HighPart = user.dwHighDateTime;
    return k.QuadPart + u.QuadPart;
#else
    return 0;
#endif
}
#else
static bool use_avx2_for_current_row() { return supports_avx2_fma(); }
#define BHRAMA_DIAG_NO_VECTOR
#endif

#if defined(__AVX2__) || defined(_MSC_VER)
static inline float hsum_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}
#endif

// Q4_K minimum corrections use the same eight lane sums for every row.
// Keep the original pairwise add tree, including its initial zero.
inline const float* prepare_q4_sums(std::vector<float>& scratch, const float* x, int64_t n) {
#if defined(__AVX2__) || defined(_MSC_VER)
    if (n > 0 && n % 256 == 0 && use_avx2_for_current_row()) {
        scratch.resize(n/4);
        for (int64_t i=0; i<n; i+=32) {
            const auto a = _mm256_add_ps(_mm256_loadu_ps(x+i), _mm256_loadu_ps(x+i+8));
            const auto b = _mm256_add_ps(_mm256_loadu_ps(x+i+16), _mm256_loadu_ps(x+i+24));
            _mm256_storeu_ps(scratch.data()+i/4, _mm256_add_ps(_mm256_add_ps(_mm256_setzero_ps(),a),b));
        }
        return scratch.data();
    }
#endif
    return nullptr;
}

template<bool Prepared=false>
static float vec_dot_row(const void* src, GGMLType type, const float* x, int64_t n, const float* sums=nullptr) {
    switch (type) {
        case GGMLType::F32: {
            const float* w = static_cast<const float*>(src);
#if defined(__AVX2__) || defined(_MSC_VER)
            if (use_avx2_for_current_row()) {
            __m256 acc = _mm256_setzero_ps();
            int64_t i = 0;
            for (; i + 8 <= n; i += 8) {
                __m256 vw = _mm256_loadu_ps(w + i);
                __m256 vx = _mm256_loadu_ps(x + i);
                acc = _mm256_fmadd_ps(vw, vx, acc);
            }
            alignas(32) float tmp8[8];
            _mm256_store_ps(tmp8, acc);
            float sum = tmp8[0] + tmp8[1] + tmp8[2] + tmp8[3] + tmp8[4] + tmp8[5] + tmp8[6] + tmp8[7];
            for (; i < n; ++i) sum += w[i] * x[i];
            return sum;
            }
            float scalar_sum = 0.0f;
            BHRAMA_DIAG_NO_VECTOR
            for (int64_t i = 0; i < n; ++i) scalar_sum += w[i] * x[i];
            return scalar_sum;
#else
            float sum = 0.0f;
            for (int64_t i = 0; i < n; ++i) sum += w[i] * x[i];
            return sum;
#endif
        }
        case GGMLType::F16: {
            const uint16_t* w = static_cast<const uint16_t*>(src);
            float sum = 0.0f;
            for (int64_t i = 0; i < n; ++i) sum += fp16_to_fp32(w[i]) * x[i];
            return sum;
        }
        case GGMLType::BF16: {
            const uint16_t* w = static_cast<const uint16_t*>(src);
            float sum = 0.0f;
            for (int64_t i = 0; i < n; ++i) sum += bf16_to_fp32(w[i]) * x[i];
            return sum;
        }
        case GGMLType::Q8_0: {
            const auto* blocks = static_cast<const BlockQ8_0*>(src);
            int64_t nb = n / 32;
            float sum = 0.0f;
#if defined(__AVX2__) || defined(_MSC_VER)
            if (use_avx2_for_current_row()) {
                __m256 acc = _mm256_setzero_ps();
                for (int64_t b = 0; b < nb; ++b) {
                    const float d = fp16_to_fp32(blocks[b].d);
                    const float* xb = x + b * 32;
                    const int8_t* qs = blocks[b].qs;
                    __m256 bacc = _mm256_setzero_ps();
                    for (int k = 0; k < 32; k += 8) {
                        __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + k));
                        __m256 w = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
                        __m256 vx = _mm256_loadu_ps(xb + k);
                        bacc = _mm256_fmadd_ps(w, vx, bacc);
                    }
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(d), bacc, acc);
                }
                return hsum_avx2(acc);
            }
#endif
            for (int64_t b = 0; b < nb; ++b) {
                float d = fp16_to_fp32(blocks[b].d);
                float bsum = 0.0f;
                const float* xb = x + b * 32;
                BHRAMA_DIAG_NO_VECTOR
                for (int j = 0; j < 32; ++j) bsum += static_cast<float>(blocks[b].qs[j]) * xb[j];
                sum += d * bsum;
            }
            return sum;
        }
        case GGMLType::Q4_0: {
            const auto* blocks = static_cast<const BlockQ4_0*>(src);
            int64_t nb = n / 32;
            float sum = 0.0f;
#if defined(__AVX2__) || defined(_MSC_VER)
            if (use_avx2_for_current_row()) {
                __m256 acc = _mm256_setzero_ps();
                const __m128i mask_lo = _mm_set1_epi8(0x0F);
                const __m128i off8 = _mm_set1_epi8(8);
                for (int64_t b = 0; b < nb; ++b) {
                    const float d = fp16_to_fp32(blocks[b].d);
                    const float* xb = x + b * 32;
                    __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blocks[b].qs));
                    __m128i lo = _mm_sub_epi8(_mm_and_si128(q16, mask_lo), off8);
                    __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q16, 4), mask_lo), off8);
                    __m256 bacc = _mm256_setzero_ps();
                    bacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), _mm256_loadu_ps(xb), bacc);
                    bacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), _mm256_loadu_ps(xb + 8), bacc);
                    bacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), _mm256_loadu_ps(xb + 16), bacc);
                    bacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), _mm256_loadu_ps(xb + 24), bacc);
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(d), bacc, acc);
                }
                return hsum_avx2(acc);
            }
#endif
            for (int64_t b = 0; b < nb; ++b) {
                float d = fp16_to_fp32(blocks[b].d);
                float bsum = 0.0f;
                const float* xb = x + b * 32;
                BHRAMA_DIAG_NO_VECTOR
                for (int j = 0; j < 16; ++j) {
                    int x0 = (blocks[b].qs[j] & 0x0F) - 8;
                    int x1 = (blocks[b].qs[j] >> 4) - 8;
                    bsum += static_cast<float>(x0) * xb[j] + static_cast<float>(x1) * xb[j + 16];
                }
                sum += d * bsum;
            }
            return sum;
        }
        case GGMLType::Q4_K: {
            const auto* blocks = static_cast<const BlockQ4_K*>(src);
            int64_t nb = n / 256;
            float sum = 0.0f;
#if defined(__AVX2__) || defined(_MSC_VER)
            if (use_avx2_for_current_row()) {
                const __m128i mask_lo = _mm_set1_epi8(0x0F);
                __m256 total_acc = _mm256_setzero_ps();
                for (int64_t b = 0; b < nb; ++b) {
                    const float d = fp16_to_fp32(blocks[b].d);
                    const float min_val = fp16_to_fp32(blocks[b].dmin);
                    const uint8_t* q = blocks[b].qs;
                    const float* xb = x + b * 256;
                    int is = 0;
                    auto get_scale_min = [&](int j, uint8_t& sc, uint8_t& m) {
                        if (j < 4) {
                            sc = blocks[b].scales[j] & 63;
                            m  = blocks[b].scales[j + 4] & 63;
                        } else {
                            sc = (blocks[b].scales[j + 4] & 0xF) | ((blocks[b].scales[j - 4] >> 6) << 4);
                            m  = (blocks[b].scales[j + 4] >> 4)  | ((blocks[b].scales[j] >> 6) << 4);
                        }
                    };
                    for (int j = 0; j < 256; j += 64) {
                        uint8_t sc1, m1, sc2, m2;
                        get_scale_min(is + 0, sc1, m1);
                        get_scale_min(is + 1, sc2, m2);
                        const __m256 vd1 = _mm256_set1_ps(d * sc1);
                        const __m256 vdm1 = _mm256_set1_ps(min_val * m1);
                        const __m256 vd2 = _mm256_set1_ps(d * sc2);
                        const __m256 vdm2 = _mm256_set1_ps(min_val * m2);

                        __m256 s1 = _mm256_setzero_ps(), sx1 = _mm256_setzero_ps();
                        __m256 s2 = _mm256_setzero_ps(), sx2 = _mm256_setzero_ps();
                        for (int k = 0; k < 32; k += 16) {
                            __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + k));
                            __m128i lo = _mm_and_si128(q16, mask_lo);
                            __m128i hi = _mm_and_si128(_mm_srli_epi16(q16, 4), mask_lo);

                            __m256 x0 = _mm256_loadu_ps(xb + k);
                            __m256 x1 = _mm256_loadu_ps(xb + k + 8);
                            __m256 x2 = _mm256_loadu_ps(xb + 32 + k);
                            __m256 x3 = _mm256_loadu_ps(xb + 32 + k + 8);

                            s1  = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), x0, s1);
                            s1  = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), x1, s1);
                            if constexpr (!Prepared) sx1 = _mm256_add_ps(sx1, _mm256_add_ps(x0, x1));

                            s2  = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), x2, s2);
                            s2  = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), x3, s2);
                            if constexpr (!Prepared) sx2 = _mm256_add_ps(sx2, _mm256_add_ps(x2, x3));
                        }
                        if constexpr (Prepared) {
                            sx1 = _mm256_loadu_ps(sums + b*64 + j/4);
                            sx2 = _mm256_loadu_ps(sums + b*64 + j/4 + 8);
                        }
                        total_acc = _mm256_fmadd_ps(vd1, s1, total_acc);
                        total_acc = _mm256_fnmadd_ps(vdm1, sx1, total_acc);
                        total_acc = _mm256_fmadd_ps(vd2, s2, total_acc);
                        total_acc = _mm256_fnmadd_ps(vdm2, sx2, total_acc);
                        q += 32;
                        xb += 64;
                        is += 2;
                    }
                }
                return hsum_avx2(total_acc);
            }
#endif
            for (int64_t b = 0; b < nb; ++b) {
                const float d = fp16_to_fp32(blocks[b].d);
                const float min_val = fp16_to_fp32(blocks[b].dmin);
                const uint8_t* q = blocks[b].qs;
                const float* xb = x + b * 256;
                int is = 0;
                auto get_scale_min = [&](int j, uint8_t& sc, uint8_t& m) {
                    if (j < 4) {
                        sc = blocks[b].scales[j] & 63;
                        m  = blocks[b].scales[j + 4] & 63;
                    } else {
                        sc = (blocks[b].scales[j + 4] & 0xF) | ((blocks[b].scales[j - 4] >> 6) << 4);
                        m  = (blocks[b].scales[j + 4] >> 4)  | ((blocks[b].scales[j] >> 6) << 4);
                    }
                };
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min(is + 0, sc1, m1);
                    get_scale_min(is + 1, sc2, m2);
                    const float d1 = d * sc1, dm1 = min_val * m1;
                    const float d2 = d * sc2, dm2 = min_val * m2;
                    float s1 = 0.0f, sx1 = 0.0f;
                    float s2 = 0.0f, sx2 = 0.0f;
                    BHRAMA_DIAG_NO_VECTOR
                    for (int l = 0; l < 32; ++l) {
                        s1  += static_cast<float>(q[l] & 0xF) * xb[l];
                        sx1 += xb[l];
                        s2  += static_cast<float>(q[l] >> 4) * xb[l + 32];
                        sx2 += xb[l + 32];
                    }
                    sum += d1 * s1 - dm1 * sx1 + d2 * s2 - dm2 * sx2;
                    q += 32;
                    xb += 64;
                    is += 2;
                }
            }
            return sum;
        }
        case GGMLType::Q6_K: {
            const auto* blocks = static_cast<const BlockQ6_K*>(src);
            int64_t nb = n / 256;
            float sum = 0.0f;
#if defined(__AVX2__) || defined(_MSC_VER)
            if (use_avx2_for_current_row()) {
                __m256 total_acc = _mm256_setzero_ps();
                for (int64_t b = 0; b < nb; ++b) {
                    const float d = fp16_to_fp32(blocks[b].d);
                    const uint8_t* ql = blocks[b].ql;
                    const uint8_t* qh = blocks[b].qh;
                    const int8_t* sc = blocks[b].scales;
                    const float* xb = x + b * 256;
                    __m256 bacc = _mm256_setzero_ps();
                    for (int n_blk = 0; n_blk < 256; n_blk += 128) {
                        const auto high=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
                        const auto loMask=_mm256_set1_epi8(15);
                        for (int g = 0; g < 4; ++g) {
                            auto low=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql+32*(g&1)));
                            if(g>=2) low=_mm256_srli_epi16(low,4);
                            auto bits=_mm256_srl_epi16(high,_mm_cvtsi32_si128(2*g));
                            auto codes=_mm256_or_si256(_mm256_and_si256(low,loMask),
                                _mm256_and_si256(_mm256_slli_epi16(bits,4),_mm256_set1_epi8(48)));
                            alignas(32) int8_t qg[32];
                            _mm256_store_si256(reinterpret_cast<__m256i*>(qg),
                                _mm256_sub_epi8(codes,_mm256_set1_epi8(32)));
                            const float* xg = xb + g * 32;
                            const __m256 s_lo = _mm256_set1_ps(static_cast<float>(sc[g * 2 + 0]));
                            const __m256 s_hi = _mm256_set1_ps(static_cast<float>(sc[g * 2 + 1]));
                            for (int k = 0; k < 16; k += 8) {
                                __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qg + k))));
                                __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qg + 16 + k))));
                                bacc = _mm256_fmadd_ps(_mm256_mul_ps(s_lo, w0), _mm256_loadu_ps(xg + k), bacc);
                                bacc = _mm256_fmadd_ps(_mm256_mul_ps(s_hi, w1), _mm256_loadu_ps(xg + 16 + k), bacc);
                            }
                        }
                        xb += 128;
                        ql += 64;
                        qh += 32;
                        sc += 8;
                    }
                    total_acc = _mm256_fmadd_ps(_mm256_set1_ps(d), bacc, total_acc);
                }
                return hsum_avx2(total_acc);
            }
#endif
            for (int64_t b = 0; b < nb; ++b) {
                const float d = fp16_to_fp32(blocks[b].d);
                const uint8_t* ql = blocks[b].ql;
                const uint8_t* qh = blocks[b].qh;
                const int8_t* sc = blocks[b].scales;
                const float* xb = x + b * 256;
                float bsum = 0.0f;
                for (int n_blk = 0; n_blk < 256; n_blk += 128) {
                    BHRAMA_DIAG_NO_VECTOR
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        const int8_t q1 = static_cast<int8_t>((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int8_t q3 = static_cast<int8_t>((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                        bsum += sc[is + 0] * q1 * xb[l +  0]
                              + sc[is + 2] * q2 * xb[l + 32]
                              + sc[is + 4] * q3 * xb[l + 64]
                              + sc[is + 6] * q4 * xb[l + 96];
                    }
                    xb += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
                sum += d * bsum;
            }
            return sum;
        }
        default: {
            thread_local std::vector<float> tmp;
            if (static_cast<int64_t>(tmp.size()) < n) tmp.resize(static_cast<size_t>(n));
            dequantize_row(src, type, tmp.data(), n);
            float sum = 0.0f;
            for (int64_t i = 0; i < n; ++i) sum += tmp[i] * x[i];
            return sum;
        }
    }
}

// ---------------------------------------------------------------------------
// GGUF Reader (Memory-mapped on Windows, vector fallback elsewhere)
// ---------------------------------------------------------------------------
enum class GGUFMetaType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12,
};

struct GGUFMetaValue {
    GGUFMetaType type = GGUFMetaType::UINT32;
    uint64_t u64 = 0;
    int64_t  i64 = 0;
    double   f64 = 0.0;
    bool     b   = false;
    std::string str;
    std::vector<std::string> str_arr;
    std::vector<float>       f32_arr;
    std::vector<int32_t>     i32_arr;

    int64_t as_int(int64_t def = 0) const {
        switch (type) {
            case GGUFMetaType::UINT8:
            case GGUFMetaType::UINT16:
            case GGUFMetaType::UINT32:
            case GGUFMetaType::UINT64: return static_cast<int64_t>(u64);
            case GGUFMetaType::INT8:
            case GGUFMetaType::INT16:
            case GGUFMetaType::INT32:
            case GGUFMetaType::INT64:  return i64;
            default: return def;
        }
    }

    float as_float(float def = 0.0f) const {
        if (type == GGUFMetaType::FLOAT32 || type == GGUFMetaType::FLOAT64) return static_cast<float>(f64);
        return def;
    }
};

struct GGUFTensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    uint64_t dims[4] = {1, 1, 1, 1};
    GGMLType type = GGMLType::F32;
    uint64_t offset = 0;
    const uint8_t* data = nullptr;

    int64_t ne0() const { return static_cast<int64_t>(dims[0]); }
    int64_t ne1() const { return n_dims > 1 ? static_cast<int64_t>(dims[1]) : 1; }

    size_t row_bytes() const {
        size_t bs = ggml_block_size(type);
        size_t tb = ggml_type_bytes(type);
        if (bs == 0 || tb == 0) return 0;
        return static_cast<size_t>((ne0() / static_cast<int64_t>(bs)) * static_cast<int64_t>(tb));
    }

    const void* row_ptr(int64_t row) const {
        return data + static_cast<size_t>(row) * row_bytes();
    }
};

class GGUFFile {
public:
    uint32_t version = 0;
    uint64_t alignment = 32;
    std::unordered_map<std::string, GGUFMetaValue> metadata;
    std::unordered_map<std::string, GGUFTensorInfo> tensors;
    std::vector<architecture::MetadataConflict> architecture_conflicts;

    double map_ms=0, parse_ms=0;
    ~GGUFFile() { close(); }

    void close() {
#ifdef _WIN32
        if (mapped_) { UnmapViewOfFile(mapped_); mapped_ = nullptr; }
        if (hMap_)   { CloseHandle(hMap_); hMap_ = nullptr; }
        if (hFile_ != INVALID_HANDLE_VALUE) { CloseHandle(hFile_); hFile_ = INVALID_HANDLE_VALUE; }
#endif
        buffer_.clear();
        base_ = nullptr;
        size_ = 0;
    }

    bool load(const std::string& path, std::string& err) {
        close();
        auto start=std::chrono::steady_clock::now();
#ifdef _WIN32
        hFile_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hFile_ == INVALID_HANDLE_VALUE) {
            err = "Failed to open GGUF file: " + path;
            return false;
        }
        LARGE_INTEGER fsize{};
        if (!GetFileSizeEx(hFile_, &fsize) || fsize.QuadPart < 16) {
            err = "GGUF file is empty or unreadable: " + path;
            close();
            return false;
        }
        size_ = static_cast<size_t>(fsize.QuadPart);
        hMap_ = CreateFileMappingA(hFile_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hMap_) {
            err = "CreateFileMappingA failed for: " + path;
            close();
            return false;
        }
        mapped_ = MapViewOfFile(hMap_, FILE_MAP_READ, 0, 0, 0);
        if (!mapped_) {
            err = "MapViewOfFile failed for: " + path;
            close();
            return false;
        }
        base_ = static_cast<const uint8_t*>(mapped_);
#else
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) { err = "Failed to open GGUF file: " + path; return false; }
        size_ = static_cast<size_t>(ifs.tellg());
        ifs.seekg(0, std::ios::beg);
        buffer_.resize(size_);
        if (!ifs.read(reinterpret_cast<char*>(buffer_.data()), static_cast<std::streamsize>(size_))) {
            err = "Failed to read GGUF file: " + path;
            return false;
        }
        base_ = buffer_.data();
#endif
        auto mapped=std::chrono::steady_clock::now();
        map_ms=std::chrono::duration<double,std::milli>(mapped-start).count();
        bool ok=parse(err);
        parse_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-mapped).count();
        return ok;
    }

    const GGUFMetaValue* meta(const std::string& key) const {
        auto it = metadata.find(key);
        return it == metadata.end() ? nullptr : &it->second;
    }

    const GGUFTensorInfo* tensor(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

    const uint8_t* raw_base() const { return base_; }
    size_t file_size() const { return size_; }

private:
#ifdef _WIN32
    HANDLE hFile_ = INVALID_HANDLE_VALUE;
    HANDLE hMap_ = nullptr;
    void* mapped_ = nullptr;
#endif
    std::vector<uint8_t> buffer_;
    const uint8_t* base_ = nullptr;
    size_t size_ = 0;

    struct Cursor {
        const uint8_t* ptr;
        size_t rem;
        template <typename T>
        bool read(T& out) {
            if (rem < sizeof(T)) return false;
            std::memcpy(&out, ptr, sizeof(T));
            ptr += sizeof(T);
            rem -= sizeof(T);
            return true;
        }
        bool read_str(std::string& out) {
            uint64_t len = 0;
            if (!read(len)) return false;
            if (len > rem) return false;
            out.assign(reinterpret_cast<const char*>(ptr), static_cast<size_t>(len));
            ptr += len;
            rem -= static_cast<size_t>(len);
            return true;
        }
    };

    bool skip_or_read_value(Cursor& cur, GGUFMetaType type, GGUFMetaValue* dst) {
        GGUFMetaValue tmp;
        GGUFMetaValue& v = dst ? *dst : tmp;
        v.type = type;
        switch (type) {
            case GGUFMetaType::UINT8:   { uint8_t x;  if (!cur.read(x)) return false; v.u64 = x; return true; }
            case GGUFMetaType::INT8:    { int8_t x;   if (!cur.read(x)) return false; v.i64 = x; return true; }
            case GGUFMetaType::UINT16:  { uint16_t x; if (!cur.read(x)) return false; v.u64 = x; return true; }
            case GGUFMetaType::INT16:   { int16_t x;  if (!cur.read(x)) return false; v.i64 = x; return true; }
            case GGUFMetaType::UINT32:  { uint32_t x; if (!cur.read(x)) return false; v.u64 = x; return true; }
            case GGUFMetaType::INT32:   { int32_t x;  if (!cur.read(x)) return false; v.i64 = x; return true; }
            case GGUFMetaType::FLOAT32: { float x;    if (!cur.read(x)) return false; v.f64 = x; return true; }
            case GGUFMetaType::BOOL:    { uint8_t x;  if (!cur.read(x)) return false; v.b = (x != 0); return true; }
            case GGUFMetaType::STRING:  { return cur.read_str(v.str); }
            case GGUFMetaType::UINT64:  { return cur.read(v.u64); }
            case GGUFMetaType::INT64:   { return cur.read(v.i64); }
            case GGUFMetaType::FLOAT64: { return cur.read(v.f64); }
            case GGUFMetaType::ARRAY: {
                uint32_t elem_type_raw = 0;
                uint64_t count = 0;
                if (!cur.read(elem_type_raw) || !cur.read(count)) return false;
                auto elem_type = static_cast<GGUFMetaType>(elem_type_raw);
                for (uint64_t i = 0; i < count; ++i) {
                    GGUFMetaValue elem;
                    if (!skip_or_read_value(cur, elem_type, dst ? &elem : nullptr)) return false;
                    if (dst) {
                        if (elem_type == GGUFMetaType::STRING) dst->str_arr.push_back(std::move(elem.str));
                        else if (elem_type == GGUFMetaType::FLOAT32) dst->f32_arr.push_back(static_cast<float>(elem.f64));
                        else if (elem_type == GGUFMetaType::INT32) dst->i32_arr.push_back(static_cast<int32_t>(elem.i64));
                    }
                }
                return true;
            }
            default:
                return false;
        }
    }

    bool parse(std::string& err) {
        Cursor cur{base_, size_};
        char magic[4] = {};
        if (!cur.read(magic) || std::memcmp(magic, "GGUF", 4) != 0) {
            err = "Invalid GGUF magic header";
            return false;
        }
        if (!cur.read(version) || (version != 2 && version != 3)) {
            err = "Unsupported GGUF version: " + std::to_string(version);
            return false;
        }
        uint64_t n_tensors = 0, n_kv = 0;
        if (!cur.read(n_tensors) || !cur.read(n_kv)) {
            err = "Truncated GGUF header";
            return false;
        }

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key;
            uint32_t type_raw = 0;
            if (!cur.read_str(key) || !cur.read(type_raw)) {
                err = "Truncated GGUF metadata KV";
                return false;
            }
            GGUFMetaValue val;
            if (!skip_or_read_value(cur, static_cast<GGUFMetaType>(type_raw), &val)) {
                err = "Failed to parse GGUF metadata value for key: " + key;
                return false;
            }
            if (key == "general.alignment") {
                alignment = static_cast<uint64_t>(std::max<int64_t>(1, val.as_int(32)));
            }
            if (key == "general.architecture") {
                const auto existing = metadata.find(key);
                if (existing != metadata.end() &&
                    (existing->second.type != GGUFMetaType::STRING || val.type != GGUFMetaType::STRING || existing->second.str != val.str)) {
                    architecture_conflicts.push_back({key, existing->second.str, val.str});
                }
            }
            metadata[std::move(key)] = std::move(val);
        }

        if (!n_tensors || n_tensors>size_/24 || alignment>size_ || (alignment&(alignment-1))) {
            err="Invalid tensor count or alignment";
            return false;
        }
        std::vector<GGUFTensorInfo> list;
        list.reserve(static_cast<size_t>(n_tensors));
        for (uint64_t i = 0; i < n_tensors; ++i) {
            GGUFTensorInfo ti;
            uint32_t type_raw = 0;
            if (!cur.read_str(ti.name) || !cur.read(ti.n_dims) || !ti.n_dims || ti.n_dims > 4) {
                err = "Invalid GGUF tensor info";
                return false;
            }
            for (uint32_t d = 0; d < ti.n_dims; ++d) {
                if (!cur.read(ti.dims[d])) { err = "Truncated tensor dims"; return false; }
            }
            if (!cur.read(type_raw) || !cur.read(ti.offset)) {
                err = "Truncated tensor type/offset";
                return false;
            }
            ti.type = static_cast<GGMLType>(type_raw);
            list.push_back(std::move(ti));
        }

        size_t header_end = static_cast<size_t>(cur.ptr - base_);
        size_t data_offset = ((header_end + alignment - 1) / alignment) * alignment;
        if (data_offset > size_) {
            err = "GGUF tensor data offset exceeds file size";
            return false;
        }

        for (auto& ti : list) {
            if (ti.offset>=size_-data_offset || tensors.count(ti.name)) {
                err="Invalid offset or duplicate tensor: "+ti.name;
                return false;
            }
            for(uint32_t i=0;i<ti.n_dims;++i) if (!ti.dims[i] || ti.dims[i]>INT_MAX) {
                err="Invalid tensor dimensions: "+ti.name;
                return false;
            }
            size_t abs_off = data_offset + static_cast<size_t>(ti.offset);
            if (abs_off >= size_) {
                err = "Tensor offset out of bounds: " + ti.name;
                return false;
            }
            ti.data = base_ + abs_off;
            tensors[ti.name] = ti;
        }
        return true;
    }
};

} // namespace bhrama

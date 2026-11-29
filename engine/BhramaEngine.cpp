// BhramaEngine.cpp — Native C++20 GGUF Inference Engine & OpenAI-Compatible Server for Brahma Desk
// Implements:
//   - GGUF v2/v3 binary parser (memory-mapped on Windows)
//   - Dequantization & dot-product kernels: F32, F16, Q8_0, Q4_0, Q4_K, Q6_K
//   - Dense decoder-only Transformer (Llama / Qwen2 / Mistral style: RMSNorm, RoPE, GQA, SwiGLU, KV-cache)
//   - GGUF vocab tokenizer (BPE merges & SentencePiece score fallback + byte tokens)
//   - BrahmaDesk / llama-server compatible CLI (--version, -m, --host, --port, -c, -t, -ngl, --no-webui, etc.)
//   - WinSock2 HTTP/1.1 server: GET /health, GET /v1/models, POST /v1/chat/completions (SSE stream & JSON)

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#pragma comment(lib, "ws2_32.lib")
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#ifdef __AVX2__
#include <immintrin.h>
#elif defined(_MSC_VER)
#include <intrin.h>
#endif
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef BHRAMA_USE_CUDA
#include "BhramaEngine_cuda.cuh"
#endif

namespace bhrama {

static constexpr const char* ENGINE_VERSION = "BhramaEngine v0.3.0 (native-cpp20+avx2+cuda+cache)";

// ---------------------------------------------------------------------------
// Minimal JSON helpers (self-contained, zero external dependencies)
// ---------------------------------------------------------------------------
namespace json {

static std::string escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out;
}

struct Value {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool bool_val = false;
    double num_val = 0.0;
    std::string str_val;
    std::vector<Value> arr_val;
    std::map<std::string, Value> obj_val;

    const Value* get(const std::string& k) const {
        if (type != Object) return nullptr;
        auto it = obj_val.find(k);
        return it == obj_val.end() ? nullptr : &it->second;
    }
    std::string as_string(const std::string& def = "") const {
        return type == String ? str_val : def;
    }
    double as_number(double def = 0.0) const {
        return type == Number ? num_val : def;
    }
    bool as_bool(bool def = false) const {
        return type == Bool ? bool_val : def;
    }
};

class Parser {
public:
    explicit Parser(const std::string& src) : s_(src), pos_(0) {}

    bool parse(Value& out) {
        skip_ws();
        if (!parse_value(out)) return false;
        skip_ws();
        return true;
    }

private:
    const std::string& s_;
    size_t pos_;

    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n'))
            ++pos_;
    }

    bool parse_value(Value& out) {
        skip_ws();
        if (pos_ >= s_.size()) return false;
        char c = s_[pos_];
        if (c == '{') return parse_object(out);
        if (c == '[') return parse_array(out);
        if (c == '"') {
            out = Value{};
            out.type = Value::String;
            return parse_string(out.str_val);
        }
        if (c == 't' && s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            out = Value{};
            out.type = Value::Bool;
            out.bool_val = true;
            return true;
        }
        if (c == 'f' && s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            out = Value{};
            out.type = Value::Bool;
            out.bool_val = false;
            return true;
        }
        if (c == 'n' && s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            out = Value{};
            out.type = Value::Null;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out);
        return false;
    }

    bool parse_string(std::string& out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                char e = s_[pos_++];
                switch (e) {
                    case '"': out += '"'; break;
                    case '\\': out += '\\'; break;
                    case '/': out += '/'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'n': out += '\n'; break;
                    case 'r': out += '\r'; break;
                    case 't': out += '\t'; break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) return false;
                        unsigned int cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = s_[pos_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (h - 'A' + 10);
                            else return false;
                        }
                        if (cp < 0x80) {
                            out += static_cast<char>(cp);
                        } else if (cp < 0x800) {
                            out += static_cast<char>(0xC0 | (cp >> 6));
                            out += static_cast<char>(0x80 | (cp & 0x3F));
                        } else {
                            out += static_cast<char>(0xE0 | (cp >> 12));
                            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                            out += static_cast<char>(0x80 | (cp & 0x3F));
                        }
                        break;
                    }
                    default: out += e; break;
                }
            } else {
                out += c;
            }
        }
        return false;
    }

    bool parse_number(Value& out) {
        size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        out = Value{};
        out.type = Value::Number;
        out.num_val = std::strtod(s_.substr(start, pos_ - start).c_str(), nullptr);
        return true;
    }

    bool parse_array(Value& out) {
        ++pos_; // '['
        out = Value{};
        out.type = Value::Array;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
        while (pos_ < s_.size()) {
            Value elem;
            if (!parse_value(elem)) return false;
            out.arr_val.push_back(std::move(elem));
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
            if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
            return false;
        }
        return false;
    }

    bool parse_object(Value& out) {
        ++pos_; // '{'
        out = Value{};
        out.type = Value::Object;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
        while (pos_ < s_.size()) {
            skip_ws();
            std::string key;
            if (!parse_string(key)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') return false;
            ++pos_;
            Value val;
            if (!parse_value(val)) return false;
            out.obj_val[std::move(key)] = std::move(val);
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
            if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
            return false;
        }
        return false;
    }
};

} // namespace json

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
        default: return 0;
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
        default: return 0;
    }
}

// Dequantize one row of `n` elements into `dst`
static void dequantize_row(const void* src, GGMLType type, float* dst, int64_t n) {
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
static float vec_dot_row(const void* src, GGMLType type, const float* x, int64_t n) {
    switch (type) {
        case GGMLType::F32: {
            const float* w = static_cast<const float*>(src);
#if defined(__AVX2__) || defined(_MSC_VER)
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
            for (int64_t b = 0; b < nb; ++b) {
                float d = fp16_to_fp32(blocks[b].d);
                float bsum = 0.0f;
                const float* xb = x + b * 32;
                for (int j = 0; j < 32; ++j) bsum += static_cast<float>(blocks[b].qs[j]) * xb[j];
                sum += d * bsum;
            }
            return sum;
        }
        case GGMLType::Q4_0: {
            const auto* blocks = static_cast<const BlockQ4_0*>(src);
            int64_t nb = n / 32;
            float sum = 0.0f;
            for (int64_t b = 0; b < nb; ++b) {
                float d = fp16_to_fp32(blocks[b].d);
                float bsum = 0.0f;
                const float* xb = x + b * 32;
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
            for (int64_t b = 0; b < nb; ++b) {
                const float d = fp16_to_fp32(blocks[b].d);
                const uint8_t* ql = blocks[b].ql;
                const uint8_t* qh = blocks[b].qh;
                const int8_t* sc = blocks[b].scales;
                const float* xb = x + b * 256;
                float bsum = 0.0f;
                for (int n_blk = 0; n_blk < 256; n_blk += 128) {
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
        return parse(err);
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
            metadata[std::move(key)] = std::move(val);
        }

        std::vector<GGUFTensorInfo> list;
        list.reserve(static_cast<size_t>(n_tensors));
        for (uint64_t i = 0; i < n_tensors; ++i) {
            GGUFTensorInfo ti;
            uint32_t type_raw = 0;
            if (!cur.read_str(ti.name) || !cur.read(ti.n_dims) || ti.n_dims > 4) {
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

// ---------------------------------------------------------------------------
// Tokenizer (GGUF vocab + BPE merges / SentencePiece score greedy fallback)
// ---------------------------------------------------------------------------
struct Tokenizer {
    std::vector<std::string> vocab;
    std::vector<float> scores;
    std::unordered_map<std::string, int> token_to_id;
    std::unordered_map<std::string, int> merge_rank;
    int bos_id = 1;
    int eos_id = 2;
    bool is_gpt2_bpe = false;

    void init(const GGUFFile& gguf) {
        if (const auto* m = gguf.meta("tokenizer.ggml.tokens")) {
            vocab = m->str_arr;
            for (size_t i = 0; i < vocab.size(); ++i) {
                token_to_id[vocab[i]] = static_cast<int>(i);
            }
        }
        if (const auto* m = gguf.meta("tokenizer.ggml.scores")) {
            scores = m->f32_arr;
        }
        if (const auto* m = gguf.meta("tokenizer.ggml.merges")) {
            for (size_t i = 0; i < m->str_arr.size(); ++i) {
                merge_rank[m->str_arr[i]] = static_cast<int>(i);
            }
        }
        if (const auto* m = gguf.meta("tokenizer.ggml.model")) {
            is_gpt2_bpe = (m->str == "gpt2");
        }
        if (const auto* m = gguf.meta("tokenizer.ggml.bos_token_id")) {
            bos_id = static_cast<int>(m->as_int(1));
        }
        if (const auto* m = gguf.meta("tokenizer.ggml.eos_token_id")) {
            eos_id = static_cast<int>(m->as_int(2));
        }
    }

    static std::string gpt2_encode_bytes(const std::string& text) {
        // Minimal UTF-8 / space -> Ġ mapping for GPT2-style BPE vocabularies
        std::string out;
        out.reserve(text.size() * 2);
        for (unsigned char c : text) {
            if (c == ' ') out += "\xC4\xA0"; // Ġ
            else if (c == '\n') out += "\xC4\x8A"; // Ċ
            else out += static_cast<char>(c);
        }
        return out;
    }

    static std::string decode_token_text(const std::string& tok, bool gpt2) {
        // Handle <0xXX> byte tokens
        if (tok.size() == 6 && tok.compare(0, 3, "<0x") == 0 && tok[5] == '>') {
            char* endp = nullptr;
            unsigned long val = std::strtoul(tok.c_str() + 3, &endp, 16);
            if (endp == tok.c_str() + 5) {
                return std::string(1, static_cast<char>(val));
            }
        }
        std::string out;
        out.reserve(tok.size());
        for (size_t i = 0; i < tok.size();) {
            // SentencePiece ▁ (U+2581: E2 96 81)
            if (!gpt2 && i + 2 < tok.size() &&
                static_cast<unsigned char>(tok[i]) == 0xE2 &&
                static_cast<unsigned char>(tok[i + 1]) == 0x96 &&
                static_cast<unsigned char>(tok[i + 2]) == 0x81) {
                out += ' ';
                i += 3;
            } else if (gpt2 && i + 1 < tok.size() &&
                       static_cast<unsigned char>(tok[i]) == 0xC4 &&
                       static_cast<unsigned char>(tok[i + 1]) == 0xA0) {
                out += ' ';
                i += 2;
            } else if (gpt2 && i + 1 < tok.size() &&
                       static_cast<unsigned char>(tok[i]) == 0xC4 &&
                       static_cast<unsigned char>(tok[i + 1]) == 0x8A) {
                out += '\n';
                i += 2;
            } else {
                out += tok[i++];
            }
        }
        return out;
    }

    std::vector<int> encode(const std::string& text, bool add_bos) const {
        std::vector<int> ids;
        if (add_bos && bos_id >= 0 && bos_id < static_cast<int>(vocab.size()) && !is_gpt2_bpe) {
            ids.push_back(bos_id);
        }
        if (text.empty() || vocab.empty()) return ids;

        // Split on special tokens like <|im_start|>, <|im_end|>, <|endoftext|> if present in vocab
        size_t pos = 0;
        while (pos < text.size()) {
            size_t sp_start = text.find("<|", pos);
            if (sp_start != std::string::npos) {
                size_t sp_end = text.find("|>", sp_start + 2);
                if (sp_end != std::string::npos) {
                    std::string sp = text.substr(sp_start, sp_end + 2 - sp_start);
                    auto sit = token_to_id.find(sp);
                    if (sit != token_to_id.end()) {
                        if (sp_start > pos) {
                            auto sub = encode_segment(text.substr(pos, sp_start - pos));
                            ids.insert(ids.end(), sub.begin(), sub.end());
                        }
                        ids.push_back(sit->second);
                        pos = sp_end + 2;
                        continue;
                    }
                }
            }
            auto sub = encode_segment(text.substr(pos));
            ids.insert(ids.end(), sub.begin(), sub.end());
            break;
        }
        return ids;
    }

    std::vector<int> encode_segment(const std::string& text) const {
        std::vector<int> ids;
        if (text.empty() || vocab.empty()) return ids;

        std::string norm;
        if (is_gpt2_bpe) {
            norm = gpt2_encode_bytes(text);
        } else {
            // SentencePiece style: replace spaces with ▁
            for (size_t i = 0; i < text.size(); ++i) {
                if (text[i] == ' ') norm += "\xE2\x96\x81";
                else norm += text[i];
            }
        }

        // Split into UTF-8 codepoints as initial symbols
        std::vector<std::string> syms;
        for (size_t i = 0; i < norm.size();) {
            unsigned char c = static_cast<unsigned char>(norm[i]);
            size_t len = 1;
            if ((c & 0xE0) == 0xC0) len = 2;
            else if ((c & 0xF0) == 0xE0) len = 3;
            else if ((c & 0xF8) == 0xF0) len = 4;
            if (i + len > norm.size()) len = 1;
            syms.push_back(norm.substr(i, len));
            i += len;
        }

        // Iteratively merge best adjacent pair (using BPE merges or SentencePiece scores)
        while (syms.size() >= 2) {
            int best_idx = -1;
            int best_rank = std::numeric_limits<int>::max();
            float best_score = -std::numeric_limits<float>::infinity();

            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                if (!merge_rank.empty()) {
                    auto it = merge_rank.find(syms[i] + " " + syms[i + 1]);
                    if (it != merge_rank.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_idx = static_cast<int>(i);
                    }
                } else {
                    auto it = token_to_id.find(syms[i] + syms[i + 1]);
                    if (it != token_to_id.end()) {
                        float sc = (it->second < static_cast<int>(scores.size())) ? scores[it->second] : 0.0f;
                        if (sc > best_score) {
                            best_score = sc;
                            best_idx = static_cast<int>(i);
                        }
                    }
                }
            }
            if (best_idx < 0) break;
            syms[best_idx] += syms[best_idx + 1];
            syms.erase(syms.begin() + best_idx + 1);
        }

        for (const auto& s : syms) {
            auto it = token_to_id.find(s);
            if (it != token_to_id.end()) {
                ids.push_back(it->second);
            } else {
                // Byte fallback <0xXX>
                for (unsigned char b : s) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
                    auto bit = token_to_id.find(buf);
                    if (bit != token_to_id.end()) ids.push_back(bit->second);
                }
            }
        }
        return ids;
    }

    std::string decode(int id) const {
        if (id < 0 || id >= static_cast<int>(vocab.size())) return "";
        return decode_token_text(vocab[id], is_gpt2_bpe);
    }
};

// ---------------------------------------------------------------------------
// Transformer Model & Inference State
// ---------------------------------------------------------------------------
struct ModelConfig {
    std::string arch = "llama";
    int n_vocab = 32000;
    int n_embd = 0;
    int n_head = 0;
    int n_head_kv = 0;
    int n_layer = 0;
    int n_ff = 0;
    int max_seq_len = 2048;
    float rms_eps = 1e-5f;
    float rope_theta = 10000.0f;
    int head_dim = 0;
    int q_dim = 0;
    bool neox_rope = false;
};

struct LayerWeights {
    const GGUFTensorInfo* attn_norm = nullptr;
    const GGUFTensorInfo* wq = nullptr;
    const GGUFTensorInfo* wk = nullptr;
    const GGUFTensorInfo* wv = nullptr;
    const GGUFTensorInfo* bq = nullptr;
    const GGUFTensorInfo* bk = nullptr;
    const GGUFTensorInfo* bv = nullptr;
    const GGUFTensorInfo* wo = nullptr;
    const GGUFTensorInfo* q_norm = nullptr;
    const GGUFTensorInfo* k_norm = nullptr;
    const GGUFTensorInfo* ffn_norm = nullptr;
    const GGUFTensorInfo* w_gate = nullptr;
    const GGUFTensorInfo* w_up = nullptr;
    const GGUFTensorInfo* w_down = nullptr;

    // Pre-dequantized F32 caches for zero-overhead per-token norm/bias
    std::vector<float> attn_norm_f32;
    std::vector<float> ffn_norm_f32;
    std::vector<float> q_norm_f32;
    std::vector<float> k_norm_f32;
    std::vector<float> bq_f32;
    std::vector<float> bk_f32;
    std::vector<float> bv_f32;

    // Optional GPU-resident copies (VRAM)
    void* d_wq = nullptr;
    void* d_wk = nullptr;
    void* d_wv = nullptr;
    void* d_wo = nullptr;
    void* d_w_gate = nullptr;
    void* d_w_up = nullptr;
    void* d_w_down = nullptr;
};

class PersistentThreadPool {
public:
    explicit PersistentThreadPool(int n_threads) { resize(n_threads); }
    ~PersistentThreadPool() { stop(); }

    void stop() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& t : workers_) if (t.joinable()) t.join();
        workers_.clear();
    }

    void resize(int n) {
        stop();
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = false;
            gen_ = 0;
            active_ = 0;
            fn_ = nullptr;
        }
        n = std::max(1, n);
        if (n <= 1) return;
        workers_.reserve(n - 1);
        for (int i = 1; i < n; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
    }

    int size() const { return static_cast<int>(workers_.size()) + 1; }

    void parallel_for(int64_t total, const std::function<void(int64_t, int64_t)>& fn) {
        int nt = size();
        if (nt <= 1 || total < 64) {
            fn(0, total);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            fn_ = &fn;
            total_ = total;
            active_ = nt - 1;
            ++gen_;
        }
        cv_.notify_all();
        // Worker 0 (calling thread) executes slice 0
        int64_t r0 = 0;
        int64_t r1 = total / nt;
        fn(r0, r1);
        std::unique_lock<std::mutex> lk(mtx_);
        done_cv_.wait(lk, [this]() { return active_ == 0; });
    }

private:
    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    bool stop_ = false;
    uint64_t gen_ = 0;
    int active_ = 0;
    int64_t total_ = 0;
    const std::function<void(int64_t, int64_t)>* fn_ = nullptr;

    void worker_loop(int tid) {
        uint64_t local_gen = 0;
        while (true) {
            const std::function<void(int64_t, int64_t)>* fn = nullptr;
            int64_t total = 0;
            int nt = size();
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_.wait(lk, [this, &local_gen]() { return stop_ || gen_ != local_gen; });
                if (stop_) return;
                local_gen = gen_;
                fn = fn_;
                total = total_;
            }
            int64_t r0 = (total * tid) / nt;
            int64_t r1 = (total * (tid + 1)) / nt;
            (*fn)(r0, r1);
            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (--active_ == 0) done_cv_.notify_one();
            }
        }
    }
};

class TransformerEngine {
public:
    GGUFFile gguf;
    Tokenizer tokenizer;
    ModelConfig cfg;
    int n_threads = 4;
    int gpu_layers_offloaded = 0;
    std::string load_mode = "auto";
    std::string resolved_mode = "cpu";
    std::string ssd_cache_dir;
    std::string gpu_name;
    bool cache_loaded_from_ssd = false;
    mutable PersistentThreadPool pool{1};

    const GGUFTensorInfo* tok_embd = nullptr;
    const GGUFTensorInfo* output_norm = nullptr;
    const GGUFTensorInfo* output_weight = nullptr;
    void* d_output_weight = nullptr;
    std::vector<float> output_norm_f32;
    std::vector<float> rope_cos;
    std::vector<float> rope_sin;
    std::vector<LayerWeights> layers;

    ~TransformerEngine() { release_gpu(); }

    static void prefetch_memory_range(const void* addr, size_t bytes) {
#ifdef _WIN32
        if (!addr || bytes == 0) return;
        struct WinMemoryRangeEntry { void* VirtualAddress; size_t NumberOfBytes; };
        using PrefetchFn = BOOL (WINAPI*)(HANDLE, ULONG_PTR, WinMemoryRangeEntry*, ULONG);
        static PrefetchFn fn = reinterpret_cast<PrefetchFn>(
            GetProcAddress(GetModuleHandleA("kernel32.dll"), "PrefetchVirtualMemory")
        );
        if (!fn) return;
        // Prefetch in <= 64 MiB chunks so Windows doesn't stall UI threads
        const size_t chunk = 64ull * 1024 * 1024;
        const uint8_t* p = static_cast<const uint8_t*>(addr);
        size_t remaining = bytes;
        while (remaining > 0) {
            size_t len = std::min(remaining, chunk);
            WinMemoryRangeEntry entry{const_cast<uint8_t*>(p), len};
            fn(GetCurrentProcess(), 1, &entry, 0);
            p += len;
            remaining -= len;
        }
#else
        (void)addr;
        (void)bytes;
#endif
    }

    static std::string normalize_load_mode(const std::string& raw) {
        std::string m = raw;
        std::transform(m.begin(), m.end(), m.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        if (m.empty()) return "auto";
        if (m == "ssd") return "cpu+ram+ssd+gpu";
        if (m == "cpu+gpu") return "hybrid";
        if (m == "auto" || m == "cpu" || m == "cpu+ram" || m == "hybrid" ||
            m == "cpu+ram+gpu" || m == "cpu+ram+ssd+gpu" || m == "gpu") {
            return m;
        }
        return "auto";
    }

    static std::string fnv1a_hex(const std::string& s) {
        uint64_t h = 14695981039346656037ULL;
        for (unsigned char c : s) {
            h ^= c;
            h *= 1099511628211ULL;
        }
        std::ostringstream oss;
        oss << std::hex << std::setw(16) << std::setfill('0') << h;
        return oss.str();
    }

    void build_and_sync_caches(const std::string& model_path) {
        cache_loaded_from_ssd = false;
        const int dim = cfg.n_embd;
        const int q_dim = cfg.q_dim;
        const int kv_dim = cfg.n_head_kv * cfg.head_dim;
        const int half = cfg.head_dim / 2;

        std::string cache_file;
        if (!ssd_cache_dir.empty()) {
            std::error_code ec;
            std::filesystem::create_directories(ssd_cache_dir, ec);
            if (!ec) {
                std::string sig = model_path + "|" + std::to_string(gguf.file_size()) +
                                  "|ctx=" + std::to_string(cfg.max_seq_len);
                cache_file = (std::filesystem::path(ssd_cache_dir) / (fnv1a_hex(sig) + ".bcache")).string();
            }
        }

        const uint32_t CACHE_MAGIC = 0x42434131; // "BCA1"
        if (!cache_file.empty()) {
            std::ifstream ifs(cache_file, std::ios::binary);
            uint32_t magic = 0;
            int32_t c_layers = 0, c_seq = 0, c_hd = 0, c_dim = 0;
            if (ifs &&
                ifs.read(reinterpret_cast<char*>(&magic), sizeof(magic)) && magic == CACHE_MAGIC &&
                ifs.read(reinterpret_cast<char*>(&c_layers), sizeof(c_layers)) && c_layers == cfg.n_layer &&
                ifs.read(reinterpret_cast<char*>(&c_seq), sizeof(c_seq)) && c_seq == cfg.max_seq_len &&
                ifs.read(reinterpret_cast<char*>(&c_hd), sizeof(c_hd)) && c_hd == cfg.head_dim &&
                ifs.read(reinterpret_cast<char*>(&c_dim), sizeof(c_dim)) && c_dim == dim) {
                auto read_vec = [&](std::vector<float>& v, size_t expected) -> bool {
                    uint64_t sz = 0;
                    if (!ifs.read(reinterpret_cast<char*>(&sz), sizeof(sz)) || sz != expected) return false;
                    v.resize(sz);
                    return sz == 0 || static_cast<bool>(ifs.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(sz * sizeof(float))));
                };
                bool ok = read_vec(output_norm_f32, static_cast<size_t>(dim)) &&
                          read_vec(rope_cos, static_cast<size_t>(cfg.max_seq_len) * half) &&
                          read_vec(rope_sin, static_cast<size_t>(cfg.max_seq_len) * half);
                for (int l = 0; ok && l < cfg.n_layer; ++l) {
                    auto& lw = layers[l];
                    ok = read_vec(lw.attn_norm_f32, static_cast<size_t>(dim)) &&
                         read_vec(lw.ffn_norm_f32, static_cast<size_t>(dim)) &&
                         read_vec(lw.q_norm_f32, lw.q_norm ? static_cast<size_t>(cfg.head_dim) : 0) &&
                         read_vec(lw.k_norm_f32, lw.k_norm ? static_cast<size_t>(cfg.head_dim) : 0) &&
                         read_vec(lw.bq_f32, lw.bq ? static_cast<size_t>(q_dim) : 0) &&
                         read_vec(lw.bk_f32, lw.bk ? static_cast<size_t>(kv_dim) : 0) &&
                         read_vec(lw.bv_f32, lw.bv ? static_cast<size_t>(kv_dim) : 0);
                }
                if (ok) {
                    cache_loaded_from_ssd = true;
                    return;
                }
            }
        }

        // Compute F32 norms/biases and RoPE sin/cos tables
        output_norm_f32.resize(static_cast<size_t>(dim));
        dequantize_row(output_norm->data, output_norm->type, output_norm_f32.data(), dim);

        rope_cos.resize(static_cast<size_t>(cfg.max_seq_len) * half);
        rope_sin.resize(static_cast<size_t>(cfg.max_seq_len) * half);
        std::vector<float> inv_freq(half);
        for (int i = 0; i < half; ++i) {
            inv_freq[i] = 1.0f / std::pow(cfg.rope_theta, static_cast<float>(2 * i) / static_cast<float>(cfg.head_dim));
        }
        for (int pos = 0; pos < cfg.max_seq_len; ++pos) {
            float* c_row = rope_cos.data() + static_cast<size_t>(pos) * half;
            float* s_row = rope_sin.data() + static_cast<size_t>(pos) * half;
            for (int i = 0; i < half; ++i) {
                float val = static_cast<float>(pos) * inv_freq[i];
                c_row[i] = std::cos(val);
                s_row[i] = std::sin(val);
            }
        }

        for (int l = 0; l < cfg.n_layer; ++l) {
            auto& lw = layers[l];
            lw.attn_norm_f32.resize(static_cast<size_t>(dim));
            dequantize_row(lw.attn_norm->data, lw.attn_norm->type, lw.attn_norm_f32.data(), dim);
            lw.ffn_norm_f32.resize(static_cast<size_t>(dim));
            dequantize_row(lw.ffn_norm->data, lw.ffn_norm->type, lw.ffn_norm_f32.data(), dim);
            if (lw.q_norm) {
                lw.q_norm_f32.resize(static_cast<size_t>(cfg.head_dim));
                dequantize_row(lw.q_norm->data, lw.q_norm->type, lw.q_norm_f32.data(), cfg.head_dim);
            }
            if (lw.k_norm) {
                lw.k_norm_f32.resize(static_cast<size_t>(cfg.head_dim));
                dequantize_row(lw.k_norm->data, lw.k_norm->type, lw.k_norm_f32.data(), cfg.head_dim);
            }
            if (lw.bq) {
                lw.bq_f32.resize(static_cast<size_t>(q_dim));
                dequantize_row(lw.bq->data, lw.bq->type, lw.bq_f32.data(), q_dim);
            }
            if (lw.bk) {
                lw.bk_f32.resize(static_cast<size_t>(kv_dim));
                dequantize_row(lw.bk->data, lw.bk->type, lw.bk_f32.data(), kv_dim);
            }
            if (lw.bv) {
                lw.bv_f32.resize(static_cast<size_t>(kv_dim));
                dequantize_row(lw.bv->data, lw.bv->type, lw.bv_f32.data(), kv_dim);
            }
        }

        if (!cache_file.empty()) {
            std::ofstream ofs(cache_file, std::ios::binary | std::ios::trunc);
            if (ofs) {
                int32_t c_layers = cfg.n_layer, c_seq = cfg.max_seq_len, c_hd = cfg.head_dim, c_dim = dim;
                ofs.write(reinterpret_cast<const char*>(&CACHE_MAGIC), sizeof(CACHE_MAGIC));
                ofs.write(reinterpret_cast<const char*>(&c_layers), sizeof(c_layers));
                ofs.write(reinterpret_cast<const char*>(&c_seq), sizeof(c_seq));
                ofs.write(reinterpret_cast<const char*>(&c_hd), sizeof(c_hd));
                ofs.write(reinterpret_cast<const char*>(&c_dim), sizeof(c_dim));
                auto write_vec = [&](const std::vector<float>& v) {
                    uint64_t sz = v.size();
                    ofs.write(reinterpret_cast<const char*>(&sz), sizeof(sz));
                    if (sz > 0) ofs.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(sz * sizeof(float)));
                };
                write_vec(output_norm_f32);
                write_vec(rope_cos);
                write_vec(rope_sin);
                for (int l = 0; l < cfg.n_layer; ++l) {
                    const auto& lw = layers[l];
                    write_vec(lw.attn_norm_f32);
                    write_vec(lw.ffn_norm_f32);
                    write_vec(lw.q_norm_f32);
                    write_vec(lw.k_norm_f32);
                    write_vec(lw.bq_f32);
                    write_vec(lw.bk_f32);
                    write_vec(lw.bv_f32);
                }
            }
        }
    }

    void release_gpu() {
#ifdef BHRAMA_USE_CUDA
        for (auto& lw : layers) {
            bhrama_cuda::free_device(lw.d_wq);     lw.d_wq = nullptr;
            bhrama_cuda::free_device(lw.d_wk);     lw.d_wk = nullptr;
            bhrama_cuda::free_device(lw.d_wv);     lw.d_wv = nullptr;
            bhrama_cuda::free_device(lw.d_wo);     lw.d_wo = nullptr;
            bhrama_cuda::free_device(lw.d_w_gate); lw.d_w_gate = nullptr;
            bhrama_cuda::free_device(lw.d_w_up);   lw.d_w_up = nullptr;
            bhrama_cuda::free_device(lw.d_w_down); lw.d_w_down = nullptr;
        }
        bhrama_cuda::free_device(d_output_weight);
        d_output_weight = nullptr;
        bhrama_cuda::free_scratch();
#endif
    }

    bool load(
        const std::string& model_path,
        int ctx_limit,
        int threads,
        std::string& err,
        int requested_ngl = -1,
        const std::string& requested_mode = "auto",
        const std::string& cache_dir = ""
    ) {
        release_gpu();
        {
            std::lock_guard<std::mutex> lk(kv_cache_mtx_);
            cached_tokens_.clear();
            cached_logits_.clear();
            cached_kv_.reset();
        }
        n_threads = std::max(1, threads);
        pool.resize(n_threads);
        load_mode = normalize_load_mode(requested_mode);
        ssd_cache_dir = cache_dir;
        if (!gguf.load(model_path, err)) return false;

        if (const auto* a = gguf.meta("general.architecture")) cfg.arch = a->str;
        auto m_int = [&](const char* suffix, int def) -> int {
            std::string key = cfg.arch + "." + suffix;
            if (const auto* v = gguf.meta(key)) return static_cast<int>(v->as_int(def));
            return def;
        };
        auto m_flt = [&](const char* suffix, float def) -> float {
            std::string key = cfg.arch + "." + suffix;
            if (const auto* v = gguf.meta(key)) return v->as_float(def);
            return def;
        };

        tokenizer.init(gguf);
        cfg.n_vocab     = static_cast<int>(tokenizer.vocab.size());
        cfg.n_embd      = m_int("embedding_length", 0);
        cfg.n_head      = m_int("attention.head_count", 0);
        cfg.n_head_kv   = m_int("attention.head_count_kv", cfg.n_head);
        cfg.n_layer     = m_int("block_count", 0);
        cfg.n_ff        = m_int("feed_forward_length", 0);
        cfg.max_seq_len = std::min(ctx_limit > 0 ? ctx_limit : 2048, m_int("context_length", 2048));
        cfg.rms_eps     = m_flt("attention.layer_norm_rms_epsilon", 1e-5f);
        cfg.rope_theta  = m_flt("rope.freq_base", 10000.0f);

        if (cfg.n_embd <= 0 || cfg.n_head <= 0 || cfg.n_layer <= 0 || cfg.n_vocab <= 0) {
            err = "Incomplete GGUF model hyperparameters for arch: " + cfg.arch;
            return false;
        }
        cfg.head_dim = m_int("attention.key_length", cfg.n_embd / cfg.n_head);
        cfg.q_dim = cfg.n_head * cfg.head_dim;
        cfg.neox_rope = (cfg.arch == "qwen2" || cfg.arch == "qwen3" || cfg.arch == "qwen2moe" || cfg.arch == "qwen3moe");

        tok_embd      = gguf.tensor("token_embd.weight");
        output_norm   = gguf.tensor("output_norm.weight");
        output_weight = gguf.tensor("output.weight");
        if (!output_weight) output_weight = tok_embd; // weight tying

        if (!tok_embd || !output_norm || !output_weight) {
            err = "Missing core GGUF tensors (token_embd.weight / output_norm.weight / output.weight)";
            return false;
        }

        layers.resize(static_cast<size_t>(cfg.n_layer));
        for (int l = 0; l < cfg.n_layer; ++l) {
            std::string p = "blk." + std::to_string(l) + ".";
            auto& lw = layers[l];
            lw.attn_norm = gguf.tensor(p + "attn_norm.weight");
            lw.wq        = gguf.tensor(p + "attn_q.weight");
            lw.wk        = gguf.tensor(p + "attn_k.weight");
            lw.wv        = gguf.tensor(p + "attn_v.weight");
            lw.bq        = gguf.tensor(p + "attn_q.bias");
            lw.bk        = gguf.tensor(p + "attn_k.bias");
            lw.bv        = gguf.tensor(p + "attn_v.bias");
            lw.wo        = gguf.tensor(p + "attn_output.weight");
            lw.q_norm    = gguf.tensor(p + "attn_q_norm.weight");
            lw.k_norm    = gguf.tensor(p + "attn_k_norm.weight");
            lw.ffn_norm  = gguf.tensor(p + "ffn_norm.weight");
            lw.w_gate    = gguf.tensor(p + "ffn_gate.weight");
            lw.w_up      = gguf.tensor(p + "ffn_up.weight");
            lw.w_down    = gguf.tensor(p + "ffn_down.weight");
            if (!lw.attn_norm || !lw.wq || !lw.wk || !lw.wv || !lw.wo ||
                !lw.ffn_norm || !lw.w_gate || !lw.w_up || !lw.w_down) {
                err = "Missing tensor in layer " + std::to_string(l);
                return false;
            }
        }

        // Precompute F32 norms, biases, and RoPE sin/cos tables (with optional SSD .bcache)
        build_and_sync_caches(model_path);

        // Tiered Placement & GPU Offloading:
        //   cpu              : 0 GPU layers, OS mmap
        //   cpu+ram          : 0 GPU layers, full RAM prefetch
        //   hybrid / cpu+gpu : partial GPU offload (up to 50% or VRAM fit)
        //   cpu+ram+gpu      : VRAM-fit GPU layers + full RAM prefetch for CPU layers
        //   cpu+ram+ssd+gpu  : VRAM-fit GPU layers + bounded RAM prefetch + SSD mmap/cache
        //   gpu / auto       : Full GPU if supported & fits; auto falls back to cpu+ram+ssd+gpu
        gpu_layers_offloaded = 0;
        resolved_mode = (load_mode == "auto") ? "cpu+ram+ssd+gpu" : load_mode;
        bool want_gpu = (load_mode != "cpu" && load_mode != "cpu+ram") && (requested_ngl != 0);
#ifdef BHRAMA_USE_CUDA
        size_t free_vram = 0, total_vram = 0;
        char dev_name[128] = {};
        if (want_gpu && bhrama_cuda::init(&free_vram, &total_vram, dev_name, sizeof(dev_name))) {
            gpu_name = dev_name;
            size_t max_in = static_cast<size_t>(std::max({cfg.n_embd, cfg.q_dim, cfg.n_ff}));
            size_t max_out = static_cast<size_t>(std::max({cfg.n_embd, cfg.q_dim, cfg.n_ff, cfg.n_vocab}));
            // Keep >= 320 MiB VRAM headroom for display/CUDA runtime
            size_t budget = (free_vram > 320ull * 1024 * 1024) ? (free_vram - 320ull * 1024 * 1024) : 0;
            int target_layers = (requested_ngl > 0) ? std::min(requested_ngl, cfg.n_layer) : cfg.n_layer;
            if ((load_mode == "gpu" || load_mode == "auto") && requested_ngl < 0) {
                target_layers = cfg.n_layer;
            } else if (load_mode == "hybrid" && requested_ngl < 0) {
                target_layers = std::max(1, cfg.n_layer / 2);
            }

            if (budget > 0 && bhrama_cuda::alloc_scratch(max_in, max_out)) {
                size_t used = 0;
                auto tensor_bytes = [](const GGUFTensorInfo* t) -> size_t {
                    return t ? t->row_bytes() * static_cast<size_t>(t->ne1()) : 0;
                };
                for (int l = 0; l < target_layers; ++l) {
                    auto& lw = layers[l];
                    size_t lb = tensor_bytes(lw.wq) + tensor_bytes(lw.wk) + tensor_bytes(lw.wv) +
                                tensor_bytes(lw.wo) + tensor_bytes(lw.w_gate) + tensor_bytes(lw.w_up) +
                                tensor_bytes(lw.w_down);
                    if (used + lb > budget) break;
                    lw.d_wq     = bhrama_cuda::alloc_and_upload(lw.wq->data, tensor_bytes(lw.wq));
                    lw.d_wk     = bhrama_cuda::alloc_and_upload(lw.wk->data, tensor_bytes(lw.wk));
                    lw.d_wv     = bhrama_cuda::alloc_and_upload(lw.wv->data, tensor_bytes(lw.wv));
                    lw.d_wo     = bhrama_cuda::alloc_and_upload(lw.wo->data, tensor_bytes(lw.wo));
                    lw.d_w_gate = bhrama_cuda::alloc_and_upload(lw.w_gate->data, tensor_bytes(lw.w_gate));
                    lw.d_w_up   = bhrama_cuda::alloc_and_upload(lw.w_up->data, tensor_bytes(lw.w_up));
                    lw.d_w_down = bhrama_cuda::alloc_and_upload(lw.w_down->data, tensor_bytes(lw.w_down));
                    if (!lw.d_wq || !lw.d_wk || !lw.d_wv || !lw.d_wo || !lw.d_w_gate || !lw.d_w_up || !lw.d_w_down) {
                        bhrama_cuda::free_device(lw.d_wq); lw.d_wq = nullptr;
                        bhrama_cuda::free_device(lw.d_wk); lw.d_wk = nullptr;
                        bhrama_cuda::free_device(lw.d_wv); lw.d_wv = nullptr;
                        bhrama_cuda::free_device(lw.d_wo); lw.d_wo = nullptr;
                        bhrama_cuda::free_device(lw.d_w_gate); lw.d_w_gate = nullptr;
                        bhrama_cuda::free_device(lw.d_w_up); lw.d_w_up = nullptr;
                        bhrama_cuda::free_device(lw.d_w_down); lw.d_w_down = nullptr;
                        break;
                    }
                    used += lb;
                    ++gpu_layers_offloaded;
                }
                size_t out_b = tensor_bytes(output_weight);
                if (gpu_layers_offloaded == cfg.n_layer && used + out_b <= budget) {
                    d_output_weight = bhrama_cuda::alloc_and_upload(output_weight->data, out_b);
                }
            }
            if (load_mode == "auto") {
                resolved_mode = (gpu_layers_offloaded == cfg.n_layer) ? "gpu" : "cpu+ram+ssd+gpu";
            }
        }
#else
        (void)want_gpu;
#endif
        if (gpu_layers_offloaded < cfg.n_layer) {
            // Prefetch RAM-resident pages for smoother CPU/hybrid/SSD-tiered execution
            if (resolved_mode == "cpu+ram" || resolved_mode == "cpu+ram+gpu") {
                prefetch_memory_range(gguf.raw_base(), gguf.file_size());
            } else if (resolved_mode == "cpu+ram+ssd+gpu") {
                // Warm first 512 MiB (embeddings + hot layers) without saturating RAM
                size_t warm_bytes = std::min<size_t>(gguf.file_size(), 512ull * 1024 * 1024);
                prefetch_memory_range(gguf.raw_base(), warm_bytes);
            }
        }
        return true;
    }

    struct KVCache {
        int max_seq = 0;
        int kv_dim = 0;
        int n_layer = 0;
        std::vector<float> k;
        std::vector<float> v;

        void init(const ModelConfig& c) {
            max_seq = c.max_seq_len;
            kv_dim = c.n_head_kv * c.head_dim;
            n_layer = c.n_layer;
            const size_t need = static_cast<size_t>(n_layer) * max_seq * kv_dim;
            if (k.size() != need) k.assign(need, 0.0f);
            if (v.size() != need) v.assign(need, 0.0f);
        }
        void reset() {
            k.clear();
            v.clear();
            max_seq = 0;
            kv_dim = 0;
            n_layer = 0;
        }
        float* k_ptr(int layer, int pos) {
            return k.data() + (static_cast<size_t>(layer) * max_seq + pos) * kv_dim;
        }
        float* v_ptr(int layer, int pos) {
            return v.data() + (static_cast<size_t>(layer) * max_seq + pos) * kv_dim;
        }
    };

    struct ForwardScratch {
        std::vector<float> x, xb, xb2, q, att, hb, hb2, logits;
        void ensure(const ModelConfig& c) {
            if (static_cast<int>(x.size()) != c.n_embd) x.resize(c.n_embd);
            if (static_cast<int>(xb.size()) != c.n_embd) xb.resize(c.n_embd);
            if (static_cast<int>(xb2.size()) != c.q_dim) xb2.resize(c.q_dim);
            if (static_cast<int>(q.size()) != c.q_dim) q.resize(c.q_dim);
            if (static_cast<int>(att.size()) != c.max_seq_len) att.resize(c.max_seq_len);
            if (static_cast<int>(hb.size()) != c.n_ff) hb.resize(c.n_ff);
            if (static_cast<int>(hb2.size()) != c.n_ff) hb2.resize(c.n_ff);
            if (static_cast<int>(logits.size()) != c.n_vocab) logits.resize(c.n_vocab);
        }
    };

    mutable std::mutex kv_cache_mtx_;
    mutable KVCache cached_kv_;
    mutable std::vector<int> cached_tokens_;
    mutable std::vector<float> cached_logits_;
    mutable ForwardScratch scratch_;

    void matmul(float* out, const GGUFTensorInfo* w, const float* x, void* d_w = nullptr) const {
        const int64_t rows = w->ne1();
        const int64_t cols = w->ne0();
#ifdef BHRAMA_USE_CUDA
        if (d_w && bhrama_cuda::matmul_vec(d_w, static_cast<int>(w->type), rows, cols, w->row_bytes(), x, out)) {
            return;
        }
#else
        (void)d_w;
#endif
        pool.parallel_for(rows, [&](int64_t r0, int64_t r1) {
            for (int64_t r = r0; r < r1; ++r) {
                out[r] = vec_dot_row(w->row_ptr(r), w->type, x, cols);
            }
        });
    }

    static void rms_norm_f32(float* out, const float* x, const float* w_f32, int n, float eps) {
        float ss = 0.0f;
        for (int i = 0; i < n; ++i) ss += x[i] * x[i];
        ss = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
        for (int i = 0; i < n; ++i) out[i] = x[i] * ss * w_f32[i];
    }

    void apply_rope(float* vec, int n_heads, int pos) const {
        const int hd = cfg.head_dim;
        const int half = hd / 2;
        const float* cos_row = rope_cos.data() + static_cast<size_t>(pos) * half;
        const float* sin_row = rope_sin.data() + static_cast<size_t>(pos) * half;
        for (int h = 0; h < n_heads; ++h) {
            float* v = vec + h * hd;
            if (cfg.neox_rope) {
                for (int i = 0; i < half; ++i) {
                    float fcr = cos_row[i];
                    float fci = sin_row[i];
                    float v0 = v[i];
                    float v1 = v[i + half];
                    v[i]        = v0 * fcr - v1 * fci;
                    v[i + half] = v0 * fci + v1 * fcr;
                }
            } else {
                for (int i = 0; i < half; ++i) {
                    float fcr = cos_row[i];
                    float fci = sin_row[i];
                    float v0 = v[2 * i];
                    float v1 = v[2 * i + 1];
                    v[2 * i]     = v0 * fcr - v1 * fci;
                    v[2 * i + 1] = v0 * fci + v1 * fcr;
                }
            }
        }
    }

    static void add_bias_f32(float* dst, const std::vector<float>& b_f32, int n) {
        if (b_f32.empty()) return;
        for (int i = 0; i < n; ++i) dst[i] += b_f32[i];
    }

    void forward_into(int token, int pos, KVCache& cache, ForwardScratch& s) const {
        const int dim = cfg.n_embd;
        const int q_dim = cfg.q_dim;
        const int kv_dim = cfg.n_head_kv * cfg.head_dim;
        const int kv_mul = cfg.n_head / cfg.n_head_kv;

        s.ensure(cfg);
        float* x = s.x.data();
        float* xb = s.xb.data();
        float* xb2 = s.xb2.data();
        float* q = s.q.data();
        float* att = s.att.data();
        float* hb = s.hb.data();
        float* hb2 = s.hb2.data();

        dequantize_row(tok_embd->row_ptr(token), tok_embd->type, x, dim);

        for (int l = 0; l < cfg.n_layer; ++l) {
            const auto& lw = layers[l];
            rms_norm_f32(xb, x, lw.attn_norm_f32.data(), dim, cfg.rms_eps);

            float* k_dst = cache.k_ptr(l, pos);
            float* v_dst = cache.v_ptr(l, pos);
            matmul(q,     lw.wq, xb, lw.d_wq);
            matmul(k_dst, lw.wk, xb, lw.d_wk);
            matmul(v_dst, lw.wv, xb, lw.d_wv);
            add_bias_f32(q,     lw.bq_f32, q_dim);
            add_bias_f32(k_dst, lw.bk_f32, kv_dim);
            add_bias_f32(v_dst, lw.bv_f32, kv_dim);

            if (!lw.q_norm_f32.empty()) {
                for (int h = 0; h < cfg.n_head; ++h) {
                    float* qh = q + h * cfg.head_dim;
                    rms_norm_f32(qh, qh, lw.q_norm_f32.data(), cfg.head_dim, cfg.rms_eps);
                }
            }
            if (!lw.k_norm_f32.empty()) {
                for (int h = 0; h < cfg.n_head_kv; ++h) {
                    float* kh = k_dst + h * cfg.head_dim;
                    rms_norm_f32(kh, kh, lw.k_norm_f32.data(), cfg.head_dim, cfg.rms_eps);
                }
            }

            apply_rope(q,     cfg.n_head, pos);
            apply_rope(k_dst, cfg.n_head_kv, pos);

            std::fill(s.xb2.begin(), s.xb2.end(), 0.0f);
            const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
            for (int h = 0; h < cfg.n_head; ++h) {
                const float* qh = q + h * cfg.head_dim;
                int kv_h = h / kv_mul;
                float max_att = -std::numeric_limits<float>::infinity();
                for (int t = 0; t <= pos; ++t) {
                    const float* kh = cache.k_ptr(l, t) + kv_h * cfg.head_dim;
                    float score = 0.0f;
                    for (int i = 0; i < cfg.head_dim; ++i) score += qh[i] * kh[i];
                    score *= inv_sqrt_hd;
                    att[t] = score;
                    if (score > max_att) max_att = score;
                }
                float sum_exp = 0.0f;
                for (int t = 0; t <= pos; ++t) {
                    att[t] = std::exp(att[t] - max_att);
                    sum_exp += att[t];
                }
                float inv_sum = 1.0f / sum_exp;
                float* out_h = xb2 + h * cfg.head_dim;
                for (int t = 0; t <= pos; ++t) {
                    float a = att[t] * inv_sum;
                    const float* vh = cache.v_ptr(l, t) + kv_h * cfg.head_dim;
                    for (int i = 0; i < cfg.head_dim; ++i) out_h[i] += a * vh[i];
                }
            }

            matmul(xb, lw.wo, xb2, lw.d_wo);
            for (int i = 0; i < dim; ++i) x[i] += xb[i];

            rms_norm_f32(xb, x, lw.ffn_norm_f32.data(), dim, cfg.rms_eps);
            matmul(hb,  lw.w_gate, xb, lw.d_w_gate);
            matmul(hb2, lw.w_up,   xb, lw.d_w_up);
            for (int i = 0; i < cfg.n_ff; ++i) {
                float sv = hb[i] / (1.0f + std::exp(-hb[i])); // SiLU
                hb[i] = sv * hb2[i];
            }
            matmul(xb, lw.w_down, hb, lw.d_w_down);
            for (int i = 0; i < dim; ++i) x[i] += xb[i];
        }

        rms_norm_f32(x, x, output_norm_f32.data(), dim, cfg.rms_eps);
        matmul(s.logits.data(), output_weight, x, d_output_weight);
    }

    static int sample_token(
        std::vector<float>& logits,
        float temperature,
        int top_k,
        float top_p,
        float repeat_penalty,
        const std::vector<int>& recent_tokens,
        std::mt19937& rng
    ) {
        if (repeat_penalty > 1.0f && !recent_tokens.empty()) {
            size_t start = recent_tokens.size() > 64 ? recent_tokens.size() - 64 : 0;
            for (size_t i = start; i < recent_tokens.size(); ++i) {
                int id = recent_tokens[i];
                if (id >= 0 && id < static_cast<int>(logits.size())) {
                    if (logits[id] > 0.0f) logits[id] /= repeat_penalty;
                    else logits[id] *= repeat_penalty;
                }
            }
        }

        if (temperature <= 1e-5f) {
            return static_cast<int>(std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
        }

        const int n = static_cast<int>(logits.size());
        std::vector<std::pair<float, int>> candidates;
        candidates.reserve(n);
        for (int i = 0; i < n; ++i) {
            candidates.emplace_back(logits[i], i);
        }

        int k = (top_k > 0 && top_k < n) ? top_k : std::min(n, 40);
        std::partial_sort(
            candidates.begin(),
            candidates.begin() + k,
            candidates.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; }
        );
        candidates.resize(k);

        float max_l = candidates[0].first;
        float sum = 0.0f;
        for (auto& c : candidates) {
            c.first = std::exp((c.first - max_l) / temperature);
            sum += c.first;
        }
        for (auto& c : candidates) {
            c.first /= sum;
        }

        if (top_p > 0.0f && top_p < 1.0f) {
            float cum = 0.0f;
            size_t cut = candidates.size();
            for (size_t i = 0; i < candidates.size(); ++i) {
                cum += candidates[i].first;
                if (cum >= top_p) {
                    cut = i + 1;
                    break;
                }
            }
            candidates.resize(std::max<size_t>(1, cut));
        }

        float final_sum = 0.0f;
        for (const auto& c : candidates) final_sum += c.first;
        std::uniform_real_distribution<float> dist(0.0f, final_sum);
        float r = dist(rng);
        float cdf = 0.0f;
        for (const auto& c : candidates) {
            cdf += c.first;
            if (cdf >= r) return c.second;
        }
        return candidates.back().second;
    }

    void generate(
        const std::string& prompt,
        int max_tokens,
        float temperature,
        const std::function<bool(const std::string&)>& on_token,
        int top_k = 40,
        float top_p = 0.9f,
        float repeat_penalty = 1.1f
    ) const {
        std::vector<int> prompt_tokens = tokenizer.encode(prompt, true);
        if (prompt_tokens.empty()) prompt_tokens.push_back(tokenizer.bos_id);

        std::lock_guard<std::mutex> kv_lock(kv_cache_mtx_);
        cached_kv_.init(cfg);
        scratch_.ensure(cfg);

        std::mt19937 rng(static_cast<unsigned int>(
            std::chrono::high_resolution_clock::now().time_since_epoch().count()
        ));

        // Reuse KV-cache for matching prompt prefix across multi-turn chats
        const size_t max_prompt = std::min(prompt_tokens.size(), static_cast<size_t>(std::max(1, cfg.max_seq_len - 1)));
        size_t prefix_len = 0;
        if (!cached_logits_.empty()) {
            const size_t limit = std::min(cached_tokens_.size(), max_prompt);
            while (prefix_len < limit && cached_tokens_[prefix_len] == prompt_tokens[prefix_len]) {
                ++prefix_len;
            }
            // Need at least 1 uncached token or exact match with cached_logits_
            if (prefix_len > 0 && prefix_len < max_prompt) {
                // Keep all prefix_len KV entries; evaluate from prefix_len
            } else if (prefix_len == max_prompt && prefix_len > 0) {
                scratch_.logits = cached_logits_;
            }
        }

        int pos = static_cast<int>(prefix_len);
        std::vector<int> history(prompt_tokens.begin(), prompt_tokens.begin() + max_prompt);
        for (size_t i = prefix_len; i < max_prompt; ++i) {
            forward_into(prompt_tokens[i], pos, cached_kv_, scratch_);
            ++pos;
        }
        cached_tokens_ = history;
        cached_logits_ = scratch_.logits;

        for (int step = 0; step < max_tokens && pos < cfg.max_seq_len; ++step) {
            int next_tok = sample_token(scratch_.logits, temperature, top_k, top_p, repeat_penalty, history, rng);
            if (next_tok == tokenizer.eos_id) break;
            std::string piece = tokenizer.decode(next_tok);
            if (!on_token(piece)) break;
            history.push_back(next_tok);
            forward_into(next_tok, pos, cached_kv_, scratch_);
            ++pos;
        }
    }
};

// ---------------------------------------------------------------------------
// OpenAI-Compatible HTTP/1.1 Server (WinSock2)
// ---------------------------------------------------------------------------
static std::string build_prompt_from_messages(const json::Value* messages, const std::string& arch) {
    if (!messages || messages->type != json::Value::Array) return "";
    std::ostringstream oss;
    bool use_chatml = (arch == "qwen2" || arch == "qwen3" || arch == "qwen2moe" || arch == "qwen3moe");
    for (const auto& m : messages->arr_val) {
        const auto* r = m.get("role");
        const auto* c = m.get("content");
        std::string role = r ? r->as_string("user") : "user";
        std::string content = c ? c->as_string("") : "";
        if (use_chatml) {
            oss << "<|im_start|>" << role << "\n" << content << "<|im_end|>\n";
        } else {
            oss << "<|" << role << "|>\n" << content << "\n";
        }
    }
    oss << (use_chatml ? "<|im_start|>assistant\n" : "<|assistant|>\n");
    return oss.str();
}

static bool send_all(SOCKET s, const char* data, int len) {
    int sent = 0;
    while (sent < len) {
        int n = ::send(s, data + sent, len - sent, 0);
        if (n <= 0) return false;
        sent += n;
    }
    return true;
}

static bool send_str(SOCKET s, const std::string& str) {
    return send_all(s, str.data(), static_cast<int>(str.size()));
}

static void send_http_json(SOCKET s, int status, const std::string& status_text, const std::string& body) {
    std::ostringstream hdr;
    hdr << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    send_str(s, hdr.str());
}

static void handle_client(SOCKET client, const TransformerEngine& engine, const std::string& alias, std::mutex& infer_mtx) {
    std::string raw;
    char buf[4096];
    size_t content_length = 0;
    size_t header_end = std::string::npos;

    while (true) {
        int n = ::recv(client, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, n);
        if (header_end == std::string::npos) {
            header_end = raw.find("\r\n\r\n");
            if (header_end != std::string::npos) {
                std::string hdrs = raw.substr(0, header_end);
                std::string low = hdrs;
                std::transform(low.begin(), low.end(), low.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                size_t cl = low.find("content-length:");
                if (cl != std::string::npos) {
                    content_length = static_cast<size_t>(std::strtoull(low.c_str() + cl + 15, nullptr, 10));
                }
            }
        }
        if (header_end != std::string::npos && raw.size() >= header_end + 4 + content_length) {
            break;
        }
    }

    if (header_end == std::string::npos) {
        ::closesocket(client);
        return;
    }

    std::string first_line = raw.substr(0, raw.find("\r\n"));
    std::istringstream fl(first_line);
    std::string method, path;
    fl >> method >> path;
    std::string body = raw.substr(header_end + 4, content_length);

    if (method == "GET" && (path == "/health" || path == "/v1/health")) {
        send_http_json(client, 200, "OK", "{\"status\":\"ok\",\"engine\":\"" + json::escape(ENGINE_VERSION) + "\"}");
        ::closesocket(client);
        return;
    }

    if (method == "GET" && path == "/v1/models") {
        std::string resp = "{\"object\":\"list\",\"data\":[{\"id\":\"" + json::escape(alias) + "\",\"object\":\"model\",\"owned_by\":\"bhrama-engine\"}]}";
        send_http_json(client, 200, "OK", resp);
        ::closesocket(client);
        return;
    }

    if (method == "POST" && path == "/v1/chat/completions") {
        json::Value req;
        json::Parser parser(body);
        if (!parser.parse(req)) {
            send_http_json(client, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON payload\"}}");
            ::closesocket(client);
            return;
        }

        const auto* msgs = req.get("messages");
        std::string prompt = build_prompt_from_messages(msgs, engine.cfg.arch);
        if (prompt.empty()) {
            if (const auto* p = req.get("prompt")) prompt = p->as_string("");
        }
        int max_tokens = static_cast<int>(req.get("max_tokens") ? req.get("max_tokens")->as_number(256) : 256);
        if (max_tokens <= 0) max_tokens = 256;
        float temp = static_cast<float>(req.get("temperature") ? req.get("temperature")->as_number(0.7) : 0.7);
        int top_k = static_cast<int>(req.get("top_k") ? req.get("top_k")->as_number(40) : 40);
        float top_p = static_cast<float>(req.get("top_p") ? req.get("top_p")->as_number(0.9) : 0.9);
        float repeat_penalty = static_cast<float>(req.get("repeat_penalty") ? req.get("repeat_penalty")->as_number(1.1) : 1.1);
        bool stream = req.get("stream") ? req.get("stream")->as_bool(false) : false;

        std::lock_guard<std::mutex> lock(infer_mtx);

        if (stream) {
            std::string sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Connection: close\r\n\r\n";
            if (!send_str(client, sse_hdr)) {
                ::closesocket(client);
                return;
            }
            engine.generate(prompt, max_tokens, temp, [&](const std::string& delta) -> bool {
                std::string chunk = "data: {\"id\":\"bhrama-1\",\"object\":\"chat.completion.chunk\",\"model\":\"" +
                    json::escape(alias) + "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" +
                    json::escape(delta) + "\"},\"finish_reason\":null}]}\n\n";
                return send_str(client, chunk);
            }, top_k, top_p, repeat_penalty);
            send_str(client, "data: {\"id\":\"bhrama-1\",\"object\":\"chat.completion.chunk\",\"model\":\"" +
                json::escape(alias) + "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n");
            send_str(client, "data: [DONE]\n\n");
        } else {
            std::string full;
            engine.generate(prompt, max_tokens, temp, [&](const std::string& delta) -> bool {
                full += delta;
                return true;
            }, top_k, top_p, repeat_penalty);
            std::string resp = "{\"id\":\"bhrama-1\",\"object\":\"chat.completion\",\"model\":\"" +
                json::escape(alias) + "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" +
                json::escape(full) + "\"},\"finish_reason\":\"stop\"}]}";
            send_http_json(client, 200, "OK", resp);
        }
        ::closesocket(client);
        return;
    }

    send_http_json(client, 404, "Not Found", "{\"error\":{\"message\":\"Not found\"}}");
    ::closesocket(client);
}

static int run_server(const TransformerEngine& engine, const std::string& host, int port, const std::string& alias) {
#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::cerr << "[BhramaEngine] WSAStartup failed\n";
        return 1;
    }
    SOCKET srv = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (srv == INVALID_SOCKET) {
        std::cerr << "[BhramaEngine] socket() failed\n";
        WSACleanup();
        return 1;
    }
    int yes = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    inet_pton(AF_INET, host.c_str(), &addr.sin_addr);

    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == SOCKET_ERROR) {
        std::cerr << "[BhramaEngine] bind() failed on " << host << ":" << port << "\n";
        ::closesocket(srv);
        WSACleanup();
        return 1;
    }
    if (::listen(srv, 16) == SOCKET_ERROR) {
        std::cerr << "[BhramaEngine] listen() failed\n";
        ::closesocket(srv);
        WSACleanup();
        return 1;
    }

    std::cout << "[BhramaEngine] Listening on http://" << host << ":" << port
              << " (arch=" << engine.cfg.arch << ", layers=" << engine.cfg.n_layer
              << ", gpu_layers=" << engine.gpu_layers_offloaded << "/" << engine.cfg.n_layer
              << ", mode=" << engine.load_mode << "->" << engine.resolved_mode
              << (engine.cache_loaded_from_ssd ? ", ssd_cache=hit" : (engine.ssd_cache_dir.empty() ? "" : ", ssd_cache=created"))
              << (engine.gpu_name.empty() ? "" : ", gpu=" + engine.gpu_name)
              << ", embd=" << engine.cfg.n_embd << ", ctx=" << engine.cfg.max_seq_len << ")\n" << std::flush;

    std::mutex infer_mtx;
    while (true) {
        SOCKET cli = ::accept(srv, nullptr, nullptr);
        if (cli == INVALID_SOCKET) break;
        std::thread([cli, &engine, &alias, &infer_mtx]() {
            handle_client(cli, engine, alias, infer_mtx);
        }).detach();
    }
    ::closesocket(srv);
    WSACleanup();
    return 0;
#else
    std::cerr << "[BhramaEngine] HTTP server currently requires Windows WinSock2\n";
    return 1;
#endif
}

} // namespace bhrama

// ---------------------------------------------------------------------------
// Entry Point (llama-server compatible CLI)
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    std::string model_path;
    std::string alias = "local-model";
    std::string host = "127.0.0.1";
    std::string cli_prompt;
    int port = 8080;
    int threads = 4;
    int ctx_size = 2048;
    int max_tokens = 128;
    int ngl = -1;
    std::string load_mode = "auto";
    std::string ssd_cache_dir;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&](std::string& dst) {
            if (i + 1 < argc) dst = argv[++i];
        };
        auto next_int = [&](int& dst) {
            if (i + 1 < argc) dst = std::atoi(argv[++i]);
        };
        if (arg == "--version" || arg == "-v") {
            std::cout << bhrama::ENGINE_VERSION << "\n";
            return 0;
        } else if (arg == "-m" || arg == "--model") {
            next(model_path);
        } else if (arg == "--alias") {
            next(alias);
        } else if (arg == "--host") {
            next(host);
        } else if (arg == "--port") {
            next_int(port);
        } else if (arg == "-t" || arg == "--threads") {
            next_int(threads);
        } else if (arg == "-c" || arg == "--ctx-size") {
            next_int(ctx_size);
        } else if (arg == "-n" || arg == "--n-predict") {
            next_int(max_tokens);
        } else if (arg == "-p" || arg == "--prompt") {
            next(cli_prompt);
        } else if (arg == "-ngl" || arg == "--n-gpu-layers") {
            next_int(ngl);
        } else if (arg == "--load-mode") {
            next(load_mode);
        } else if (arg == "--ssd-cache-dir") {
            next(ssd_cache_dir);
        } else if (arg == "--no-webui") {
            // accepted for BrahmaDesk CLI compatibility
        }
    }

    if (model_path.empty()) {
        std::cerr << "Usage: BhramaEngine.exe -m <model.gguf> [--host 127.0.0.1] [--port 8080] [-c 2048] [-t 4] [-ngl -1] [--load-mode auto|cpu|cpu+ram|hybrid|cpu+gpu|cpu+ram+gpu|cpu+ram+ssd+gpu|gpu] [--ssd-cache-dir <dir>] [-p \"prompt\"]\n";
        return 1;
    }

    bhrama::TransformerEngine engine;
    std::string err;
    if (!engine.load(model_path, ctx_size, threads, err, ngl, load_mode, ssd_cache_dir)) {
        std::cerr << "[BhramaEngine] ERROR: " << err << "\n";
        return 1;
    }

    if (!cli_prompt.empty()) {
        engine.generate(cli_prompt, max_tokens, 0.0f, [](const std::string& tok) {
            std::cout << tok << std::flush;
            return true;
        });
        std::cout << "\n";
        return 0;
    }

    return bhrama::run_server(engine, host, port, alias);
}

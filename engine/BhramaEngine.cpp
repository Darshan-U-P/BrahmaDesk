// BhramaEngine.cpp — Native C++20 GGUF Inference Engine & OpenAI-Compatible Server for Brahma Desk
// Implements:
//   - GGUF v2/v3 binary parser (memory-mapped on Windows)
//   - Dequantization & dot-product kernels: F32, F16, Q8_0, Q4_0, Q4_K, Q6_K
//   - Dense decoder-only Transformer (Llama / Qwen2 / Mistral style: RMSNorm, RoPE, GQA, SwiGLU, KV-cache)
//   - GGUF vocab tokenizer (BPE merges & SentencePiece score fallback + byte tokens)
//   - BrahmaDesk / native CLI (--version, -m, --host, --port, -c, -t, -ngl, --no-webui, etc.)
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
#include "core/weights/flash_weight_cuda.hpp"
#endif

#include "core/kv_cache/kv_cache_storage.hpp"
#include "core/latency.hpp"
#include "core/weights/gguf.hpp"
#include "core/weights/projection_cache.hpp"
#include <memory>
#include <charconv>
#include "storage/bhrama_flash_kv/flash_kv.hpp"
#include "core/architecture/architecture_detector.hpp"
#include "core/architecture/architecture_validator.hpp"
#include "core/architecture/model_compatibility.hpp"
#include "core/moe/moe_router.hpp"
#include "core/moe/moe_dispatcher.hpp"
#include "core/moe/moe_expert_cache.hpp"
#include "core/agent/chat_template.hpp"
#include "core/agent/tool_calling.hpp"

namespace bhrama {

#ifdef BHRAMA_USE_CUDA
static constexpr const char* ENGINE_VERSION = "BhramaEngine v2.6.5-dev (native-cpp20+avx2+cuda+profiling)";
#else
static constexpr const char* ENGINE_VERSION = "BhramaEngine v2.6.5-dev (native-cpp20+avx2+profiling)";
#endif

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

static architecture::MetadataMap architecture_metadata_view(const GGUFFile& gguf) {
    architecture::MetadataMap result;
    result.reserve(gguf.metadata.size());
    for (const auto& [key, value] : gguf.metadata) {
        using architecture::MetadataValue;
        switch (value.type) {
            case GGUFMetaType::UINT8: case GGUFMetaType::UINT16: case GGUFMetaType::UINT32: case GGUFMetaType::UINT64:
                result.emplace(key, MetadataValue{static_cast<int64_t>(value.u64)}); break;
            case GGUFMetaType::INT8: case GGUFMetaType::INT16: case GGUFMetaType::INT32: case GGUFMetaType::INT64:
                result.emplace(key, MetadataValue{value.i64}); break;
            case GGUFMetaType::FLOAT32: case GGUFMetaType::FLOAT64:
                result.emplace(key, MetadataValue{value.f64}); break;
            case GGUFMetaType::BOOL:
                result.emplace(key, MetadataValue{value.b}); break;
            case GGUFMetaType::STRING:
                result.emplace(key, MetadataValue{value.str}); break;
            case GGUFMetaType::ARRAY:
                break;
        }
    }
    return result;
}

static std::vector<architecture::TensorDescriptor> architecture_tensor_view(const GGUFFile& gguf) {
    std::vector<architecture::TensorDescriptor> result;
    result.reserve(gguf.tensors.size());
    for (const auto& [name, tensor] : gguf.tensors) {
        architecture::TensorDescriptor descriptor;
        descriptor.name = name;
        descriptor.type = static_cast<int32_t>(tensor.type);
        descriptor.dimensions.reserve(tensor.n_dims);
        for (uint32_t i = 0; i < tensor.n_dims; ++i) descriptor.dimensions.push_back(tensor.dims[i]);
        result.push_back(std::move(descriptor));
    }
    return result;
}

// ---------------------------------------------------------------------------
// Tokenizer (GGUF vocab + BPE merges / SentencePiece score greedy fallback)
// ---------------------------------------------------------------------------
struct Tokenizer {
    std::vector<std::string> vocab;
    std::vector<float> scores;
    std::unordered_map<std::string, int> token_to_id;
    std::unordered_map<std::string, int> merge_rank;
    std::vector<std::string> special_tokens;
    int bos_id = 1;
    int eos_id = 2;
    bool is_gpt2_bpe = false;

    void init(const GGUFFile& gguf) {
        special_tokens.clear();
        std::vector<int32_t> ttypes;
        if (const auto* m = gguf.meta("tokenizer.ggml.token_type")) {
            ttypes = m->i32_arr;
        }
        if (const auto* m = gguf.meta("tokenizer.ggml.tokens")) {
            vocab = m->str_arr;
            for (size_t i = 0; i < vocab.size(); ++i) {
                token_to_id[vocab[i]] = static_cast<int>(i);
                const int32_t tt = (i < ttypes.size()) ? ttypes[i] : 1;
                if (tt == 3 || tt == 4 ||
                    (vocab[i].size() >= 5 && vocab[i].rfind("<|", 0) == 0 && vocab[i].compare(vocab[i].size() - 2, 2, "|>") == 0) ||
                    vocab[i] == "<think>" || vocab[i] == "</think>" ||
                    vocab[i] == "<tool_call>" || vocab[i] == "</tool_call>" ||
                    vocab[i] == "<tools>" || vocab[i] == "</tools>" ||
                    vocab[i] == "<tool_response>" || vocab[i] == "</tool_response>") {
                    special_tokens.push_back(vocab[i]);
                }
            }
            // Match longest special token first
            std::sort(special_tokens.begin(), special_tokens.end(),
                      [](const std::string& a, const std::string& b) {
                          return a.size() != b.size() ? a.size() > b.size() : a < b;
                      });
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

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) {
            out += static_cast<char>(cp);
        } else if (cp < 0x800) {
            out += static_cast<char>(0xC0 | (cp >> 6));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += static_cast<char>(0xE0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }

    static const std::array<uint32_t, 256>& gpt2_b2u_table() {
        static const std::array<uint32_t, 256> tbl = []() {
            std::array<uint32_t, 256> t{};
            std::array<bool, 256> direct{};
            for (int b = 33; b <= 126; ++b) direct[b] = true;
            for (int b = 161; b <= 172; ++b) direct[b] = true;
            for (int b = 174; b <= 255; ++b) direct[b] = true;
            uint32_t extra = 256;
            for (int b = 0; b < 256; ++b) {
                t[b] = direct[b] ? static_cast<uint32_t>(b) : extra++;
            }
            return t;
        }();
        return tbl;
    }

    static std::string gpt2_encode_bytes(const std::string& text) {
        const auto& tbl = gpt2_b2u_table();
        std::string out;
        out.reserve(text.size() * 2);
        for (unsigned char c : text) {
            append_utf8(out, tbl[c]);
        }
        return out;
    }

    static std::string decode_token_text(const std::string& tok, bool gpt2) {
        if (tok.size() == 6 && tok.compare(0, 3, "<0x") == 0 && tok[5] == '>') {
            char* endp = nullptr;
            unsigned long val = std::strtoul(tok.c_str() + 3, &endp, 16);
            if (endp == tok.c_str() + 5) {
                return std::string(1, static_cast<char>(val));
            }
        }
        static const std::unordered_map<uint32_t, unsigned char> u2b = []() {
            std::unordered_map<uint32_t, unsigned char> m;
            const auto& tbl = gpt2_b2u_table();
            for (int b = 0; b < 256; ++b) m[tbl[b]] = static_cast<unsigned char>(b);
            return m;
        }();
        std::string out;
        out.reserve(tok.size());
        for (size_t i = 0; i < tok.size();) {
            if (!gpt2 && i + 2 < tok.size() &&
                static_cast<unsigned char>(tok[i]) == 0xE2 &&
                static_cast<unsigned char>(tok[i + 1]) == 0x96 &&
                static_cast<unsigned char>(tok[i + 2]) == 0x81) {
                out += ' ';
                i += 3;
                continue;
            }
            if (gpt2) {
                unsigned char c0 = static_cast<unsigned char>(tok[i]);
                uint32_t cp = c0;
                size_t len = 1;
                if ((c0 & 0xE0) == 0xC0 && i + 1 < tok.size()) {
                    cp = ((c0 & 0x1F) << 6) | (static_cast<unsigned char>(tok[i + 1]) & 0x3F);
                    len = 2;
                } else if ((c0 & 0xF0) == 0xE0 && i + 2 < tok.size()) {
                    cp = ((c0 & 0x0F) << 12) | ((static_cast<unsigned char>(tok[i + 1]) & 0x3F) << 6) |
                         (static_cast<unsigned char>(tok[i + 2]) & 0x3F);
                    len = 3;
                } else if ((c0 & 0xF8) == 0xF0 && i + 3 < tok.size()) {
                    cp = ((c0 & 0x07) << 18) | ((static_cast<unsigned char>(tok[i + 1]) & 0x3F) << 12) |
                         ((static_cast<unsigned char>(tok[i + 2]) & 0x3F) << 6) |
                         (static_cast<unsigned char>(tok[i + 3]) & 0x3F);
                    len = 4;
                }
                auto it = u2b.find(cp);
                if (it != u2b.end()) {
                    out += static_cast<char>(it->second);
                    i += len;
                    continue;
                }
            }
            out += tok[i++];
        }
        return out;
    }

    std::vector<int> encode(const std::string& text, bool add_bos) const {
        std::vector<int> ids;
        if (add_bos && bos_id >= 0 && bos_id < static_cast<int>(vocab.size()) && !is_gpt2_bpe) {
            ids.push_back(bos_id);
        }
        if (text.empty() || vocab.empty()) return ids;

        size_t pos = 0;
        while (pos < text.size()) {
            size_t best_pos = std::string::npos;
            size_t best_len = 0;
            int best_id = -1;
            for (const auto& sp : special_tokens) {
                size_t found = text.find(sp, pos);
                if (found != std::string::npos &&
                    (best_pos == std::string::npos || found < best_pos ||
                     (found == best_pos && sp.size() > best_len))) {
                    auto sit = token_to_id.find(sp);
                    if (sit != token_to_id.end()) {
                        best_pos = found;
                        best_len = sp.size();
                        best_id = sit->second;
                    }
                }
            }
            if (best_pos != std::string::npos) {
                if (best_pos > pos) {
                    auto sub = encode_segment(text.substr(pos, best_pos - pos));
                    ids.insert(ids.end(), sub.begin(), sub.end());
                }
                ids.push_back(best_id);
                pos = best_pos + best_len;
                continue;
            }
            auto sub = encode_segment(text.substr(pos));
            ids.insert(ids.end(), sub.begin(), sub.end());
            break;
        }
        return ids;
    }

    static bool is_cp_letter(uint32_t cp) noexcept {
        if (cp < 0x80) return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
        return cp >= 0xC0 && cp != 0xD7 && cp != 0xF7;
    }
    static bool is_cp_number(uint32_t cp) noexcept {
        return cp >= '0' && cp <= '9';
    }
    static bool is_cp_space(uint32_t cp) noexcept {
        return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' || cp == 0xA0;
    }
    static uint32_t next_cp(const std::string& s, size_t i, size_t& len) noexcept {
        unsigned char c0 = static_cast<unsigned char>(s[i]);
        if (c0 < 0x80) { len = 1; return c0; }
        if ((c0 & 0xE0) == 0xC0 && i + 1 < s.size()) {
            len = 2;
            return ((c0 & 0x1F) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
        }
        if ((c0 & 0xF0) == 0xE0 && i + 2 < s.size()) {
            len = 3;
            return ((c0 & 0x0F) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
                   (static_cast<unsigned char>(s[i + 2]) & 0x3F);
        }
        if ((c0 & 0xF8) == 0xF0 && i + 3 < s.size()) {
            len = 4;
            return ((c0 & 0x07) << 18) | ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) |
                   ((static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) |
                   (static_cast<unsigned char>(s[i + 3]) & 0x3F);
        }
        len = 1;
        return c0;
    }

    std::vector<int> encode_segment(const std::string& text) const {
        std::vector<int> ids;
        if (text.empty() || vocab.empty()) return ids;

        if (is_gpt2_bpe) {
            // Exact Qwen2/GPT-2 regex pre-tokenization:
            // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
            size_t i = 0;
            while (i < text.size()) {
                size_t start = i;
                // 1. Contractions (?i:'s|'t|'re|'ve|'m|'ll|'d)
                if (text[i] == '\'' && i + 1 < text.size()) {
                    auto eq_ci = [](char a, char b) {
                        return (a >= 'A' && a <= 'Z' ? a + 32 : a) == b;
                    };
                    char c1 = text[i + 1];
                    if (eq_ci(c1, 's') || eq_ci(c1, 't') || eq_ci(c1, 'm') || eq_ci(c1, 'd')) {
                        auto sub = encode_bpe_piece(text.substr(i, 2));
                        ids.insert(ids.end(), sub.begin(), sub.end());
                        i += 2;
                        continue;
                    }
                    if (i + 2 < text.size()) {
                        char c2 = text[i + 2];
                        if ((eq_ci(c1, 'r') && eq_ci(c2, 'e')) ||
                            (eq_ci(c1, 'v') && eq_ci(c2, 'e')) ||
                            (eq_ci(c1, 'l') && eq_ci(c2, 'l'))) {
                            auto sub = encode_bpe_piece(text.substr(i, 3));
                            ids.insert(ids.end(), sub.begin(), sub.end());
                            i += 3;
                            continue;
                        }
                    }
                }

                size_t len0 = 0;
                uint32_t cp0 = next_cp(text, i, len0);
                // 2. [^\r\n\p{L}\p{N}]?\p{L}+
                if (is_cp_letter(cp0)) {
                    i += len0;
                    while (i < text.size()) {
                        size_t l = 0;
                        uint32_t cp = next_cp(text, i, l);
                        if (!is_cp_letter(cp)) break;
                        i += l;
                    }
                } else if (cp0 != '\r' && cp0 != '\n' && !is_cp_number(cp0) && i + len0 < text.size()) {
                    size_t len1 = 0;
                    uint32_t cp1 = next_cp(text, i + len0, len1);
                    if (is_cp_letter(cp1)) {
                        i += len0 + len1;
                        while (i < text.size()) {
                            size_t l = 0;
                            uint32_t cp = next_cp(text, i, l);
                            if (!is_cp_letter(cp)) break;
                            i += l;
                        }
                    } else if (cp0 == ' ' && !is_cp_space(cp1) && !is_cp_number(cp1)) {
                        // 4. ' ' + [^\s\p{L}\p{N}]+[\r\n]*
                        i += len0;
                        while (i < text.size()) {
                            size_t l = 0;
                            uint32_t cp = next_cp(text, i, l);
                            if (is_cp_space(cp) || is_cp_letter(cp) || is_cp_number(cp)) break;
                            i += l;
                        }
                        while (i < text.size() && (text[i] == '\r' || text[i] == '\n')) ++i;
                    } else if (!is_cp_space(cp0)) {
                        // 4b. [^\s\p{L}\p{N}]+[\r\n]*
                        i += len0;
                        while (i < text.size()) {
                            size_t l = 0;
                            uint32_t cp = next_cp(text, i, l);
                            if (is_cp_space(cp) || is_cp_letter(cp) || is_cp_number(cp)) break;
                            i += l;
                        }
                        while (i < text.size() && (text[i] == '\r' || text[i] == '\n')) ++i;
                    } else {
                        // 5 & 6. \s*[\r\n]+ | \s+(?!\S) | \s+
                        size_t j = i;
                        size_t last_nl_end = std::string::npos;
                        while (j < text.size()) {
                            size_t l = 0;
                            uint32_t cp = next_cp(text, j, l);
                            if (!is_cp_space(cp)) break;
                            j += l;
                            if (cp == '\r' || cp == '\n') last_nl_end = j;
                        }
                        if (last_nl_end != std::string::npos) {
                            i = last_nl_end;
                        } else if (j < text.size() && j > i + len0) {
                            // Leave trailing whitespace char before non-space for next match
                            size_t prev = i;
                            size_t k = i;
                            while (k < j) {
                                size_t l = 0;
                                next_cp(text, k, l);
                                if (k + l == j) break;
                                k += l;
                                prev = k;
                            }
                            i = prev;
                        } else {
                            i = j;
                        }
                    }
                } else if (is_cp_number(cp0)) {
                    // 3. \p{N}
                    i += len0;
                } else if (!is_cp_space(cp0)) {
                    // 4c. single trailing non-space non-letter non-digit at EOF
                    i += len0;
                } else {
                    // 5 & 6. \s*[\r\n]+ | \s+
                    size_t j = i;
                    size_t last_nl_end = std::string::npos;
                    while (j < text.size()) {
                        size_t l = 0;
                        uint32_t cp = next_cp(text, j, l);
                        if (!is_cp_space(cp)) break;
                        j += l;
                        if (cp == '\r' || cp == '\n') last_nl_end = j;
                    }
                    i = (last_nl_end != std::string::npos) ? last_nl_end : j;
                }

                auto sub = encode_bpe_piece(text.substr(start, i - start));
                ids.insert(ids.end(), sub.begin(), sub.end());
            }
            return ids;
        }
        return encode_bpe_piece(text);
    }

    std::vector<int> encode_bpe_piece(const std::string& text) const {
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
    std::string metadata_prefix = "llama";
    architecture::ModelArchitecture architecture = architecture::ModelArchitecture::Unknown;
    std::string chat_template = "generic";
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
    bool is_moe = false;
    int n_expert = 0;
    int n_expert_used = 0;
    int n_ff_exp = 0;
    int n_ff_shexp = 0;
    bool norm_topk_prob = true;
};

enum class AttentionExecutionMode : uint8_t { CPU, CUDA, AUTO };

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

    // MoE tensors (3D packed or per-expert 2D) and optional shared expert
    const GGUFTensorInfo* ffn_gate_inp = nullptr;
    const GGUFTensorInfo* ffn_gate_inp_b = nullptr;
    const GGUFTensorInfo* ffn_gate_exps = nullptr;
    const GGUFTensorInfo* ffn_up_exps = nullptr;
    const GGUFTensorInfo* ffn_down_exps = nullptr;
    std::vector<const GGUFTensorInfo*> ffn_gate_e;
    std::vector<const GGUFTensorInfo*> ffn_up_e;
    std::vector<const GGUFTensorInfo*> ffn_down_e;
    const GGUFTensorInfo* ffn_gate_shexp = nullptr;
    const GGUFTensorInfo* ffn_up_shexp = nullptr;
    const GGUFTensorInfo* ffn_down_shexp = nullptr;
    const GGUFTensorInfo* ffn_gate_inp_shexp = nullptr;

    // Pre-dequantized F32 caches for zero-overhead per-token norm/bias
    std::vector<float> attn_norm_f32;
    std::vector<float> ffn_norm_f32;
    std::vector<float> q_norm_f32;
    std::vector<float> k_norm_f32;
    std::vector<float> bq_f32;
    std::vector<float> bk_f32;
    std::vector<float> bv_f32;
    std::vector<float> ffn_gate_inp_f32;
    std::vector<float> ffn_gate_inp_b_f32;
    std::vector<float> ffn_gate_inp_shexp_f32;

    // Optional GPU-resident copies (VRAM)
    void* d_wq = nullptr;
    void* d_wk = nullptr;
    void* d_wv = nullptr;
    void* d_wo = nullptr;
    void* d_w_gate = nullptr;
    void* d_w_up = nullptr;
    void* d_w_down = nullptr;
    void* d_ffn_gate_shexp = nullptr;
    void* d_ffn_up_shexp = nullptr;
    void* d_ffn_down_shexp = nullptr;
    void* d_ffn_gate_inp = nullptr;
    void* d_ffn_gate_inp_b = nullptr;
    void* d_attn_norm = nullptr;
    void* d_ffn_norm = nullptr;
    void* d_q_norm = nullptr;
    void* d_k_norm = nullptr;
    void* d_bq = nullptr;
    void* d_bk = nullptr;
    void* d_bv = nullptr;
};

class PersistentThreadPool {
public:
    // Only the submitting thread touches these counters.
    bool measure_decode = false;
    double notify_ms = 0, join_ms = 0;
    explicit PersistentThreadPool(int n_threads) { resize(n_threads); }
    ~PersistentThreadPool() { stop(); }

    void stop() {
        if (workers_.empty()) return;
        stop_.store(true, std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_release);
        gen_.notify_all();
        for (auto& t : workers_) if (t.joinable()) t.join();
        workers_.clear();
    }

    void resize(int n) {
        stop();
        stop_.store(false, std::memory_order_relaxed);
        gen_.store(0, std::memory_order_relaxed);
        remaining_.store(0, std::memory_order_relaxed);
        fn_ = nullptr;
        n = std::max(1, n);
#ifdef BHRAMA_CPU_DIAGNOSTICS
        diag_workers_.assign(static_cast<size_t>(n), WorkerStats{});
        diag_expected_threads_ = n;
        diag_dispatches_ = diag_inline_calls_ = 0;
        diag_dispatch_wall_ns_ = diag_caller_work_ns_ = diag_sync_wait_ns_ = 0;
        diag_active_.store(0, std::memory_order_relaxed);
        diag_max_active_.store(0, std::memory_order_relaxed);
        diag_epoch_.fetch_add(1, std::memory_order_relaxed);
#endif
        if (n <= 1) return;
        workers_.reserve(n - 1);
        for (int i = 1; i < n; ++i) {
            workers_.emplace_back([this, i, n]() { worker_loop(i, n); });
        }
    }

    int size() const { return static_cast<int>(workers_.size()) + 1; }

#ifdef BHRAMA_CPU_DIAGNOSTICS
    struct WorkerStats {
        int captured_threads = 0;
        uint64_t tasks = 0;
        uint64_t work_ns = 0;
        uint64_t idle_ns = 0;
        uint64_t idle_spins = 0;
        uint64_t idle_sleeps = 0;
        uint64_t invalid_partitions = 0;
    };

    void reset_diagnostics() {
        diag_dispatches_ = diag_inline_calls_ = 0;
        diag_dispatch_wall_ns_ = diag_caller_work_ns_ = diag_sync_wait_ns_ = 0;
        diag_active_.store(0, std::memory_order_relaxed);
        diag_max_active_.store(0, std::memory_order_relaxed);
        for (auto& w : diag_workers_) {
            const int captured_threads = w.captured_threads;
            w = WorkerStats{};
            w.captured_threads = captured_threads;
        }
        diag_epoch_.fetch_add(1, std::memory_order_release);
    }

    uint64_t diagnostic_dispatches() const { return diag_dispatches_; }
    uint64_t diagnostic_inline_calls() const { return diag_inline_calls_; }
    uint64_t diagnostic_dispatch_wall_ns() const { return diag_dispatch_wall_ns_; }
    uint64_t diagnostic_caller_work_ns() const { return diag_caller_work_ns_; }
    uint64_t diagnostic_sync_wait_ns() const { return diag_sync_wait_ns_; }
    int diagnostic_max_active() const { return diag_max_active_.load(std::memory_order_relaxed); }
    int diagnostic_expected_threads() const { return diag_expected_threads_; }
    const std::vector<WorkerStats>& diagnostic_workers() const { return diag_workers_; }
#endif

    void parallel_for(int64_t total, const std::function<void(int64_t, int64_t)>& fn) {
        const int nt = size();
        if (nt <= 1 || total < 64) {
#ifdef BHRAMA_CPU_DIAGNOSTICS
            ++diag_inline_calls_;
#endif
            fn(0, total);
            return;
        }
#ifdef BHRAMA_CPU_DIAGNOSTICS
        const auto dispatch_start = std::chrono::steady_clock::now();
        ++diag_dispatches_;
#endif
        using DecodeClock = std::chrono::steady_clock;
        auto stamp = measure_decode ? DecodeClock::now() : DecodeClock::time_point{};
        fn_ = &fn;
        total_ = total;
        remaining_.store(nt - 1, std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_release);
        gen_.notify_all();

        // Worker 0 (calling thread) executes slice 0
        if (measure_decode) notify_ms += std::chrono::duration<double,std::milli>(DecodeClock::now()-stamp).count();
        const int64_t r0 = 0;
        const int64_t r1 = total / nt;
#ifdef BHRAMA_CPU_DIAGNOSTICS
        const auto caller_start = std::chrono::steady_clock::now();
        const int active_before = diag_active_.fetch_add(1, std::memory_order_relaxed) + 1;
        int max_active = diag_max_active_.load(std::memory_order_relaxed);
        while (active_before > max_active &&
               !diag_max_active_.compare_exchange_weak(max_active, active_before, std::memory_order_relaxed)) {}
#endif
        fn(r0, r1);
#ifdef BHRAMA_CPU_DIAGNOSTICS
        const auto caller_done = std::chrono::steady_clock::now();
        diag_caller_work_ns_ += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(caller_done - caller_start).count());
        diag_active_.fetch_sub(1, std::memory_order_relaxed);
#endif

        // Spin-wait with pause for low-latency completion
        if (measure_decode) stamp = DecodeClock::now();
        int spins = 0;
        while (remaining_.load(std::memory_order_acquire) > 0) {
#if defined(__AVX2__) || defined(_MSC_VER)
            _mm_pause();
#endif
            if (++spins > 4096) {
#ifndef BHRAMA_CPU_DIAG_NO_CALLER_YIELD
                std::this_thread::yield();
#endif
                spins = 0;
            }
        }
        if (measure_decode) join_ms += std::chrono::duration<double,std::milli>(DecodeClock::now()-stamp).count();
#ifdef BHRAMA_CPU_DIAGNOSTICS
        const auto dispatch_done = std::chrono::steady_clock::now();
        diag_sync_wait_ns_ += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(dispatch_done - caller_done).count());
        diag_dispatch_wall_ns_ += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(dispatch_done - dispatch_start).count());
#endif
    }

private:
    std::vector<std::thread> workers_;
    alignas(64) std::atomic<bool> stop_{false};
    alignas(64) std::atomic<uint64_t> gen_{0};
    alignas(64) std::atomic<int> remaining_{0};
    int64_t total_ = 0;
    const std::function<void(int64_t, int64_t)>* fn_ = nullptr;
#ifdef BHRAMA_CPU_DIAGNOSTICS
    std::vector<WorkerStats> diag_workers_;
    int diag_expected_threads_ = 1;
    uint64_t diag_dispatches_ = 0;
    uint64_t diag_inline_calls_ = 0;
    uint64_t diag_dispatch_wall_ns_ = 0;
    uint64_t diag_caller_work_ns_ = 0;
    uint64_t diag_sync_wait_ns_ = 0;
    std::atomic<uint64_t> diag_epoch_{0};
    std::atomic<int> diag_active_{0};
    std::atomic<int> diag_max_active_{0};
#endif

    void worker_loop(int tid, int nt) {
        uint64_t local_gen = 0;
#ifdef BHRAMA_CPU_DIAGNOSTICS
        auto& stats = diag_workers_[static_cast<size_t>(tid)];
        stats.captured_threads = nt;
#endif
        while (true) {
#if defined(BHRAMA_CPU_DIAG_LEGACY_SLEEP)
            int spins = 0;
#endif
#ifdef BHRAMA_CPU_DIAGNOSTICS
            uint64_t local_spins = 0, local_sleeps = 0;
            const uint64_t wait_epoch = diag_epoch_.load(std::memory_order_acquire);
            const auto idle_start = std::chrono::steady_clock::now();
#endif
#if defined(BHRAMA_CPU_DIAG_LEGACY_SLEEP)
            while (gen_.load(std::memory_order_acquire) == local_gen) {
#if defined(__AVX2__) || defined(_MSC_VER)
                _mm_pause();
#endif
                if (++spins > 2048) {
#ifndef BHRAMA_CPU_DIAG_NO_WORKER_SLEEP
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
#ifdef BHRAMA_CPU_DIAGNOSTICS
                    ++local_sleeps;
#endif
#else
                    spins = 0;
#endif
                }
#ifdef BHRAMA_CPU_DIAGNOSTICS
                ++local_spins;
#endif
            }
#else
            while (gen_.load(std::memory_order_acquire) == local_gen) {
                gen_.wait(local_gen, std::memory_order_acquire);
            }
#endif
#ifdef BHRAMA_CPU_DIAGNOSTICS
            if (wait_epoch == diag_epoch_.load(std::memory_order_acquire)) {
                stats.idle_ns += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - idle_start).count());
                stats.idle_spins += local_spins;
                stats.idle_sleeps += local_sleeps;
            }
#endif
            if (stop_.load(std::memory_order_acquire)) return;
            local_gen = gen_.load(std::memory_order_acquire);
            const int64_t total = total_;
            const int64_t r0 = (total * tid) / nt;
            const int64_t r1 = (total * (tid + 1)) / nt;
#ifdef BHRAMA_CPU_DIAGNOSTICS
            if (r0 < 0 || r1 < r0 || r1 > total) {
                ++stats.invalid_partitions;
                remaining_.fetch_sub(1, std::memory_order_release);
                continue;
            }
            const auto task_start = std::chrono::steady_clock::now();
            const int active_now = diag_active_.fetch_add(1, std::memory_order_relaxed) + 1;
            int max_active = diag_max_active_.load(std::memory_order_relaxed);
            while (active_now > max_active &&
                   !diag_max_active_.compare_exchange_weak(max_active, active_now, std::memory_order_relaxed)) {}
#endif
            (*fn_)(r0, r1);
#ifdef BHRAMA_CPU_DIAGNOSTICS
            const auto task_done = std::chrono::steady_clock::now();
            stats.work_ns += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(task_done - task_start).count());
            ++stats.tasks;
            diag_active_.fetch_sub(1, std::memory_order_relaxed);
#endif
            remaining_.fetch_sub(1, std::memory_order_release);
        }
    }
};

class TransformerEngine {
public:
    GGUFFile gguf;
    size_t stream_budget = 0, cache_budget = 0;
    // Opt in only on the desktop MoE path. Preserve explicit tiled CUDA
    // transfers and user-configured host projection caches.
    bool decode_sums = false, reuse_expert_buffers = false;
    mutable std::vector<float> q4_scratch;
    int hybrid_rows = 1;
    bool block_reads = false, mapped_moe = false, group_cpu_moe = false, trim_forwards = false;
    std::unique_ptr<weights::ProjectionCache> projection_cache;
    std::unique_ptr<weights::WeightStream> weight_stream;
    bool stream_cuda = false;
    weights::WeightMode weight_mode = weights::WeightMode::Sync;
#ifdef BHRAMA_USE_CUDA
    weights::BhramaWeightPredictor weight_timing;
    std::unique_ptr<weights::PinnedPool> weight_pool;
    std::unique_ptr<weights::WeightPipeline> weight_pipeline;
#endif
    void* d_weight_tile = nullptr;
    mutable uint64_t streamed_cuda_bytes = 0;
    architecture::ModelCompatibilityReport last_compatibility_report;
    Tokenizer tokenizer;
    ModelConfig cfg;
    int n_threads = 4;
    int gpu_layers_offloaded = 0;
    std::string load_mode = "auto";
    std::string resolved_mode = "cpu";
    std::string ssd_cache_dir;
    std::string gpu_name;
    size_t gpu_total_vram_bytes = 0;
    size_t gpu_free_vram_at_load_bytes = 0;
    size_t gpu_weight_budget_bytes = 0;
    bool cache_loaded_from_ssd = false;
    float cli_temp = 0.0f;
    int cli_top_k = 20;
    float cli_top_p = 0.95f;
    float cli_repeat_penalty = 1.05f;
    uint32_t cli_seed = 0;
    int cli_thinking_budget = 0;
    bhrama::flash_kv::BhramaFlashKVConfig flash_kv_cfg;
    AttentionExecutionMode attention_mode = AttentionExecutionMode::AUTO;
    mutable PersistentThreadPool pool{1};

    const GGUFTensorInfo* tok_embd = nullptr;
    const GGUFTensorInfo* output_norm = nullptr;
    const GGUFTensorInfo* output_weight = nullptr;
    void* d_output_weight = nullptr;
    void* d_output_norm = nullptr;
    void* d_rope_cos = nullptr;
    void* d_rope_sin = nullptr;
    void* d_moe_accum = nullptr;
    void* d_moe_out = nullptr;
    void* d_moe_indices = nullptr;
    void* d_moe_weights = nullptr;
    void* d_moe_tok_idx = nullptr;
    void* d_moe_w_idx = nullptr;
    int32_t* h_moe_indices_pinned = nullptr;
    void* h_moe_stage_pinned = nullptr;
    size_t h_moe_stage_bytes = 0;
    mutable std::vector<std::vector<int>> moe_last_experts;
    mutable moe::VramExpertCache moe_vram_cache;
    size_t gpu_workspace_bytes = 0;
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

        // BCA1 contains norms, RoPE tables and attention biases only.
        // Always reconstruct the router and shared gate from this GGUF,
        // including when a previous placement already populated the cache.
        for (auto& lw : layers) {
            if (lw.ffn_gate_inp) {
                lw.ffn_gate_inp_f32.resize(static_cast<size_t>(cfg.n_expert) * static_cast<size_t>(dim));
                for (int e = 0; e < cfg.n_expert; ++e) {
                    dequantize_row(lw.ffn_gate_inp->row_ptr(e), lw.ffn_gate_inp->type,
                                   lw.ffn_gate_inp_f32.data() + static_cast<size_t>(e) * static_cast<size_t>(dim), dim);
                }
            }
            if (lw.ffn_gate_inp_b) {
                lw.ffn_gate_inp_b_f32.resize(static_cast<size_t>(cfg.n_expert));
                dequantize_row(lw.ffn_gate_inp_b->data, lw.ffn_gate_inp_b->type, lw.ffn_gate_inp_b_f32.data(), cfg.n_expert);
            }
            if (lw.ffn_gate_inp_shexp) {
                lw.ffn_gate_inp_shexp_f32.resize(static_cast<size_t>(dim));
                dequantize_row(lw.ffn_gate_inp_shexp->data, lw.ffn_gate_inp_shexp->type, lw.ffn_gate_inp_shexp_f32.data(), dim);
            }
        }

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
        weight_stream.reset();  // join file worker before releasing host leases
#ifdef BHRAMA_USE_CUDA
        weight_pipeline.reset();
        weight_pool.reset();
        weight_timing = {};
#endif
        projection_cache.reset();
#ifdef BHRAMA_USE_CUDA
        for (auto& lw : layers) {
            bhrama_cuda::free_device(lw.d_wq);     lw.d_wq = nullptr;
            bhrama_cuda::free_device(lw.d_wk);     lw.d_wk = nullptr;
            bhrama_cuda::free_device(lw.d_wv);     lw.d_wv = nullptr;
            bhrama_cuda::free_device(lw.d_wo);     lw.d_wo = nullptr;
            bhrama_cuda::free_device(lw.d_w_gate); lw.d_w_gate = nullptr;
            bhrama_cuda::free_device(lw.d_w_up);   lw.d_w_up = nullptr;
            bhrama_cuda::free_device(lw.d_w_down); lw.d_w_down = nullptr;
            bhrama_cuda::free_device(lw.d_ffn_gate_shexp); lw.d_ffn_gate_shexp = nullptr;
            bhrama_cuda::free_device(lw.d_ffn_up_shexp);   lw.d_ffn_up_shexp = nullptr;
            bhrama_cuda::free_device(lw.d_ffn_down_shexp); lw.d_ffn_down_shexp = nullptr;
            bhrama_cuda::free_device(lw.d_ffn_gate_inp);   lw.d_ffn_gate_inp = nullptr;
            bhrama_cuda::free_device(lw.d_ffn_gate_inp_b); lw.d_ffn_gate_inp_b = nullptr;
            bhrama_cuda::free_device(lw.d_attn_norm); lw.d_attn_norm = nullptr;
            bhrama_cuda::free_device(lw.d_ffn_norm); lw.d_ffn_norm = nullptr;
            bhrama_cuda::free_device(lw.d_q_norm); lw.d_q_norm = nullptr;
            bhrama_cuda::free_device(lw.d_k_norm); lw.d_k_norm = nullptr;
            bhrama_cuda::free_device(lw.d_bq); lw.d_bq = nullptr;
            bhrama_cuda::free_device(lw.d_bk); lw.d_bk = nullptr;
            bhrama_cuda::free_device(lw.d_bv); lw.d_bv = nullptr;
        }
        moe_vram_cache.clear([](void* p) { bhrama_cuda::free_device(p); });
        moe_last_experts.clear();
        bhrama_cuda::free_device(d_moe_accum);   d_moe_accum = nullptr;
        bhrama_cuda::free_device(d_moe_out);     d_moe_out = nullptr;
        bhrama_cuda::free_device(d_moe_indices); d_moe_indices = nullptr;
        bhrama_cuda::free_device(d_moe_weights); d_moe_weights = nullptr;
        bhrama_cuda::free_device(d_moe_tok_idx); d_moe_tok_idx = nullptr;
        bhrama_cuda::free_device(d_moe_w_idx);   d_moe_w_idx = nullptr;
        bhrama_cuda::free_pinned(h_moe_indices_pinned); h_moe_indices_pinned = nullptr;
        bhrama_cuda::free_pinned(h_moe_stage_pinned);   h_moe_stage_pinned = nullptr;
        h_moe_stage_bytes = 0;
        bhrama_cuda::free_device(d_weight_tile); d_weight_tile = nullptr;
        bhrama_cuda::free_device(d_output_weight);
        d_output_weight = nullptr;
        bhrama_cuda::free_device(d_output_norm); d_output_norm = nullptr;
        bhrama_cuda::free_device(d_rope_cos); d_rope_cos = nullptr;
        bhrama_cuda::free_device(d_rope_sin); d_rope_sin = nullptr;
        bhrama_cuda::free_scratch();
        gpu_workspace_bytes = 0;
        gpu_total_vram_bytes = gpu_free_vram_at_load_bytes = gpu_weight_budget_bytes = 0;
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
        const auto mapping_start = latency::Clock::now();
        if (!gguf.load(model_path, err)) return false;
        const double mapping_ms = latency::elapsed(mapping_start);

        const auto metadata_view = architecture_metadata_view(gguf);
        const auto tensor_view = architecture_tensor_view(gguf);
        const auto compatibility = architecture::make_compatibility_report(
            model_path, metadata_view, tensor_view, gguf.architecture_conflicts);
        last_compatibility_report = compatibility;
        if (compatibility.native_status == architecture::NativeSupportStatus::NativeValidated) {
            for (const auto& [name, tensor] : gguf.tensors) {
                const auto block_size = ggml_block_size(tensor.type);
                if (!block_size) { err = "Unsupported native tensor type " + std::to_string(int(tensor.type)) + " in " + name; return false; }
                if (tensor.ne0() % block_size) { err = "Misaligned quantized row: " + name; return false; }
                size_t bytes = tensor.row_bytes();
                for (uint32_t d = 1; d < tensor.n_dims; ++d) {
                    if (bytes > gguf.file_size() / tensor.dims[d]) { err = "Oversized tensor: " + name; return false; }
                    bytes *= tensor.dims[d];
                }
                if (bytes > gguf.file_size() - size_t(tensor.data - gguf.raw_base())) {
                    err = "Truncated tensor: " + name;
                    return false;
                }
            }
        }
        if (compatibility.selected_route != architecture::ExecutionRoute::Native) {
            err = architecture::render_compatibility_report(compatibility);
            return false;
        }
        const auto* arch_descriptor = architecture::ArchitectureRegistry::instance().find(compatibility.detection.architecture);
        if (!arch_descriptor) { err = "Architecture registry descriptor is missing"; return false; }
        cfg.arch = compatibility.detection.original_identifier;
        cfg.architecture = compatibility.detection.architecture;
        cfg.metadata_prefix = compatibility.detection.metadata_namespace.empty() ?
            arch_descriptor->canonical_name : compatibility.detection.metadata_namespace;
        cfg.chat_template = arch_descriptor->chat_template.empty() ? "generic" : arch_descriptor->chat_template;
        if((gguf.meta("split.count") && gguf.meta("split.count")->as_int(1)>1) ||
           gguf.meta(cfg.metadata_prefix+".attention.sliding_window") || gguf.meta(cfg.metadata_prefix+".rope.scaling.type")) { err = "Sharded or specialized attention layout is unsupported"; return false; }
        auto m_int = [&](const char* suffix, int def) -> int {
            std::string key = cfg.metadata_prefix + "." + suffix;
            if (const auto* v = gguf.meta(key)) return static_cast<int>(v->as_int(def));
            return def;
        };
        auto m_flt = [&](const char* suffix, float def) -> float {
            std::string key = cfg.metadata_prefix + "." + suffix;
            if (const auto* v = gguf.meta(key)) return v->as_float(def);
            return def;
        };

        tokenizer.init(gguf);
        cfg.n_vocab     = static_cast<int>(tokenizer.vocab.size());
        cfg.n_embd      = m_int("embedding_length", 0);
        cfg.n_head      = m_int("attention.head_count", 0);
        cfg.n_head_kv   = m_int("attention.head_count_kv", cfg.n_head);
        cfg.n_layer     = m_int("block_count", 0);
        cfg.is_moe      = (cfg.architecture == architecture::ModelArchitecture::Qwen2Moe ||
                           cfg.architecture == architecture::ModelArchitecture::Qwen3Moe);
        cfg.n_expert      = cfg.is_moe ? m_int("expert_count", 0) : 0;
        cfg.n_expert_used = cfg.is_moe ? m_int("expert_used_count", 0) : 0;
        cfg.n_ff          = m_int("feed_forward_length", 0);
        cfg.n_ff_exp      = cfg.is_moe ? m_int("expert_feed_forward_length", cfg.n_ff) : cfg.n_ff;
        if (cfg.is_moe && cfg.n_ff <= 0) cfg.n_ff = cfg.n_ff_exp;
        cfg.n_ff_shexp    = cfg.is_moe ? m_int("expert_shared_feed_forward_length", 0) : 0;
        cfg.norm_topk_prob = (cfg.architecture == architecture::ModelArchitecture::Qwen3Moe);
        if (const auto* ewn = gguf.meta(cfg.metadata_prefix + ".expert_weights_norm")) {
            cfg.norm_topk_prob = (ewn->as_int(cfg.norm_topk_prob ? 1 : 0) != 0);
        }
        cfg.max_seq_len = std::min(ctx_limit > 0 ? ctx_limit : 2048, m_int("context_length", 2048));
        cfg.rms_eps     = m_flt("attention.layer_norm_rms_epsilon", 1e-5f);
        cfg.rope_theta  = m_flt("rope.freq_base", 10000.0f);

        if (cfg.n_embd <= 0 || cfg.n_head <= 0 || cfg.n_layer <= 0 || cfg.n_vocab <= 0) {
            err = "Incomplete GGUF model hyperparameters for arch: " + cfg.arch;
            return false;
        }
        cfg.head_dim = m_int("attention.key_length", cfg.n_embd / cfg.n_head);
        if(cfg.n_head_kv<=0 || cfg.n_head%cfg.n_head_kv || cfg.head_dim<=0 || cfg.head_dim%2 ||
           cfg.n_head>INT_MAX/cfg.head_dim || cfg.n_ff<=0 || cfg.max_seq_len<=0 ||
           (cfg.is_moe && (cfg.n_expert<=0 || cfg.n_expert_used<=0 || cfg.n_expert_used>cfg.n_expert || cfg.n_ff_exp<=0)) ||
           size_t(cfg.n_layer)>gguf.tensors.size()/9) {
            err="Invalid attention, feed-forward or layer dimensions";
            return false;
        }
        cfg.q_dim = cfg.n_head * cfg.head_dim;
        cfg.neox_rope = arch_descriptor->uses_neox_rope;

        tok_embd      = gguf.tensor("token_embd.weight");
        output_norm   = gguf.tensor("output_norm.weight");
        output_weight = gguf.tensor("output.weight");
        if (!output_weight) output_weight = tok_embd; // weight tying

        if (!tok_embd || !output_norm || !output_weight) {
            err = "Missing core GGUF tensors (token_embd.weight / output_norm.weight / output.weight)";
            return false;
        }

        auto shape=[](const GGUFTensorInfo* t,int cols,int rows=1) {
            return t && t->n_dims<=2 && t->ne0()==cols && t->ne1()==rows;
        };
        auto shape3=[](const GGUFTensorInfo* t,int d0,int d1,int d2) {
            return t && t->n_dims==3 && t->ne0()==d0 && t->ne1()==d1 && static_cast<int>(t->dims[2])==d2;
        };
        if(!shape(tok_embd,cfg.n_embd,cfg.n_vocab) || !shape(output_weight,cfg.n_embd,cfg.n_vocab) ||
           !shape(output_norm,cfg.n_embd)) {err="Invalid embedding or output dimensions";return false;}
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
            if (!lw.attn_norm || !lw.wq || !lw.wk || !lw.wv || !lw.wo || !lw.ffn_norm) {
                err = "Missing attention/norm tensor in layer " + std::to_string(l);
                return false;
            }
            const int d=cfg.n_embd,q=cfg.q_dim,k=cfg.n_head_kv*cfg.head_dim;
            if(!shape(lw.attn_norm,d) || !shape(lw.ffn_norm,d) || !shape(lw.wq,d,q) ||
               !shape(lw.wk,d,k) || !shape(lw.wv,d,k) || !shape(lw.wo,q,d) ||
               (lw.bq && !shape(lw.bq,q)) || (lw.bk && !shape(lw.bk,k)) || (lw.bv && !shape(lw.bv,k)) ||
               (lw.q_norm && !shape(lw.q_norm,cfg.head_dim)) || (lw.k_norm && !shape(lw.k_norm,cfg.head_dim))) {
                err="Incompatible attention tensor shapes in layer "+std::to_string(l);
                return false;
            }
            if (!cfg.is_moe) {
                lw.w_gate = gguf.tensor(p + "ffn_gate.weight");
                lw.w_up   = gguf.tensor(p + "ffn_up.weight");
                lw.w_down = gguf.tensor(p + "ffn_down.weight");
                if (!lw.w_gate || !lw.w_up || !lw.w_down) {
                    err = "Missing FFN tensor in layer " + std::to_string(l);
                    return false;
                }
                const int f=cfg.n_ff;
                if (!shape(lw.w_gate,d,f) || !shape(lw.w_up,d,f) || !shape(lw.w_down,f,d)) {
                    err="Incompatible FFN tensor shapes in layer "+std::to_string(l);
                    return false;
                }
            } else {
                lw.ffn_gate_inp   = gguf.tensor(p + "ffn_gate_inp.weight");
                lw.ffn_gate_inp_b = gguf.tensor(p + "ffn_gate_inp.bias");
                lw.ffn_gate_exps  = gguf.tensor(p + "ffn_gate_exps.weight");
                lw.ffn_up_exps    = gguf.tensor(p + "ffn_up_exps.weight");
                lw.ffn_down_exps  = gguf.tensor(p + "ffn_down_exps.weight");
                if (!lw.ffn_gate_inp || !shape(lw.ffn_gate_inp, d, cfg.n_expert) ||
                    (lw.ffn_gate_inp_b && !shape(lw.ffn_gate_inp_b, cfg.n_expert))) {
                    err = "Missing or invalid MoE router tensor in layer " + std::to_string(l);
                    return false;
                }
                if (lw.ffn_gate_exps && lw.ffn_up_exps && lw.ffn_down_exps) {
                    if (!shape3(lw.ffn_gate_exps, d, cfg.n_ff_exp, cfg.n_expert) ||
                        !shape3(lw.ffn_up_exps, d, cfg.n_ff_exp, cfg.n_expert) ||
                        !shape3(lw.ffn_down_exps, cfg.n_ff_exp, d, cfg.n_expert)) {
                        err = "Incompatible packed MoE expert tensor shapes in layer " + std::to_string(l);
                        return false;
                    }
                } else {
                    lw.ffn_gate_e.resize(static_cast<size_t>(cfg.n_expert));
                    lw.ffn_up_e.resize(static_cast<size_t>(cfg.n_expert));
                    lw.ffn_down_e.resize(static_cast<size_t>(cfg.n_expert));
                    for (int e = 0; e < cfg.n_expert; ++e) {
                        const std::string es = "." + std::to_string(e) + ".weight";
                        lw.ffn_gate_e[e] = gguf.tensor(p + "ffn_gate" + es);
                        lw.ffn_up_e[e]   = gguf.tensor(p + "ffn_up" + es);
                        lw.ffn_down_e[e] = gguf.tensor(p + "ffn_down" + es);
                        if (!shape(lw.ffn_gate_e[e], d, cfg.n_ff_exp) ||
                            !shape(lw.ffn_up_e[e], d, cfg.n_ff_exp) ||
                            !shape(lw.ffn_down_e[e], cfg.n_ff_exp, d)) {
                            err = "Missing or incompatible per-expert MoE tensor in layer " + std::to_string(l);
                            return false;
                        }
                    }
                }
                lw.ffn_gate_shexp     = gguf.tensor(p + "ffn_gate_shexp.weight");
                lw.ffn_up_shexp       = gguf.tensor(p + "ffn_up_shexp.weight");
                lw.ffn_down_shexp     = gguf.tensor(p + "ffn_down_shexp.weight");
                lw.ffn_gate_inp_shexp = gguf.tensor(p + "ffn_gate_inp_shexp.weight");
                if (lw.ffn_gate_shexp) {
                    const int sh_f = cfg.n_ff_shexp > 0 ? cfg.n_ff_shexp : static_cast<int>(lw.ffn_gate_shexp->ne1());
                    if (sh_f <= 0 || !shape(lw.ffn_gate_shexp, d, sh_f) ||
                        !shape(lw.ffn_up_shexp, d, sh_f) || !shape(lw.ffn_down_shexp, sh_f, d) ||
                        (lw.ffn_gate_inp_shexp && !shape(lw.ffn_gate_inp_shexp, d))) {
                        err = "Incompatible shared expert tensor shapes in layer " + std::to_string(l);
                        return false;
                    }
                    if (cfg.n_ff_shexp <= 0) cfg.n_ff_shexp = sh_f;
                }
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
            gpu_total_vram_bytes = total_vram;
            gpu_free_vram_at_load_bytes = free_vram;
            size_t max_in = static_cast<size_t>(std::max({cfg.n_embd, cfg.q_dim, cfg.n_ff, cfg.n_ff_shexp}));
            size_t max_out = static_cast<size_t>(std::max({cfg.n_embd, cfg.q_dim, cfg.n_ff, cfg.n_ff_shexp, cfg.n_vocab}));
            const bool use_pipeline=flash_kv_cfg.enabled &&
                flash_kv_cfg.lookahead.mode!=bhrama::kv::PredictionConfig::Mode::Legacy;
            const size_t safety_headroom=use_pipeline ?
                std::max<size_t>(320ull<<20,flash_kv_cfg.lookahead.reserve)+flash_kv_cfg.prefetch_vram : 320ull<<20;
            const size_t attention_reserve = (prefill_mode=="auto" || prefill_mode=="cuda" ? 72ull : 8ull) << 20;
            const size_t kv_reserve = flash_kv_cfg.enabled
                ? (flash_kv_cfg.vram_budget_bytes ? static_cast<size_t>(flash_kv_cfg.vram_budget_bytes) : 256ull * 1024 * 1024)
                : 0;
            const size_t attention_budget = flash_kv_cfg.enabled ? attention_reserve : 0;
            const bool reserve_fits = kv_reserve <= std::numeric_limits<size_t>::max() - safety_headroom &&
                attention_budget <= std::numeric_limits<size_t>::max() - safety_headroom - kv_reserve;
            const size_t fixed_reserve = reserve_fits ? safety_headroom + kv_reserve + attention_budget : std::numeric_limits<size_t>::max();
            size_t budget = reserve_fits && free_vram > fixed_reserve ? free_vram - fixed_reserve : 0;
            gpu_weight_budget_bytes = budget;
            int target_layers = (requested_ngl > 0) ? std::min(requested_ngl, cfg.n_layer) : cfg.n_layer;
            if ((load_mode == "gpu" || load_mode == "auto") && requested_ngl < 0) {
                target_layers = cfg.n_layer;
            } else if (load_mode == "hybrid" && requested_ngl < 0) {
                target_layers = std::max(1, cfg.n_layer / 2);
            }
            if (cfg.is_moe && requested_ngl < 0 && load_mode != "gpu" && !layers.empty()) {
                // Auto MoE GPU layer capping: keep >= 65% of VRAM budget for VramExpertCache
                // whenever total expert weights exceed available VRAM (prevents 48/48 thrashing).
                auto t_bytes = [](const GGUFTensorInfo* t) -> size_t {
                    return t ? t->row_bytes() * static_cast<size_t>(t->ne1()) : 0;
                };
                size_t total_exp_bytes = 0;
                size_t per_layer_attn_bytes = 0;
                const auto& l0 = layers[0];
                per_layer_attn_bytes = t_bytes(l0.wq) + t_bytes(l0.wk) + t_bytes(l0.wv) + t_bytes(l0.wo) +
                                       t_bytes(l0.ffn_gate_shexp) + t_bytes(l0.ffn_up_shexp) + t_bytes(l0.ffn_down_shexp);
                for (const auto& lw : layers) {
                    if (lw.ffn_gate_exps) {
                        total_exp_bytes += t_bytes(lw.ffn_gate_exps) + t_bytes(lw.ffn_up_exps) + t_bytes(lw.ffn_down_exps);
                    } else {
                        for (int e = 0; e < cfg.n_expert; ++e) {
                            total_exp_bytes += t_bytes(lw.ffn_gate_e[e]) + t_bytes(lw.ffn_up_e[e]) + t_bytes(lw.ffn_down_e[e]);
                        }
                    }
                }
                if (total_exp_bytes > budget && per_layer_attn_bytes > 0) {
                    const size_t attn_cap_bytes = (budget * 15) / 100;
                    const int max_attn_layers = std::max(1, static_cast<int>(attn_cap_bytes / per_layer_attn_bytes));
                    target_layers = std::min(target_layers, max_attn_layers);
                }
            }

            size_t workspace_bytes = 0;
            capacity = 1;
            if ((prefill_mode=="auto" || prefill_mode=="cuda") && flash_kv_cfg.enabled &&
                attention_mode!=AttentionExecutionMode::CPU) {
                size_t score_row = size_t(cfg.n_head)*cfg.max_seq_len*sizeof(float);
                capacity = std::min({prefill_batch,prefill_chunk,128,int(std::max<size_t>(1,(64ull<<20)/score_row))});
            }
            bool workspace_ready = false;
            if (budget && bhrama_cuda::alloc_scratch(max_in,max_out)) {
                for (;;) {
                    const size_t n = capacity;
                    workspace_ready = bhrama_cuda::alloc_activations(n*cfg.n_embd,n*cfg.q_dim,
                        n*cfg.n_head_kv*cfg.head_dim,n*cfg.n_ff,cfg.n_vocab,budget,&workspace_bytes);
                    if (workspace_ready || capacity==1) break;
                    capacity = std::max(1,capacity/2);
                }
            }
            if (!workspace_ready) bhrama_cuda::free_scratch();
            if (workspace_ready) {
                if (stream_cuda) {
                    const auto tile = stream_budget/2;
                    if (!tile || tile > budget-workspace_bytes ||
                        !(d_weight_tile = bhrama_cuda::alloc_weight_tile(tile))) {
                        err = "Cannot reserve CUDA weight tile within VRAM budget";
                        return false;
                    }
                    workspace_bytes += tile;
                }
                size_t used = workspace_bytes;
                auto tensor_bytes = [](const GGUFTensorInfo* t) -> size_t {
                    return t ? t->row_bytes() * static_cast<size_t>(t->ne1()) : 0;
                };
                const size_t rope_bytes = rope_cos.size() * sizeof(float) + rope_sin.size() * sizeof(float);
                const size_t output_norm_bytes = output_norm_f32.size() * sizeof(float);
                if (used + rope_bytes + output_norm_bytes <= budget) {
                    d_output_norm = bhrama_cuda::alloc_and_upload(output_norm_f32.data(), output_norm_bytes);
                    d_rope_cos = bhrama_cuda::alloc_and_upload(rope_cos.data(), rope_cos.size() * sizeof(float));
                    d_rope_sin = bhrama_cuda::alloc_and_upload(rope_sin.data(), rope_sin.size() * sizeof(float));
                    if (d_output_norm && d_rope_cos && d_rope_sin) {
                        used += rope_bytes + output_norm_bytes;
                    } else {
                        bhrama_cuda::free_device(d_output_norm); d_output_norm = nullptr;
                        bhrama_cuda::free_device(d_rope_cos); d_rope_cos = nullptr;
                        bhrama_cuda::free_device(d_rope_sin); d_rope_sin = nullptr;
                    }
                }
                if (!d_rope_cos || !d_rope_sin) target_layers = 0;
                gpu_workspace_bytes = workspace_bytes + ((d_output_norm && d_rope_cos && d_rope_sin) ? rope_bytes + output_norm_bytes : 0);
                // Reserve mandatory routing scratch before admitting layers
                // or the vocabulary projection. The first token needs both.
                const size_t batch_cap = static_cast<size_t>(std::max(1, capacity));
                const size_t acc_bytes = batch_cap * static_cast<size_t>(cfg.n_embd) * sizeof(float);
                const size_t out_vec_bytes = static_cast<size_t>(cfg.n_embd) * sizeof(float);
                const size_t route_slots_cap = batch_cap * static_cast<size_t>(cfg.n_expert_used);
                const size_t idx_bytes = route_slots_cap * sizeof(int32_t);
                const size_t w_bytes = route_slots_cap * sizeof(float);
                const size_t extra_bytes = acc_bytes + out_vec_bytes + 3 * idx_bytes + w_bytes;
                const size_t layer_budget = cfg.is_moe ? budget - std::min(extra_bytes, budget) : budget;
                for (int l = 0; l < target_layers; ++l) {
                    auto& lw = layers[l];
                    const size_t aux_bytes = (lw.attn_norm_f32.size() + lw.ffn_norm_f32.size() +
                        lw.q_norm_f32.size() + lw.k_norm_f32.size() + lw.bq_f32.size() +
                        lw.bk_f32.size() + lw.bv_f32.size() + lw.ffn_gate_inp_f32.size() +
                        lw.ffn_gate_inp_b_f32.size()) * sizeof(float);
                    auto upload_vec = [](const std::vector<float>& v) -> void* {
                        return v.empty() ? nullptr : bhrama_cuda::alloc_and_upload(v.data(), v.size() * sizeof(float));
                    };
                    if (!cfg.is_moe) {
                        size_t lb = tensor_bytes(lw.wq) + tensor_bytes(lw.wk) + tensor_bytes(lw.wv) +
                                    tensor_bytes(lw.wo) + tensor_bytes(lw.w_gate) + tensor_bytes(lw.w_up) +
                                    tensor_bytes(lw.w_down);
                        const GGUFTensorInfo* layer_tensors[] = {lw.wq, lw.wk, lw.wv, lw.wo, lw.w_gate, lw.w_up, lw.w_down};
                        const bool supported = std::all_of(std::begin(layer_tensors), std::end(layer_tensors), [](const GGUFTensorInfo* t) {
                            return t && bhrama_cuda::supports_ggml_type(static_cast<int>(t->type));
                        });
                        if (!supported || used > layer_budget || lb > layer_budget - used || aux_bytes > layer_budget - used - lb) break;
                        lw.d_wq     = bhrama_cuda::alloc_and_upload(lw.wq->data, tensor_bytes(lw.wq));
                        lw.d_wk     = bhrama_cuda::alloc_and_upload(lw.wk->data, tensor_bytes(lw.wk));
                        lw.d_wv     = bhrama_cuda::alloc_and_upload(lw.wv->data, tensor_bytes(lw.wv));
                        lw.d_wo     = bhrama_cuda::alloc_and_upload(lw.wo->data, tensor_bytes(lw.wo));
                        lw.d_w_gate = bhrama_cuda::alloc_and_upload(lw.w_gate->data, tensor_bytes(lw.w_gate));
                        lw.d_w_up   = bhrama_cuda::alloc_and_upload(lw.w_up->data, tensor_bytes(lw.w_up));
                        lw.d_w_down = bhrama_cuda::alloc_and_upload(lw.w_down->data, tensor_bytes(lw.w_down));
                        lw.d_attn_norm = upload_vec(lw.attn_norm_f32);
                        lw.d_ffn_norm = upload_vec(lw.ffn_norm_f32);
                        lw.d_q_norm = upload_vec(lw.q_norm_f32);
                        lw.d_k_norm = upload_vec(lw.k_norm_f32);
                        lw.d_bq = upload_vec(lw.bq_f32);
                        lw.d_bk = upload_vec(lw.bk_f32);
                        lw.d_bv = upload_vec(lw.bv_f32);
                        if (!lw.d_wq || !lw.d_wk || !lw.d_wv || !lw.d_wo || !lw.d_w_gate || !lw.d_w_up || !lw.d_w_down ||
                            !lw.d_attn_norm || !lw.d_ffn_norm ||
                            (!lw.q_norm_f32.empty() && !lw.d_q_norm) || (!lw.k_norm_f32.empty() && !lw.d_k_norm) ||
                            (!lw.bq_f32.empty() && !lw.d_bq) || (!lw.bk_f32.empty() && !lw.d_bk) ||
                            (!lw.bv_f32.empty() && !lw.d_bv)) {
                            bhrama_cuda::free_device(lw.d_wq); lw.d_wq = nullptr;
                            bhrama_cuda::free_device(lw.d_wk); lw.d_wk = nullptr;
                            bhrama_cuda::free_device(lw.d_wv); lw.d_wv = nullptr;
                            bhrama_cuda::free_device(lw.d_wo); lw.d_wo = nullptr;
                            bhrama_cuda::free_device(lw.d_w_gate); lw.d_w_gate = nullptr;
                            bhrama_cuda::free_device(lw.d_w_up); lw.d_w_up = nullptr;
                            bhrama_cuda::free_device(lw.d_w_down); lw.d_w_down = nullptr;
                            bhrama_cuda::free_device(lw.d_attn_norm); lw.d_attn_norm = nullptr;
                            bhrama_cuda::free_device(lw.d_ffn_norm); lw.d_ffn_norm = nullptr;
                            bhrama_cuda::free_device(lw.d_q_norm); lw.d_q_norm = nullptr;
                            bhrama_cuda::free_device(lw.d_k_norm); lw.d_k_norm = nullptr;
                            bhrama_cuda::free_device(lw.d_bq); lw.d_bq = nullptr;
                            bhrama_cuda::free_device(lw.d_bk); lw.d_bk = nullptr;
                            bhrama_cuda::free_device(lw.d_bv); lw.d_bv = nullptr;
                            bhrama_cuda::free_device(lw.d_ffn_gate_inp); lw.d_ffn_gate_inp = nullptr;
                            bhrama_cuda::free_device(lw.d_ffn_gate_inp_b); lw.d_ffn_gate_inp_b = nullptr;
                            break;
                        }
                        used += lb + aux_bytes;
                        gpu_workspace_bytes += lb + aux_bytes;
                        ++gpu_layers_offloaded;
                    } else {
                        size_t lb = tensor_bytes(lw.wq) + tensor_bytes(lw.wk) + tensor_bytes(lw.wv) + tensor_bytes(lw.wo);
                        bool upload_sh = false;
                        if (lw.ffn_gate_shexp && lw.ffn_up_shexp && lw.ffn_down_shexp &&
                            bhrama_cuda::supports_ggml_type(static_cast<int>(lw.ffn_gate_shexp->type)) &&
                            bhrama_cuda::supports_ggml_type(static_cast<int>(lw.ffn_up_shexp->type)) &&
                            bhrama_cuda::supports_ggml_type(static_cast<int>(lw.ffn_down_shexp->type))) {
                            upload_sh = true;
                            lb += tensor_bytes(lw.ffn_gate_shexp) + tensor_bytes(lw.ffn_up_shexp) + tensor_bytes(lw.ffn_down_shexp);
                        }
                        const GGUFTensorInfo* attn_tensors[] = {lw.wq, lw.wk, lw.wv, lw.wo};
                        const bool supported = std::all_of(std::begin(attn_tensors), std::end(attn_tensors), [](const GGUFTensorInfo* t) {
                            return t && bhrama_cuda::supports_ggml_type(static_cast<int>(t->type));
                        });
                        if (!supported || used > layer_budget || lb > layer_budget - used || aux_bytes > layer_budget - used - lb) break;
                        lw.d_wq = bhrama_cuda::alloc_and_upload(lw.wq->data, tensor_bytes(lw.wq));
                        lw.d_wk = bhrama_cuda::alloc_and_upload(lw.wk->data, tensor_bytes(lw.wk));
                        lw.d_wv = bhrama_cuda::alloc_and_upload(lw.wv->data, tensor_bytes(lw.wv));
                        lw.d_wo = bhrama_cuda::alloc_and_upload(lw.wo->data, tensor_bytes(lw.wo));
                        if (upload_sh) {
                            lw.d_ffn_gate_shexp = bhrama_cuda::alloc_and_upload(lw.ffn_gate_shexp->data, tensor_bytes(lw.ffn_gate_shexp));
                            lw.d_ffn_up_shexp   = bhrama_cuda::alloc_and_upload(lw.ffn_up_shexp->data, tensor_bytes(lw.ffn_up_shexp));
                            lw.d_ffn_down_shexp = bhrama_cuda::alloc_and_upload(lw.ffn_down_shexp->data, tensor_bytes(lw.ffn_down_shexp));
                        }
                        lw.d_attn_norm = upload_vec(lw.attn_norm_f32);
                        lw.d_ffn_norm  = upload_vec(lw.ffn_norm_f32);
                        lw.d_ffn_gate_inp   = upload_vec(lw.ffn_gate_inp_f32);
                        lw.d_ffn_gate_inp_b = upload_vec(lw.ffn_gate_inp_b_f32);
                        lw.d_q_norm = upload_vec(lw.q_norm_f32);
                        lw.d_k_norm = upload_vec(lw.k_norm_f32);
                        lw.d_bq = upload_vec(lw.bq_f32);
                        lw.d_bk = upload_vec(lw.bk_f32);
                        lw.d_bv = upload_vec(lw.bv_f32);
                        if (!lw.d_wq || !lw.d_wk || !lw.d_wv || !lw.d_wo || !lw.d_attn_norm || !lw.d_ffn_norm ||
                            !lw.d_ffn_gate_inp ||
                            (!lw.ffn_gate_inp_b_f32.empty() && !lw.d_ffn_gate_inp_b) ||
                            (upload_sh && (!lw.d_ffn_gate_shexp || !lw.d_ffn_up_shexp || !lw.d_ffn_down_shexp)) ||
                            (!lw.q_norm_f32.empty() && !lw.d_q_norm) || (!lw.k_norm_f32.empty() && !lw.d_k_norm) ||
                            (!lw.bq_f32.empty() && !lw.d_bq) || (!lw.bk_f32.empty() && !lw.d_bk) ||
                            (!lw.bv_f32.empty() && !lw.d_bv)) {
                            bhrama_cuda::free_device(lw.d_wq); lw.d_wq = nullptr;
                            bhrama_cuda::free_device(lw.d_wk); lw.d_wk = nullptr;
                            bhrama_cuda::free_device(lw.d_wv); lw.d_wv = nullptr;
                            bhrama_cuda::free_device(lw.d_wo); lw.d_wo = nullptr;
                            bhrama_cuda::free_device(lw.d_ffn_gate_shexp); lw.d_ffn_gate_shexp = nullptr;
                            bhrama_cuda::free_device(lw.d_ffn_up_shexp);   lw.d_ffn_up_shexp = nullptr;
                            bhrama_cuda::free_device(lw.d_ffn_down_shexp); lw.d_ffn_down_shexp = nullptr;
                            bhrama_cuda::free_device(lw.d_attn_norm); lw.d_attn_norm = nullptr;
                            bhrama_cuda::free_device(lw.d_ffn_norm);  lw.d_ffn_norm = nullptr;
                            bhrama_cuda::free_device(lw.d_q_norm); lw.d_q_norm = nullptr;
                            bhrama_cuda::free_device(lw.d_k_norm); lw.d_k_norm = nullptr;
                            bhrama_cuda::free_device(lw.d_bq); lw.d_bq = nullptr;
                            bhrama_cuda::free_device(lw.d_bk); lw.d_bk = nullptr;
                            bhrama_cuda::free_device(lw.d_bv); lw.d_bv = nullptr;
                            bhrama_cuda::free_device(lw.d_ffn_gate_inp); lw.d_ffn_gate_inp = nullptr;
                            bhrama_cuda::free_device(lw.d_ffn_gate_inp_b); lw.d_ffn_gate_inp_b = nullptr;
                            break;
                        }
                        used += lb + aux_bytes;
                        gpu_workspace_bytes += lb + aux_bytes;
                        ++gpu_layers_offloaded;
                    }
                }
                size_t out_b = tensor_bytes(output_weight);
                if (gpu_layers_offloaded == cfg.n_layer && bhrama_cuda::supports_ggml_type(static_cast<int>(output_weight->type)) && used + out_b <= layer_budget) {
                    d_output_weight = bhrama_cuda::alloc_and_upload(output_weight->data, out_b);
                    if (d_output_weight) {
                        used += out_b;
                        gpu_workspace_bytes += out_b;
                    }
                }
                if (cfg.is_moe && gpu_layers_offloaded > 0) {
                    if (used + extra_bytes <= budget) {
                        std::vector<float> zeros(batch_cap * static_cast<size_t>(cfg.n_embd), 0.0f);
                        std::vector<int32_t> z_idx(route_slots_cap, 0);
                        std::vector<float> z_w(route_slots_cap, 0.0f);
                        d_moe_accum   = bhrama_cuda::alloc_and_upload(zeros.data(), acc_bytes);
                        d_moe_out     = bhrama_cuda::alloc_and_upload(zeros.data(), out_vec_bytes);
                        d_moe_indices = bhrama_cuda::alloc_and_upload(z_idx.data(), idx_bytes);
                        d_moe_weights = bhrama_cuda::alloc_and_upload(z_w.data(), w_bytes);
                        d_moe_tok_idx = bhrama_cuda::alloc_and_upload(z_idx.data(), idx_bytes);
                        d_moe_w_idx   = bhrama_cuda::alloc_and_upload(z_idx.data(), idx_bytes);
                        h_moe_indices_pinned = static_cast<int32_t*>(bhrama_cuda::alloc_pinned(idx_bytes));
                        size_t max_slice = 0;
                        if (!layers.empty()) {
                            const auto& l0 = layers[0];
                            if (l0.ffn_gate_exps) {
                                max_slice = std::max({
                                    l0.ffn_gate_exps->row_bytes() * static_cast<size_t>(l0.ffn_gate_exps->ne1()),
                                    l0.ffn_up_exps->row_bytes()   * static_cast<size_t>(l0.ffn_up_exps->ne1()),
                                    l0.ffn_down_exps->row_bytes() * static_cast<size_t>(l0.ffn_down_exps->ne1())
                                });
                            } else if (!l0.ffn_gate_e.empty()) {
                                max_slice = std::max({
                                    tensor_bytes(l0.ffn_gate_e[0]),
                                    tensor_bytes(l0.ffn_up_e[0]),
                                    tensor_bytes(l0.ffn_down_e[0])
                                });
                            }
                        }
                        if (max_slice > 0) {
                            h_moe_stage_pinned = bhrama_cuda::alloc_pinned(max_slice);
                            if (h_moe_stage_pinned) h_moe_stage_bytes = max_slice;
                        }
                        if (d_moe_accum && d_moe_out && d_moe_indices && d_moe_weights &&
                            d_moe_tok_idx && d_moe_w_idx && h_moe_indices_pinned) {
                            used += extra_bytes;
                            gpu_workspace_bytes += extra_bytes;
                            moe_last_experts.assign(static_cast<size_t>(cfg.n_layer), {});
                        } else {
                            bhrama_cuda::free_device(d_moe_accum);   d_moe_accum = nullptr;
                            bhrama_cuda::free_device(d_moe_out);     d_moe_out = nullptr;
                            bhrama_cuda::free_device(d_moe_indices); d_moe_indices = nullptr;
                            bhrama_cuda::free_device(d_moe_weights); d_moe_weights = nullptr;
                            bhrama_cuda::free_device(d_moe_tok_idx); d_moe_tok_idx = nullptr;
                            bhrama_cuda::free_device(d_moe_w_idx);   d_moe_w_idx = nullptr;
                            bhrama_cuda::free_pinned(h_moe_indices_pinned); h_moe_indices_pinned = nullptr;
                            bhrama_cuda::free_pinned(h_moe_stage_pinned); h_moe_stage_pinned = nullptr;
                            h_moe_stage_bytes = 0;
                        }
                    }
                    if (!d_moe_accum) {
                        err = "Cannot allocate MoE routing buffers. Free GPU memory or select CPU.";
                        return false;
                    }
                    size_t exp_budget = budget > used ? (budget - used) : 0;
                    if (const char* env_mb = std::getenv("BHRAMA_MOE_EXPERT_VRAM_MB")) {
                        const size_t cap = static_cast<size_t>(std::max(0, std::atoi(env_mb))) * 1024ull * 1024ull;
                        exp_budget = std::min(exp_budget, cap);
                    }
                    moe_vram_cache.configure(d_moe_accum && d_moe_out ? exp_budget : 0);
                    if(use_pipeline)flash_kv_cfg.lookahead.reserve+=moe_vram_cache.budget_bytes();
                }
            }
            if (gpu_layers_offloaded == 0 && !d_weight_tile) {
                bhrama_cuda::free_device(d_output_norm); d_output_norm = nullptr;
                bhrama_cuda::free_device(d_rope_cos); d_rope_cos = nullptr;
                bhrama_cuda::free_device(d_rope_sin); d_rope_sin = nullptr;
                bhrama_cuda::free_scratch();
                gpu_workspace_bytes = 0;
            }
            if (load_mode == "auto" || load_mode == "gpu") {
                resolved_mode = (gpu_layers_offloaded == cfg.n_layer && d_output_weight) ? "gpu" : "cpu+ram+ssd+gpu";
            }
        }
#else
        (void)want_gpu;
#endif
        if (stream_cuda && !d_weight_tile) {
            err = "--weight-stream-cuda requires CUDA, GPU offload and sufficient free VRAM";
            return false;
        }
        // CPU placement must not silently promote KV or upload queries. An
        // explicit CUDA attention request remains independent of weight placement.
        flash_kv_cfg.allow_cuda = attention_mode == AttentionExecutionMode::CUDA ||
                                  gpu_layers_offloaded > 0 || stream_cuda;
        if (stream_budget) {
            try {
                projection_cache = std::make_unique<weights::ProjectionCache>(
                    cache_budget, weights::ProjectionCache::Policy::Fixed);
                uint8_t* staging = nullptr;
#ifdef BHRAMA_USE_CUDA
                if (stream_cuda && weight_mode != weights::WeightMode::Sync) {
                    weight_pool = std::make_unique<weights::PinnedPool>(
                        stream_budget, weight_mode != weights::WeightMode::Async);
                    staging = weight_pool->data();
                    if (weight_mode >= weights::WeightMode::Async) {
                        try {
                            weight_pipeline = std::make_unique<weights::WeightPipeline>(weight_timing, true);
                        } catch (const std::runtime_error&) {
                            cudaGetLastError();
                            std::cerr << "Weight copy stream unavailable, using synchronous uploads\n";
                        }
                    }
                }
#endif
                weight_stream = std::make_unique<weights::WeightStream>(model_path, stream_budget, false, staging);
#ifdef BHRAMA_USE_CUDA
                if (weight_pipeline)
                    weight_stream->coordinate([this](size_t slot){weight_pipeline->release_host(slot);}, nullptr);
#endif
                if (weight_stream->file_size() != gguf.file_size()) {
                    err = "GGUF size changed during load";
                    return false;
                }
            } catch (const std::exception& ex) {
                err = ex.what();
                return false;
            }
        } else if (gpu_layers_offloaded < cfg.n_layer) {
            // Prefetch RAM-resident pages for smoother CPU/hybrid/SSD-tiered execution
            if (resolved_mode == "cpu+ram" || resolved_mode == "cpu+ram+gpu") {
                prefetch_memory_range(gguf.raw_base(), gguf.file_size());
            } else if (resolved_mode == "cpu+ram+ssd+gpu") {
                // Warm first 512 MiB (embeddings + hot layers) without saturating RAM
                size_t warm_bytes = std::min<size_t>(gguf.file_size(), 512ull * 1024 * 1024);
                prefetch_memory_range(gguf.raw_base(), warm_bytes);
            }
        }
        const auto* mode = std::getenv("BHRAMA_DESKTOP_LATENCY");
        const std::string_view experiment = mode ? mode : "";
        mapped_moe = cfg.is_moe && weight_stream && !stream_cuda && !cache_budget &&
            (experiment=="hybrid2" || experiment=="hybrid4" || experiment=="mapped" || experiment=="blocks" || experiment=="grouped" || experiment=="full");
        if (mapped_moe && cfg.architecture == architecture::ModelArchitecture::Qwen3Moe &&
            gpu_layers_offloaded > 0 && gpu_layers_offloaded < cfg.n_layer &&
            flash_kv_cfg.enabled && !flash_kv_cfg.lookahead.enabled && !flash_kv_cfg.selection_budget &&
            !flash_kv_cfg.selection_percent && capacity > 1) {
            hybrid_rows = std::min(capacity, experiment=="hybrid4" ? 4 : experiment=="hybrid2" ? 2 : 1);
        }
        const char* reuse_flag = std::getenv("BHRAMA_REUSE_EXPERT_BUFFERS");
        reuse_expert_buffers = mapped_moe && reuse_flag && std::string_view(reuse_flag)=="1";
        const char* sums_flag = std::getenv("BHRAMA_DECODE_Q4_SUMS");
        decode_sums = mapped_moe && sums_flag && std::string_view(sums_flag)=="1";
        block_reads = mapped_moe && experiment=="blocks" && flash_kv_cfg.enabled && flash_kv_cfg.block_size_tokens > 0;
        group_cpu_moe = mapped_moe && (experiment=="grouped" || experiment=="full");
        trim_forwards = mapped_moe && experiment=="full";
        if (latency::path())
            std::ofstream(latency::path(),std::ios::app) << "{\"load_ms\":" << mapping_ms
                << ",\"init_ms\":" << latency::elapsed(mapping_start)-mapping_ms
                << ",\"cache_hit\":" << (cache_loaded_from_ssd ? 1 : 0)
                << ",\"gpu_layers\":" << gpu_layers_offloaded << "}\n";
        return true;
    }

    struct KVCache {
        int max_seq = 0;
        int kv_dim = 0;
        int n_layer = 0;
        int block_size = 16;
        std::unique_ptr<bhrama::flash_kv::IKVCacheStorage> storage;

        void init(const ModelConfig& c, const bhrama::flash_kv::BhramaFlashKVConfig& fcfg = {}) {
            const int new_kv_dim = c.n_head_kv * c.head_dim;
            if (storage && max_seq == c.max_seq_len && kv_dim == new_kv_dim && n_layer == c.n_layer) {
                return;
            }
            max_seq = c.max_seq_len;
            kv_dim = new_kv_dim;
            n_layer = c.n_layer;
            auto effective_cfg = fcfg;
            if (effective_cfg.enabled && effective_cfg.vram_budget_bytes == 0)
                effective_cfg.vram_budget_bytes = 256ull * 1024 * 1024;
            block_size = effective_cfg.enabled ? std::max(1, effective_cfg.block_size_tokens) : std::max(1, max_seq);
            if (effective_cfg.enabled) {
                storage = std::make_unique<bhrama::flash_kv::FlashKVCacheStorage>(effective_cfg);
            } else {
                storage = std::make_unique<bhrama::flash_kv::ContiguousKVCacheStorage>();
            }
            if (!storage->initialize(n_layer, max_seq, kv_dim)) throw std::runtime_error("KV initialization failed");
        }
        void reset() {
            if (storage) storage->reset();
            storage.reset();
            max_seq = 0;
            kv_dim = 0;
            n_layer = 0;
        }
        float* k_ptr(int layer, int pos) {
            return storage ? storage->k_ptr_for_write(layer, pos) : nullptr;
        }
        float* v_ptr(int layer, int pos) {
            return storage ? storage->v_ptr_for_write(layer, pos) : nullptr;
        }
        const float* k_ptr_read(int layer, int pos) const {
            auto ptr = storage->k_ptr_for_read(layer, pos);
            if (!ptr) throw std::runtime_error("Missing key");
            return ptr;
        }
        const float* v_ptr_read(int layer, int pos) const {
            auto ptr = storage->v_ptr_for_read(layer, pos);
            if (!ptr) throw std::runtime_error("Missing value");
            return ptr;
        }
        bool acquire(int layer, int token_start) {
            return storage ? storage->acquire_block(layer, token_start) : false;
        }
        void release(int layer, int token_start) {
            if (storage) storage->release_block(layer, token_start);
        }
    };

    struct ForwardScratch {
        std::vector<float> x, xb, xb2, q, att, hb, hb2, logits, gpu_att;
        std::vector<float> moe_hb, moe_hb2, moe_exp_out, moe_accum;
        std::vector<float> group_hidden, group_outputs;
        moe::RoutingResult moe_routes;
        moe::RoutingScratch moe_routing_scratch;
        moe::MoeDispatchPlan moe_plan;
        moe::DispatchScratch moe_dispatch_scratch;
        void ensure(const ModelConfig& c) {
            if (static_cast<int>(x.size()) != c.n_embd) x.resize(c.n_embd);
            if (static_cast<int>(xb.size()) != c.n_embd) xb.resize(c.n_embd);
            if (static_cast<int>(xb2.size()) != c.q_dim) xb2.resize(c.q_dim);
            if (static_cast<int>(q.size()) != c.q_dim) q.resize(c.q_dim);
            if (static_cast<int>(att.size()) != c.max_seq_len) att.resize(c.max_seq_len);
            if (static_cast<int>(hb.size()) != c.n_ff) hb.resize(c.n_ff);
            if (static_cast<int>(hb2.size()) != c.n_ff) hb2.resize(c.n_ff);
            if (static_cast<int>(logits.size()) != c.n_vocab) logits.resize(c.n_vocab);
            if (static_cast<int>(gpu_att.size()) != c.q_dim) gpu_att.resize(c.q_dim);
            if (c.is_moe) {
                const int max_exp_ff = std::max(c.n_ff_exp, c.n_ff_shexp);
                if (static_cast<int>(moe_hb.size()) != max_exp_ff) moe_hb.resize(max_exp_ff);
                if (static_cast<int>(moe_hb2.size()) != max_exp_ff) moe_hb2.resize(max_exp_ff);
                if (static_cast<int>(moe_exp_out.size()) != c.n_embd) moe_exp_out.resize(c.n_embd);
                if (static_cast<int>(moe_accum.size()) != c.n_embd) moe_accum.resize(c.n_embd);
            }
        }
    };

    mutable std::mutex kv_cache_mtx_;
    mutable KVCache cached_kv_;
    mutable std::vector<int> cached_tokens_;
    mutable std::vector<float> cached_logits_;
    mutable ForwardScratch scratch_;
#ifdef BHRAMA_CPU_DIAGNOSTICS
    mutable uint64_t diag_gemv_calls_ = 0;
    mutable uint64_t diag_gemv_wall_ns_ = 0;
    mutable uint64_t diag_attention_calls_ = 0;
    mutable uint64_t diag_attention_wall_ns_ = 0;
    std::chrono::steady_clock::time_point diag_request_start_{};
    uint64_t diag_request_cpu_start_100ns_ = 0;
#endif

    void matmul(float* out, const GGUFTensorInfo* w, const float* x, void* d_w = nullptr, bool allow_tile = false, bool reuse = false) const {
        const int64_t rows = w->ne1();
        const int64_t cols = w->ne0();
#ifdef BHRAMA_USE_CUDA
        if (d_w && bhrama_cuda::matmul_vec(d_w, static_cast<int>(w->type), rows, cols, w->row_bytes(), x, out)) {
            return;
        }
#else
        (void)d_w;
#endif
#ifdef BHRAMA_CPU_DIAGNOSTICS
        const auto gemv_start = std::chrono::steady_clock::now();
#endif
        const auto stride = w->row_bytes();
        const auto mat_start = latency::active ? latency::Clock::now() : latency::Clock::time_point{};
        const auto prev_compute = latency::active ? latency::active->cpu_compute : 0.;
        auto compute = [&](size_t first, size_t count, const uint8_t* data) {
            latency::Span timer(&latency::Stages::cpu_compute);
#ifdef BHRAMA_USE_CUDA
            if (allow_tile && d_weight_tile) {
                // A cache hit can supply a full matrix, larger than the device tile.
                const size_t capacity_rows = weight_stream->tile_bytes()/stride;
                if (!capacity_rows) throw std::runtime_error("CUDA weight tile too small");
                for (size_t i=0; i<count; i+=capacity_rows) {
                    const size_t n = std::min(capacity_rows, count-i);
                    // matmul_vec returns only after the output download. Its single
                    // scratch tile is therefore free on entry to the next iteration.
                    const auto* src = data + i*stride;
                    if (weight_pipeline)
                        weight_pipeline->copy(d_weight_tile, src, n*stride, weight_stream->slot_of(src));
                    else if (!bhrama_cuda::upload_weight_tile(d_weight_tile, src, n*stride))
                        throw std::runtime_error("CUDA streamed upload failed on " + w->name);
                    if (!bhrama_cuda::matmul_vec(d_weight_tile, int(w->type), n, cols, stride, x, out+first+i))
                        throw std::runtime_error("CUDA streamed GEMV failed on " + w->name);
                    streamed_cuda_bytes += n*stride;
                }
                return;
            }
#endif
            if (latency::active) latency::active->cpu_bytes += count*stride;
            if (reuse && w->type==GGMLType::Q4_K) {
                if (const float* sums=prepare_q4_sums(q4_scratch,x,cols)) {
                    pool.parallel_for(count, [&](int64_t r0, int64_t r1) {
                        for (int64_t r=r0; r<r1; ++r)
                            out[first+r]=vec_dot_row<true>(data+r*stride,w->type,x,cols,sums);
                    });
                    return;
                }
            }
            pool.parallel_for(count, [&](int64_t r0, int64_t r1) {
                for (int64_t r = r0; r < r1; ++r)
                    out[first+r] = vec_dot_row(data + r*stride, w->type, x, cols);
            });
        };
        // The GGUF mapping is owned for the entire inference session. Let
        // Windows page in the identical validated rows without a staging copy.
        if (weight_stream && !mapped_moe)
            projection_cache->project(*weight_stream, w->data - gguf.raw_base(), stride, rows, compute);
        else
            compute(0, rows, w->data);
        if (auto* spans = latency::active)
            spans->weight_read += latency::elapsed(mat_start)-(spans->cpu_compute-prev_compute);
#ifdef BHRAMA_CPU_DIAGNOSTICS
        diag_gemv_wall_ns_ += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - gemv_start).count());
        ++diag_gemv_calls_;
#endif
    }

#ifdef BHRAMA_CPU_DIAGNOSTICS
    void reset_cpu_diagnostics() {
        diag_gemv_calls_ = diag_gemv_wall_ns_ = 0;
        diag_attention_calls_ = diag_attention_wall_ns_ = 0;
        pool.reset_diagnostics();
        diag_request_start_ = std::chrono::steady_clock::now();
        diag_request_cpu_start_100ns_ = cpu_diag_process_time_100ns();
    }

    void reset_inference_cache_for_diagnostics() {
        std::lock_guard<std::mutex> lock(kv_cache_mtx_);
        cached_tokens_.clear();
        cached_logits_.clear();
        cached_kv_.reset();
    }

    void print_cpu_diagnostics(std::ostream& out) const {
        const double request_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - diag_request_start_).count();
        const uint64_t cpu_now = cpu_diag_process_time_100ns();
        const double request_cpu_ms = cpu_now >= diag_request_cpu_start_100ns_
            ? static_cast<double>(cpu_now - diag_request_cpu_start_100ns_) / 10000.0 : 0.0;
        uint64_t worker_work_ns = 0, worker_idle_ns = 0, worker_tasks = 0;
        uint64_t worker_idle_spins = 0, worker_idle_sleeps = 0, invalid_partitions = 0;
        out << "CPU_DIAGNOSTICS {\"threads_requested\":" << n_threads
            << ",\"pool_threads_expected\":" << pool.diagnostic_expected_threads()
            << ",\"pool_size_after_resize\":" << pool.size()
            << ",\"max_concurrent_pool_tasks\":" << pool.diagnostic_max_active()
            << ",\"gemv_calls\":" << diag_gemv_calls_
            << ",\"gemv_wall_ms\":" << (diag_gemv_wall_ns_ / 1.0e6)
            << ",\"attention_calls\":" << diag_attention_calls_
            << ",\"attention_wall_ms\":" << (diag_attention_wall_ns_ / 1.0e6)
            << ",\"request_wall_ms\":" << request_wall_ms
            << ",\"request_process_cpu_ms\":" << request_cpu_ms
            << ",\"request_process_cpu_util_pct\":" << (request_wall_ms > 0 ? request_cpu_ms / request_wall_ms * 100.0 : 0.0)
            << ",\"pool_dispatches\":" << pool.diagnostic_dispatches()
            << ",\"pool_inline_calls\":" << pool.diagnostic_inline_calls()
            << ",\"pool_dispatch_wall_ms\":" << (pool.diagnostic_dispatch_wall_ns() / 1.0e6)
            << ",\"caller_work_ms\":" << (pool.diagnostic_caller_work_ns() / 1.0e6)
            << ",\"caller_sync_wait_ms\":" << (pool.diagnostic_sync_wait_ns() / 1.0e6)
            << ",\"workers\":[";
        const auto& workers = pool.diagnostic_workers();
        for (size_t i = 1; i < workers.size(); ++i) {
            if (i > 1) out << ',';
            const auto& w = workers[i];
            worker_work_ns += w.work_ns;
            worker_idle_ns += w.idle_ns;
            worker_tasks += w.tasks;
            worker_idle_spins += w.idle_spins;
            worker_idle_sleeps += w.idle_sleeps;
            invalid_partitions += w.invalid_partitions;
            out << "{\"tid\":" << i << ",\"captured_threads\":" << w.captured_threads
                << ",\"tasks\":" << w.tasks
                << ",\"work_ms\":" << (w.work_ns / 1.0e6)
                << ",\"idle_wait_ms\":" << (w.idle_ns / 1.0e6)
                << ",\"idle_spins\":" << w.idle_spins
                << ",\"idle_sleeps\":" << w.idle_sleeps
                << ",\"invalid_partitions\":" << w.invalid_partitions << '}';
        }
        out << "],\"worker_tasks_total\":" << worker_tasks
            << ",\"worker_work_ms_total\":" << (worker_work_ns / 1.0e6)
            << ",\"worker_idle_wait_ms_total\":" << (worker_idle_ns / 1.0e6)
            << ",\"worker_idle_spins_total\":" << worker_idle_spins
            << ",\"worker_idle_sleeps_total\":" << worker_idle_sleeps
            << ",\"invalid_partitions_total\":" << invalid_partitions << "}\n";
    }

    void run_cpu_kernel_benchmark(int repetitions, int iterations, bool force_scalar) {
        const GGUFTensorInfo* w = layers.empty() ? nullptr : layers.front().w_gate;
        if (!w) {
            std::cerr << "CPU_KERNEL_BENCH_ERROR no gate matrix loaded\n";
            return;
        }
        repetitions = std::max(1, repetitions);
        iterations = std::max(1, iterations);
        const int64_t cols = w->ne0();
        const int64_t rows = w->ne1();
        std::vector<float> x(static_cast<size_t>(cols));
        std::vector<float> out(static_cast<size_t>(rows));
        for (int64_t i = 0; i < cols; ++i) {
            x[static_cast<size_t>(i)] = std::sin(static_cast<float>(i + 1) * 0.0017f) * 0.5f;
        }

        g_cpu_diag_force_scalar.store(force_scalar, std::memory_order_relaxed);
        for (int i = 0; i < 2; ++i) matmul(out.data(), w, x.data());

        std::vector<float> reference(static_cast<size_t>(rows));
        g_cpu_diag_force_scalar.store(!force_scalar, std::memory_order_relaxed);
        matmul(reference.data(), w, x.data());
        g_cpu_diag_force_scalar.store(force_scalar, std::memory_order_relaxed);
        reset_cpu_diagnostics();

        std::vector<double> samples_ms;
        samples_ms.reserve(static_cast<size_t>(repetitions));
        for (int r = 0; r < repetitions; ++r) {
            const auto start = std::chrono::steady_clock::now();
            for (int it = 0; it < iterations; ++it) matmul(out.data(), w, x.data());
            const auto done = std::chrono::steady_clock::now();
            samples_ms.push_back(std::chrono::duration<double, std::milli>(done - start).count() / iterations);
        }

        double max_abs = 0.0, sum_sq = 0.0;
        for (int64_t i = 0; i < rows; ++i) {
            const double d = static_cast<double>(out[static_cast<size_t>(i)]) - reference[static_cast<size_t>(i)];
            max_abs = std::max(max_abs, std::abs(d));
            sum_sq += d * d;
        }
        std::vector<double> sorted = samples_ms;
        std::sort(sorted.begin(), sorted.end());
        const double mean = std::accumulate(samples_ms.begin(), samples_ms.end(), 0.0) / samples_ms.size();
        const double median = sorted[sorted.size() / 2];
        const double rms = rows > 0 ? std::sqrt(sum_sq / rows) : 0.0;

        std::cerr << std::setprecision(9)
                  << "CPU_KERNEL_BENCH {\"tensor\":\"" << w->name
                  << "\",\"ggml_type\":" << static_cast<int>(w->type)
                  << ",\"rows\":" << rows << ",\"cols\":" << cols
                  << ",\"threads\":" << n_threads
                  << ",\"simd\":" << (force_scalar ? "false" : "true")
                  << ",\"warmup_calls\":2,\"iterations_per_repetition\":" << iterations
                  << ",\"samples_ms_per_gemv\":[";
        for (size_t i = 0; i < samples_ms.size(); ++i) {
            if (i) std::cerr << ',';
            std::cerr << samples_ms[i];
        }
        std::cerr << "],\"mean_ms\":" << mean << ",\"median_ms\":" << median
                  << ",\"max_abs_diff_vs_other_kernel\":" << max_abs
                  << ",\"rms_diff_vs_other_kernel\":" << rms << "}\n";
        print_cpu_diagnostics(std::cerr);
        g_cpu_diag_force_scalar.store(false, std::memory_order_relaxed);
    }
#endif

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

    static void print_prefetch(const KVCache& cache) {
        auto* flash = dynamic_cast<bhrama::flash_kv::FlashKVCacheStorage*>(cache.storage.get());
        if (!flash || !flash->config().prefetch_stats) return;
        auto p = flash->prefetch_statistics();
        if(flash->config().lookahead.enabled)flash->pipeline_report(std::cerr);
        if(flash->config().lookahead.enabled)flash->lookahead_metrics().report(std::cerr);
        p.report(std::cerr);
        auto st = flash->get_statistics();
        std::cerr << "PREFETCH attempts=" << p.attempted << " queued=" << p.total_requests
                  << " resident=" << p.resident << " duplicates=" << p.duplicate_requests_avoided
                  << " cancelled=" << p.cancelled_prefetches << " failed=" << p.failed_prefetches
                  << " rejected=" << p.rejected << " reads=" << p.reads << " read_bytes=" << p.ssd_bytes_loaded
                  << " read_ms=" << p.read_ms << " staging_ms=" << p.staging_ms
                  << " transfers=" << p.transfers << " transfer_bytes=" << p.vram_bytes_staged
                  << " all_kv_h2d_ms=" << p.transfer_ms << " inflight=" << p.inflight << " peak=" << p.peak_inflight
                  << " transfer_failures=" << p.transfer_failures << " useful=" << p.useful_prefetches
                  << " wasted=" << p.wasted_prefetches << " demand=" << p.demand << " late=" << p.late
                  << " blocked_ssd_ms=" << p.blocked_ssd_ms << " blocked_h2d_ms=" << p.blocked_h2d_ms
                  << " kv_wait_ms=" << st.staging_ms << " lookups=" << st.lookups << " hits=" << st.hits << "\n";
    }

    mutable double attention_wall_ms = 0;
    mutable std::ofstream checkpoints;
    bool capture(int pos, const float* data, int n, bool device = false) const {
        if (!checkpoints.is_open() || (pos != 0 && pos != 15 && pos != 16 && pos != 63)) return true;
#ifdef BHRAMA_USE_CUDA
        std::vector<float> tmp;
        if (device) {
            tmp.resize(n);
            if (!bhrama_cuda::download(tmp.data(), data, n)) throw std::runtime_error("checkpoint copy");
            data = tmp.data();
        }
#endif
        checkpoints.write(reinterpret_cast<const char*>(&n), sizeof(n));
        checkpoints.write(reinterpret_cast<const char*>(data), sizeof(float)*n);
        if (!checkpoints) throw std::runtime_error("checkpoint write");
        return true;
    }

    struct RetryChunk {};
    mutable std::vector<float> prompt_rows;
    mutable double write_ms=0, attention_kernel_ms=0;
    void forward_into(int token, int pos, KVCache& cache, ForwardScratch& s,
                      const int* rows=nullptr, int batch=1, bool cpu=false, bool final=true, bool last_prompt=false) const {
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

        if (batch>1) {
            prompt_rows.resize(size_t(batch)*dim);
            x = prompt_rows.data();
            for (int i=0;i<batch;++i)
                dequantize_row(tok_embd->row_ptr(rows[i]),tok_embd->type,x+size_t(i)*dim,dim);
        } else dequantize_row(tok_embd->row_ptr(token), tok_embd->type, x, dim);
        capture(pos, x, dim);

#ifdef BHRAMA_USE_CUDA
        bool activation_on_device = false;
        if (!cpu && gpu_layers_offloaded > 0) {
            auto* d_x = static_cast<float*>(bhrama_cuda::activation_buffer(bhrama_cuda::ActivationSlot::X));
            activation_on_device = d_x && bhrama_cuda::upload(d_x, x, size_t(batch)*dim);
            if (!activation_on_device) throw std::runtime_error("Failed to upload token activation to CUDA workspace");
        }
#endif

        auto* predictor = flash_kv_cfg.enable_prefetch ?
            dynamic_cast<bhrama::flash_kv::FlashKVCacheStorage*>(cache.storage.get()) : nullptr;
        for (int l = 0; l < cfg.n_layer; ++l) {
            latency::Span attn_span(&latency::Stages::attention);
            if (predictor) predictor->schedule(l, pos, attention_mode == AttentionExecutionMode::CPU ? 0 : gpu_layers_offloaded,
                                              !rows && gpu_layers_offloaded==cfg.n_layer);
            const auto& lw = layers[l];
#ifdef BHRAMA_USE_CUDA
            if (activation_on_device && l < gpu_layers_offloaded) {
                auto* d_x = static_cast<float*>(bhrama_cuda::activation_buffer(bhrama_cuda::ActivationSlot::X));
                auto* d_xb = static_cast<float*>(bhrama_cuda::activation_buffer(bhrama_cuda::ActivationSlot::XB));
                auto* d_xb2 = static_cast<float*>(bhrama_cuda::activation_buffer(bhrama_cuda::ActivationSlot::XB2));
                auto* d_q = static_cast<float*>(bhrama_cuda::activation_buffer(bhrama_cuda::ActivationSlot::Q));
                auto* d_k = static_cast<float*>(bhrama_cuda::activation_buffer(bhrama_cuda::ActivationSlot::K));
                auto* d_v = static_cast<float*>(bhrama_cuda::activation_buffer(bhrama_cuda::ActivationSlot::V));
                auto* d_hb = static_cast<float*>(bhrama_cuda::activation_buffer(bhrama_cuda::ActivationSlot::HB));
                auto* d_hb2 = static_cast<float*>(bhrama_cuda::activation_buffer(bhrama_cuda::ActivationSlot::HB2));
                bool ok = bhrama_cuda::rms_norm_device(d_xb, d_x, static_cast<const float*>(lw.d_attn_norm), dim, batch, cfg.rms_eps) &&
                    capture(pos, d_xb, dim, true) &&
                    bhrama_cuda::matmul_vec_device(lw.d_wq, static_cast<int>(lw.wq->type), cfg.q_dim, dim, lw.wq->row_bytes(), d_xb, d_q,batch) &&
                    bhrama_cuda::matmul_vec_device(lw.d_wk, static_cast<int>(lw.wk->type), kv_dim, dim, lw.wk->row_bytes(), d_xb, d_k,batch) &&
                    bhrama_cuda::matmul_vec_device(lw.d_wv, static_cast<int>(lw.wv->type), kv_dim, dim, lw.wv->row_bytes(), d_xb, d_v,batch);
                capture(pos, d_q, q_dim, true);
                capture(pos, d_k, kv_dim, true);
                capture(pos, d_v, kv_dim, true);
                if (ok && lw.d_bq) ok = bhrama_cuda::add_bias_device(d_q, static_cast<const float*>(lw.d_bq), static_cast<size_t>(q_dim),batch);
                if (ok && lw.d_bk) ok = bhrama_cuda::add_bias_device(d_k, static_cast<const float*>(lw.d_bk), static_cast<size_t>(kv_dim),batch);
                if (ok && lw.d_bv) ok = bhrama_cuda::add_bias_device(d_v, static_cast<const float*>(lw.d_bv), static_cast<size_t>(kv_dim),batch);
                if (ok && lw.d_q_norm) ok = bhrama_cuda::rms_norm_device(d_q, d_q, static_cast<const float*>(lw.d_q_norm), cfg.head_dim, batch*cfg.n_head, cfg.rms_eps);
                if (ok && lw.d_k_norm) ok = bhrama_cuda::rms_norm_device(d_k, d_k, static_cast<const float*>(lw.d_k_norm), cfg.head_dim, batch*cfg.n_head_kv, cfg.rms_eps);
                const int half = cfg.head_dim / 2;
                const auto* d_cos = static_cast<const float*>(d_rope_cos) + static_cast<size_t>(pos) * half;
                const auto* d_sin = static_cast<const float*>(d_rope_sin) + static_cast<size_t>(pos) * half;
                if (ok) ok = bhrama_cuda::rope_device(d_q, d_cos, d_sin, cfg.n_head, cfg.head_dim, cfg.neox_rope,batch) &&
                             bhrama_cuda::rope_device(d_k, d_cos, d_sin, cfg.n_head_kv, cfg.head_dim, cfg.neox_rope,batch);
                capture(pos, d_q, q_dim, true);
                capture(pos, d_k, kv_dim, true);

                auto* flash = dynamic_cast<bhrama::flash_kv::FlashKVCacheStorage*>(cache.storage.get());
                auto attention_start = std::chrono::steady_clock::now();
                bhrama::cuda_attention::AttentionTiming timing{};
                bool direct = ok && flash && attention_mode != AttentionExecutionMode::CPU &&
                    flash->run_cuda_attention(l, d_q, cfg.n_head, cfg.n_head_kv, cfg.head_dim,
                                              pos+batch, d_xb2, rows && prefill_stats ? &timing : nullptr, d_k, d_v,batch,
                                              !rows && gpu_layers_offloaded==cfg.n_layer, last_prompt);
                if (rows) {
                    write_ms += timing.write_ms;
                    attention_kernel_ms += timing.kernel_ms;
                }
                if (!direct && batch>1) {
                    if (!ok) throw std::runtime_error("CUDA batched projection failed");
                    throw RetryChunk{};
                }
                if (!direct) {
                    float* k_dst = cache.k_ptr(l, pos);
                    float* v_dst = cache.v_ptr(l, pos);
                    const bool kv_acquired = ok && k_dst && v_dst && cache.acquire(l, pos);
                    if (ok) ok = kv_acquired &&
                        bhrama_cuda::download(q, d_q, static_cast<size_t>(q_dim)) &&
                        bhrama_cuda::download(k_dst, d_k, static_cast<size_t>(kv_dim)) &&
                        bhrama_cuda::download(v_dst, d_v, static_cast<size_t>(kv_dim));
                    if (kv_acquired) cache.release(l, pos);
                    if (!ok) throw std::runtime_error("CUDA projection/activation pipeline failed in layer " + std::to_string(l));

                    std::fill(s.xb2.begin(), s.xb2.end(), 0.0f);
                    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
                    const int blk_sz = std::max(1, cache.block_size);
                    for (int h = 0; h < cfg.n_head; ++h) {
                        const float* qh = q + h * cfg.head_dim;
                        const int kv_h = h / kv_mul;
                        float max_att = -std::numeric_limits<float>::infinity();
                        for (int t0 = 0; t0 <= pos; t0 += blk_sz) {
                            if (!cache.acquire(l, t0)) throw std::runtime_error("KV block restore failed");
                            const int t1 = std::min(pos + 1, t0 + blk_sz);
                            const float* base = block_reads ? cache.k_ptr_read(l, t0) : nullptr;
                            for (int t = t0; t < t1; ++t) {
                                const float* kh = (base ? base + size_t(t - t0) * kv_dim : cache.k_ptr_read(l,t)) + kv_h * cfg.head_dim;
                                float score = 0.0f;
                                for (int i = 0; i < cfg.head_dim; ++i) score += qh[i] * kh[i];
                                score *= inv_sqrt_hd;
                                att[t] = score;
                                max_att = std::max(max_att, score);
                            }
                            cache.release(l, t0);
                        }
                        float sum_exp = 0.0f;
                        for (int t = 0; t <= pos; ++t) { att[t] = std::exp(att[t] - max_att); sum_exp += att[t]; }
                        const float inv_sum = 1.0f / sum_exp;
                        float* out_h = s.xb2.data() + h * cfg.head_dim;
                        for (int t0 = 0; t0 <= pos; t0 += blk_sz) {
                            if (!cache.acquire(l, t0)) throw std::runtime_error("KV block restore failed");
                            const int t1 = std::min(pos + 1, t0 + blk_sz);
                            const float* base = block_reads ? cache.v_ptr_read(l, t0) : nullptr;
                            for (int t = t0; t < t1; ++t) {
                                const float a = att[t] * inv_sum;
                                const float* vh = (base ? base + size_t(t - t0) * kv_dim : cache.v_ptr_read(l,t)) + kv_h * cfg.head_dim;
                                for (int i = 0; i < cfg.head_dim; ++i) out_h[i] += a * vh[i];
                            }
                            cache.release(l, t0);
                        }
                    }
                }

                attention_wall_ms += std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now()-attention_start).count();
                ok = (direct || bhrama_cuda::upload(d_xb2, s.xb2.data(), static_cast<size_t>(q_dim))) &&
                    capture(pos, d_xb2, q_dim, true) &&
                    bhrama_cuda::matmul_vec_device(lw.d_wo, static_cast<int>(lw.wo->type), dim, q_dim, lw.wo->row_bytes(), d_xb2, d_xb,batch) &&
                    capture(pos, d_xb, dim, true) &&
                    bhrama_cuda::add_device(d_x, d_x, d_xb, size_t(batch)*dim) &&
                    capture(pos, d_x, dim, true) &&
                    bhrama_cuda::rms_norm_device(d_xb, d_x, static_cast<const float*>(lw.d_ffn_norm), dim, batch, cfg.rms_eps) &&
                    capture(pos, d_xb, dim, true);
                if (!ok) throw std::runtime_error("CUDA attention/FFN-norm pipeline failed in layer " + std::to_string(l));
                if (!cfg.is_moe) {
                    ok = bhrama_cuda::matmul_vec_device(lw.d_w_gate, static_cast<int>(lw.w_gate->type), cfg.n_ff, dim, lw.w_gate->row_bytes(), d_xb, d_hb,batch) &&
                        capture(pos, d_hb, cfg.n_ff, true) &&
                        bhrama_cuda::matmul_vec_device(lw.d_w_up, static_cast<int>(lw.w_up->type), cfg.n_ff, dim, lw.w_up->row_bytes(), d_xb, d_hb2,batch) &&
                        capture(pos, d_hb2, cfg.n_ff, true) &&
                        bhrama_cuda::silu_mul_device(d_hb, d_hb2, size_t(batch)*cfg.n_ff) &&
                        capture(pos, d_hb, cfg.n_ff, true) &&
                        bhrama_cuda::matmul_vec_device(lw.d_w_down, static_cast<int>(lw.w_down->type), dim, cfg.n_ff, lw.w_down->row_bytes(), d_hb, d_xb,batch) &&
                        capture(pos, d_xb, dim, true) &&
                        bhrama_cuda::add_device(d_x, d_x, d_xb, size_t(batch)*dim);
                    if (!ok) throw std::runtime_error("CUDA FFN/residual pipeline failed in layer " + std::to_string(l));
                } else {
                    attn_span.end();
                    // Preserve the sequential router and reduction order for hybrid rows.
                    const auto run_routes = [&](float* d_x, float* d_xb, int batch) {
                    latency::Span route_span(&latency::Stages::routing);
                    auto* d_acc = static_cast<float*>(d_moe_accum);
                    auto* d_out = static_cast<float*>(d_moe_out);
                    auto* d_idx = static_cast<int32_t*>(d_moe_indices);
                    auto* d_w   = static_cast<float*>(d_moe_weights);
                    if (!d_acc || !d_out || !d_idx || !d_w || !h_moe_indices_pinned || !lw.d_ffn_gate_inp) {
                        const char* missing = !d_acc ? "accumulator" : !d_out ? "output" : !d_idx ? "indices" :
                            !d_w ? "weights" : !h_moe_indices_pinned ? "pinned indices" : "router";
                        throw std::runtime_error("CUDA MoE buffers unavailable in layer " + std::to_string(l) + " (" + missing + ")");
                    }
                    const char* clear_error = nullptr;
                    if (!bhrama_cuda::zero_device(d_acc, size_t(batch)*dim, &clear_error)) {
                        throw std::runtime_error("CUDA MoE accumulator reset failed in layer " + std::to_string(l) +
                                                 " at token " + std::to_string(pos) + ": " + (clear_error ? clear_error : "unknown error"));
                    }

                    if (!bhrama_cuda::moe_route_topk_device(
                            d_xb,
                            static_cast<const float*>(lw.d_ffn_gate_inp),
                            static_cast<const float*>(lw.d_ffn_gate_inp_b),
                            dim, cfg.n_expert, cfg.n_expert_used, cfg.norm_topk_prob,
                            d_idx, d_w, h_moe_indices_pinned, batch)) {
                        throw std::runtime_error("CUDA MoE routing failed in layer " + std::to_string(l));
                    }

                    auto expert_slice = [](const GGUFTensorInfo* packed, int e) -> GGUFTensorInfo {
                        GGUFTensorInfo slice;
                        slice.n_dims = 2;
                        slice.dims[0] = packed->dims[0];
                        slice.dims[1] = packed->dims[1];
                        slice.dims[2] = 1;
                        slice.dims[3] = 1;
                        slice.type = packed->type;
                        slice.data = packed->data + static_cast<size_t>(e) * static_cast<size_t>(packed->dims[1]) * packed->row_bytes();
                        return slice;
                    };

                    route_span.end();
                    latency::Span gpu_span(&latency::Stages::gpu_experts);
                    // Predictive async prefetch for next layer's previously used experts
                    if (moe_vram_cache.budget_bytes() > 0 && l + 1 < gpu_layers_offloaded &&
                        static_cast<size_t>(l + 1) < moe_last_experts.size() &&
                        !std::getenv("BHRAMA_NO_MOE_PREFETCH")) {
                        const auto& next_lw = layers[l + 1];
                        latency::Span prefetch_span(&latency::Stages::prefetch);
                        for (int pe : moe_last_experts[l + 1]) {
                            if (moe_vram_cache.contains(l + 1, pe)) continue;
                            GGUFTensorInfo gs, us, ds;
                            const GGUFTensorInfo* gp = next_lw.ffn_gate_exps ? (gs = expert_slice(next_lw.ffn_gate_exps, pe), &gs) : next_lw.ffn_gate_e[pe];
                            const GGUFTensorInfo* up = next_lw.ffn_up_exps   ? (us = expert_slice(next_lw.ffn_up_exps, pe),   &us) : next_lw.ffn_up_e[pe];
                            const GGUFTensorInfo* dp = next_lw.ffn_down_exps ? (ds = expert_slice(next_lw.ffn_down_exps, pe), &ds) : next_lw.ffn_down_e[pe];
                            if (bhrama_cuda::supports_ggml_type(static_cast<int>(gp->type)) &&
                                bhrama_cuda::supports_ggml_type(static_cast<int>(up->type)) &&
                                bhrama_cuda::supports_ggml_type(static_cast<int>(dp->type))) {
                                moe_vram_cache.prefetch_async(
                                    l + 1, pe,
                                    gp->data, gp->row_bytes() * static_cast<size_t>(gp->ne1()),
                                    up->data, up->row_bytes() * static_cast<size_t>(up->ne1()),
                                    dp->data, dp->row_bytes() * static_cast<size_t>(dp->ne1()),
                                    [this](const void* src, size_t bytes) -> void* {
                                        if (h_moe_stage_pinned && bytes <= h_moe_stage_bytes) {
                                            bhrama_cuda::sync_prefetch_stream();
                                            std::memcpy(h_moe_stage_pinned, src, bytes);
                                            return bhrama_cuda::alloc_and_upload_async(h_moe_stage_pinned, bytes);
                                        }
                                        return bhrama_cuda::alloc_and_upload_async(src, bytes);
                                    },
                                    [](void* ptr) { bhrama_cuda::free_device(ptr); });
                            }
                        }
                    }
                    if (static_cast<size_t>(l) < moe_last_experts.size()) {
                        moe_last_experts[l].assign(
                            h_moe_indices_pinned,
                            h_moe_indices_pinned + std::min(cfg.n_expert_used, batch * cfg.n_expert_used));
                    }

                    bool host_synced_for_fallback = false;
                    std::vector<float> h_xb_batch;
                    std::vector<float> h_weights_batch;
                    auto ensure_cpu_fallback_inputs = [&]() {
                        if (host_synced_for_fallback) return;
                        h_xb_batch.resize(static_cast<size_t>(batch) * static_cast<size_t>(dim));
                        h_weights_batch.resize(static_cast<size_t>(batch) * static_cast<size_t>(cfg.n_expert_used));
                        if (!bhrama_cuda::download(h_xb_batch.data(), d_xb, h_xb_batch.size()) ||
                            !bhrama_cuda::download(h_weights_batch.data(), d_w, h_weights_batch.size())) {
                            throw std::runtime_error("Failed to download MoE inputs for CPU fallback in layer " + std::to_string(l));
                        }
                        host_synced_for_fallback = true;
                    };

                    if (batch == 1) {
                        for (int k = 0; k < cfg.n_expert_used; ++k) {
                            const int e = h_moe_indices_pinned[k];
                            GGUFTensorInfo gate_s, up_s, down_s;
                            const GGUFTensorInfo* g_ptr = lw.ffn_gate_exps ? (gate_s = expert_slice(lw.ffn_gate_exps, e), &gate_s) : lw.ffn_gate_e[e];
                            const GGUFTensorInfo* u_ptr = lw.ffn_up_exps   ? (up_s   = expert_slice(lw.ffn_up_exps, e),   &up_s)   : lw.ffn_up_e[e];
                            const GGUFTensorInfo* d_ptr = lw.ffn_down_exps ? (down_s = expert_slice(lw.ffn_down_exps, e), &down_s) : lw.ffn_down_e[e];

                            const moe::VramExpertEntry* entry = nullptr;
                            if (moe_vram_cache.budget_bytes() > 0 &&
                                bhrama_cuda::supports_ggml_type(static_cast<int>(g_ptr->type)) &&
                                bhrama_cuda::supports_ggml_type(static_cast<int>(u_ptr->type)) &&
                                bhrama_cuda::supports_ggml_type(static_cast<int>(d_ptr->type))) {
                                latency::Span wait(&latency::Stages::cache_wait);
                                entry = moe_vram_cache.get_or_upload_sync(
                                    l, e,
                                    g_ptr->data, g_ptr->row_bytes() * static_cast<size_t>(g_ptr->ne1()),
                                    u_ptr->data, u_ptr->row_bytes() * static_cast<size_t>(u_ptr->ne1()),
                                    d_ptr->data, d_ptr->row_bytes() * static_cast<size_t>(d_ptr->ne1()),
                                    [](const void* src, size_t bytes) { return bhrama_cuda::alloc_and_upload(src, bytes); },
                                    [](void* ptr) { bhrama_cuda::free_device(ptr); },
                                    []() { bhrama_cuda::sync_prefetch_stream(); },
                                    !rows && reuse_expert_buffers ? bhrama_cuda::overwrite_expert : nullptr);
                            }

                            if (entry) {
                                const bool e_ok =
                                    bhrama_cuda::moe_gate_up_silu_device(
                                        entry->d_gate, static_cast<int>(g_ptr->type),
                                        entry->d_up,   static_cast<int>(u_ptr->type),
                                        cfg.n_ff_exp, dim, g_ptr->row_bytes(), u_ptr->row_bytes(),
                                        d_xb, nullptr, 1, d_hb) &&
                                    bhrama_cuda::moe_down_add_device(
                                        entry->d_down, static_cast<int>(d_ptr->type),
                                        dim, cfg.n_ff_exp, d_ptr->row_bytes(),
                                        d_hb, nullptr, d_w + k, nullptr, 1, d_acc);
                                if (!e_ok) throw std::runtime_error("CUDA fused MoE kernel failed in layer " + std::to_string(l));
                            } else {
                                ensure_cpu_fallback_inputs();
                                const float w = h_weights_batch[k];
                                matmul(s.moe_hb.data(),  g_ptr, h_xb_batch.data(), nullptr, false);
                                matmul(s.moe_hb2.data(), u_ptr, h_xb_batch.data(), nullptr, false);
                                for (int i = 0; i < cfg.n_ff_exp; ++i) {
                                    const float sv = s.moe_hb[i] / (1.0f + std::exp(-s.moe_hb[i]));
                                    s.moe_hb[i] = sv * s.moe_hb2[i];
                                }
                                matmul(s.moe_exp_out.data(), d_ptr, s.moe_hb.data(), nullptr, false);
                                if (!bhrama_cuda::upload(d_out, s.moe_exp_out.data(), static_cast<size_t>(dim)) ||
                                    !bhrama_cuda::add_scaled_device(d_acc, d_out, w, static_cast<size_t>(dim))) {
                                    throw std::runtime_error("CUDA MoE CPU-fallback upload failed in layer " + std::to_string(l));
                                }
                            }
                        }
                    } else {
                        // Batched prefill: group (token, route_slot) by expert
                        std::unordered_map<int, std::pair<std::vector<int32_t>, std::vector<int32_t>>> groups;
                        for (int t = 0; t < batch; ++t) {
                            for (int k = 0; k < cfg.n_expert_used; ++k) {
                                const int slot = t * cfg.n_expert_used + k;
                                const int e = h_moe_indices_pinned[slot];
                                auto& grp = groups[e];
                                grp.first.push_back(t);
                                grp.second.push_back(slot);
                            }
                        }
                        auto* d_tok = static_cast<int32_t*>(d_moe_tok_idx);
                        auto* d_wi  = static_cast<int32_t*>(d_moe_w_idx);
                        for (const auto& [e, grp] : groups) {
                            const int active = static_cast<int>(grp.first.size());
                            GGUFTensorInfo gate_s, up_s, down_s;
                            const GGUFTensorInfo* g_ptr = lw.ffn_gate_exps ? (gate_s = expert_slice(lw.ffn_gate_exps, e), &gate_s) : lw.ffn_gate_e[e];
                            const GGUFTensorInfo* u_ptr = lw.ffn_up_exps   ? (up_s   = expert_slice(lw.ffn_up_exps, e),   &up_s)   : lw.ffn_up_e[e];
                            const GGUFTensorInfo* d_ptr = lw.ffn_down_exps ? (down_s = expert_slice(lw.ffn_down_exps, e), &down_s) : lw.ffn_down_e[e];

                            const moe::VramExpertEntry* entry = nullptr;
                            if (moe_vram_cache.budget_bytes() > 0 &&
                                bhrama_cuda::supports_ggml_type(static_cast<int>(g_ptr->type)) &&
                                bhrama_cuda::supports_ggml_type(static_cast<int>(u_ptr->type)) &&
                                bhrama_cuda::supports_ggml_type(static_cast<int>(d_ptr->type))) {
                                latency::Span wait(&latency::Stages::cache_wait);
                                entry = moe_vram_cache.get_or_upload_sync(
                                    l, e,
                                    g_ptr->data, g_ptr->row_bytes() * static_cast<size_t>(g_ptr->ne1()),
                                    u_ptr->data, u_ptr->row_bytes() * static_cast<size_t>(u_ptr->ne1()),
                                    d_ptr->data, d_ptr->row_bytes() * static_cast<size_t>(d_ptr->ne1()),
                                    [](const void* src, size_t bytes) { return bhrama_cuda::alloc_and_upload(src, bytes); },
                                    [](void* ptr) { bhrama_cuda::free_device(ptr); },
                                    []() { bhrama_cuda::sync_prefetch_stream(); });
                            }

                            if (entry && bhrama_cuda::upload(d_tok, reinterpret_cast<const float*>(grp.first.data()), static_cast<size_t>(active)) &&
                                bhrama_cuda::upload(d_wi, reinterpret_cast<const float*>(grp.second.data()), static_cast<size_t>(active))) {
                                const bool e_ok =
                                    bhrama_cuda::moe_gate_up_silu_device(
                                        entry->d_gate, static_cast<int>(g_ptr->type),
                                        entry->d_up,   static_cast<int>(u_ptr->type),
                                        cfg.n_ff_exp, dim, g_ptr->row_bytes(), u_ptr->row_bytes(),
                                        d_xb, d_tok, active, d_hb) &&
                                    bhrama_cuda::moe_down_add_device(
                                        entry->d_down, static_cast<int>(d_ptr->type),
                                        dim, cfg.n_ff_exp, d_ptr->row_bytes(),
                                        d_hb, d_tok, d_w, d_wi, active, d_acc);
                                if (!e_ok) throw std::runtime_error("CUDA batched MoE kernel failed in layer " + std::to_string(l));
                            } else {
                                ensure_cpu_fallback_inputs();
                                for (int idx = 0; idx < active; ++idx) {
                                    const int tok = grp.first[idx];
                                    const int slot = grp.second[idx];
                                    const float w = h_weights_batch[slot];
                                    const float* xb_t = h_xb_batch.data() + static_cast<size_t>(tok) * static_cast<size_t>(dim);
                                    matmul(s.moe_hb.data(),  g_ptr, xb_t, nullptr, false);
                                    matmul(s.moe_hb2.data(), u_ptr, xb_t, nullptr, false);
                                    for (int i = 0; i < cfg.n_ff_exp; ++i) {
                                        const float sv = s.moe_hb[i] / (1.0f + std::exp(-s.moe_hb[i]));
                                        s.moe_hb[i] = sv * s.moe_hb2[i];
                                    }
                                    matmul(s.moe_exp_out.data(), d_ptr, s.moe_hb.data(), nullptr, false);
                                    if (!bhrama_cuda::upload(d_out, s.moe_exp_out.data(), static_cast<size_t>(dim)) ||
                                        !bhrama_cuda::add_scaled_device(d_acc + static_cast<size_t>(tok) * static_cast<size_t>(dim),
                                                                        d_out, w, static_cast<size_t>(dim))) {
                                        throw std::runtime_error("CUDA batched MoE CPU-fallback upload failed in layer " + std::to_string(l));
                                    }
                                }
                            }
                        }
                    }

                    if (lw.ffn_gate_shexp) {
                        const int sh_f = static_cast<int>(lw.ffn_gate_shexp->ne1());
                        for (int t = 0; t < batch; ++t) {
                            float sh_scale = 1.0f;
                            if (!lw.ffn_gate_inp_shexp_f32.empty()) {
                                ensure_cpu_fallback_inputs();
                                const float* xb_t = h_xb_batch.data() + static_cast<size_t>(t) * static_cast<size_t>(dim);
                                float dot_s = 0.0f;
                                for (int i = 0; i < dim; ++i) dot_s += lw.ffn_gate_inp_shexp_f32[i] * xb_t[i];
                                sh_scale = 1.0f / (1.0f + std::exp(-dot_s));
                            }
                            if (lw.d_ffn_gate_shexp && lw.d_ffn_up_shexp && lw.d_ffn_down_shexp) {
                                const float* d_xbt = d_xb + static_cast<size_t>(t) * static_cast<size_t>(dim);
                                float* d_acct = d_acc + static_cast<size_t>(t) * static_cast<size_t>(dim);
                                const bool sh_ok =
                                    bhrama_cuda::moe_gate_up_silu_device(
                                        lw.d_ffn_gate_shexp, static_cast<int>(lw.ffn_gate_shexp->type),
                                        lw.d_ffn_up_shexp,   static_cast<int>(lw.ffn_up_shexp->type),
                                        sh_f, dim, lw.ffn_gate_shexp->row_bytes(), lw.ffn_up_shexp->row_bytes(),
                                        d_xbt, nullptr, 1, d_hb) &&
                                    bhrama_cuda::moe_down_add_device(
                                        lw.d_ffn_down_shexp, static_cast<int>(lw.ffn_down_shexp->type),
                                        dim, sh_f, lw.ffn_down_shexp->row_bytes(),
                                        d_hb, nullptr, nullptr, nullptr, 1, d_acct, sh_scale);
                                if (!sh_ok) throw std::runtime_error("CUDA MoE shared expert failed in layer " + std::to_string(l));
                            } else {
                                ensure_cpu_fallback_inputs();
                                const float* xb_t = h_xb_batch.data() + static_cast<size_t>(t) * static_cast<size_t>(dim);
                                matmul(s.moe_hb.data(),  lw.ffn_gate_shexp, xb_t, nullptr, false);
                                matmul(s.moe_hb2.data(), lw.ffn_up_shexp,   xb_t, nullptr, false);
                                for (int i = 0; i < sh_f; ++i) {
                                    const float sv = s.moe_hb[i] / (1.0f + std::exp(-s.moe_hb[i]));
                                    s.moe_hb[i] = sv * s.moe_hb2[i];
                                }
                                matmul(s.moe_exp_out.data(), lw.ffn_down_shexp, s.moe_hb.data(), nullptr, false);
                                if (!bhrama_cuda::upload(d_out, s.moe_exp_out.data(), static_cast<size_t>(dim)) ||
                                    !bhrama_cuda::add_scaled_device(d_acc + static_cast<size_t>(t) * static_cast<size_t>(dim),
                                                                    d_out, sh_scale, static_cast<size_t>(dim))) {
                                    throw std::runtime_error("CUDA MoE shared expert upload failed in layer " + std::to_string(l));
                                }
                            }
                        }
                    }

                    if (!bhrama_cuda::add_device(d_x, d_x, d_acc, static_cast<size_t>(batch) * static_cast<size_t>(dim)))
                        throw std::runtime_error("CUDA MoE residual add failed in layer " + std::to_string(l));
                    };
                    if (hybrid_rows > 1 && batch > 1) {
                        for (int i=0; i<batch; ++i)
                            run_routes(d_x+size_t(i)*dim, d_xb+size_t(i)*dim, 1);
                    } else run_routes(d_x, d_xb, batch);
                }
                capture(pos, d_x, dim, true);
                continue;
            }
            if (activation_on_device) {
                auto* d_x = static_cast<const float*>(bhrama_cuda::activation_buffer(bhrama_cuda::ActivationSlot::X));
                if (!bhrama_cuda::download(x, d_x, size_t(batch)*dim))
                    throw std::runtime_error("Failed to download activation before CPU fallback layer " + std::to_string(l));
                activation_on_device = false;
            }
#endif
            // Layer-major CPU suffix. Scratch is row-local, residuals stay in
            // the batch slab. Each row appends KV before reading its prefix.
            attn_span.end();
            const bool reuse = decode_sums && !rows;
            const auto cpu_row = [&](float* x, int pos) {
            latency::Span attn_span(&latency::Stages::attention);
            rms_norm_f32(xb, x, lw.attn_norm_f32.data(), dim, cfg.rms_eps);
            capture(pos, xb, dim);

            float* k_dst = cache.k_ptr(l, pos);
            float* v_dst = cache.v_ptr(l, pos);
            if (!k_dst || !v_dst || !cache.acquire(l, pos)) throw std::runtime_error("KV write failed");
            matmul(q,     lw.wq, xb, cpu ? nullptr : lw.d_wq, !cpu, reuse);
            matmul(k_dst, lw.wk, xb, cpu ? nullptr : lw.d_wk, !cpu, reuse);
            matmul(v_dst, lw.wv, xb, cpu ? nullptr : lw.d_wv, !cpu, reuse);
            capture(pos, q, q_dim);
            capture(pos, k_dst, kv_dim);
            capture(pos, v_dst, kv_dim);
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
            capture(pos, q, q_dim);
            capture(pos, k_dst, kv_dim);
            cache.release(l, pos);

            std::fill(s.xb2.begin(), s.xb2.end(), 0.0f);
#ifdef BHRAMA_USE_CUDA
            bool used_gpu_attention = false;
            if (!cpu && flash_kv_cfg.allow_cuda && attention_mode != AttentionExecutionMode::CPU) {
                auto* flash = dynamic_cast<bhrama::flash_kv::FlashKVCacheStorage*>(cache.storage.get());
                if (flash && flash->run_cuda_attention(l, q, cfg.n_head, cfg.n_head_kv, cfg.head_dim,
                                                       pos + 1, s.gpu_att.data())) {
                    std::copy(s.gpu_att.begin(), s.gpu_att.end(), s.xb2.begin());
                    used_gpu_attention = true;
                }
            }
            if (!used_gpu_attention) {
#endif
            const auto attention_start = std::chrono::steady_clock::now();
            const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
            const int blk_sz = std::max(1, cache.block_size);
            for (int h = 0; h < cfg.n_head; ++h) {
                const float* qh = q + h * cfg.head_dim;
                int kv_h = h / kv_mul;
                float max_att = -std::numeric_limits<float>::infinity();
                // Pass 1: K (acquire/release per block)
                for (int t0 = 0; t0 <= pos; t0 += blk_sz) {
                    if (!cache.acquire(l, t0)) throw std::runtime_error("KV block restore failed");
                    const int t1 = std::min(pos + 1, t0 + blk_sz);
                    const float* base = block_reads ? cache.k_ptr_read(l, t0) : nullptr;
                    for (int t = t0; t < t1; ++t) {
                        const float* kh = (base ? base + size_t(t - t0) * kv_dim : cache.k_ptr_read(l,t)) + kv_h * cfg.head_dim;
                        float score = 0.0f;
                        for (int i = 0; i < cfg.head_dim; ++i) score += qh[i] * kh[i];
                        score *= inv_sqrt_hd;
                        att[t] = score;
                        if (score > max_att) max_att = score;
                    }
                    cache.release(l, t0);
                }
                float sum_exp = 0.0f;
                for (int t = 0; t <= pos; ++t) {
                    att[t] = std::exp(att[t] - max_att);
                    sum_exp += att[t];
                }
                float inv_sum = 1.0f / sum_exp;
                float* out_h = xb2 + h * cfg.head_dim;
                // Pass 2: V (acquire/release per block)
                for (int t0 = 0; t0 <= pos; t0 += blk_sz) {
                    if (!cache.acquire(l, t0)) throw std::runtime_error("KV block restore failed");
                    const int t1 = std::min(pos + 1, t0 + blk_sz);
                    const float* base = block_reads ? cache.v_ptr_read(l, t0) : nullptr;
                    for (int t = t0; t < t1; ++t) {
                        float a = att[t] * inv_sum;
                        const float* vh = (base ? base + size_t(t - t0) * kv_dim : cache.v_ptr_read(l,t)) + kv_h * cfg.head_dim;
                        for (int i = 0; i < cfg.head_dim; ++i) out_h[i] += a * vh[i];
                    }
                    cache.release(l, t0);
                }
            }
            attention_wall_ms += std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-attention_start).count();
#ifdef BHRAMA_CPU_DIAGNOSTICS
            diag_attention_wall_ns_ += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - attention_start).count());
            ++diag_attention_calls_;
#endif
#ifdef BHRAMA_USE_CUDA
            }
#endif

            capture(pos, xb2, q_dim);
            matmul(xb, lw.wo, xb2, cpu ? nullptr : lw.d_wo, !cpu, reuse);
            capture(pos, xb, dim);
            for (int i = 0; i < dim; ++i) x[i] += xb[i];
            capture(pos, x, dim);

            rms_norm_f32(xb, x, lw.ffn_norm_f32.data(), dim, cfg.rms_eps);
            capture(pos, xb, dim);
            if (cfg.is_moe) {
                attn_span.end();
                latency::Span route_span(&latency::Stages::routing);
                moe::MoEConfig moe_cfg;
                moe_cfg.num_experts = static_cast<size_t>(cfg.n_expert);
                moe_cfg.experts_per_token = static_cast<size_t>(cfg.n_expert_used);
                moe_cfg.hidden_size = static_cast<size_t>(dim);
                moe_cfg.architecture = architecture::ModelArchitecture::Qwen3Moe;
                moe_cfg.architecture_options = moe::Qwen3MoeRoutingOptions{cfg.norm_topk_prob};
                moe_cfg.normalization = cfg.norm_topk_prob
                    ? moe::RoutingNormalization::SelectedSum
                    : moe::RoutingNormalization::None;

                std::string moe_err;
                if (!moe::route_moe(moe_cfg,
                                    std::span<const float>(xb, static_cast<size_t>(dim)),
                                    1,
                                    lw.ffn_gate_inp_f32,
                                    lw.ffn_gate_inp_b_f32,
                                    s.moe_routes,
                                    s.moe_routing_scratch,
                                    moe_err)) {
                    throw std::runtime_error("MoE routing failed in layer " + std::to_string(l) + ": " + moe_err);
                }
                if (!moe::build_dispatch_plan(s.moe_routes, s.moe_plan, s.moe_dispatch_scratch, moe_err)) {
                    throw std::runtime_error("MoE dispatch failed in layer " + std::to_string(l) + ": " + moe_err);
                }

                route_span.end();
                latency::Span cpu_span(&latency::Stages::cpu_experts);
                std::fill(s.moe_accum.begin(), s.moe_accum.end(), 0.0f);
                auto expert_slice = [](const GGUFTensorInfo* packed, int e) -> GGUFTensorInfo {
                    GGUFTensorInfo slice;
                    slice.n_dims = 2;
                    slice.dims[0] = packed->dims[0];
                    slice.dims[1] = packed->dims[1];
                    slice.dims[2] = 1;
                    slice.dims[3] = 1;
                    slice.type = packed->type;
                    slice.data = packed->data + static_cast<size_t>(e) * static_cast<size_t>(packed->dims[1]) * packed->row_bytes();
                    return slice;
                };

                if (group_cpu_moe && lw.ffn_gate_exps && lw.ffn_up_exps && lw.ffn_down_exps &&
                    s.moe_plan.route_slots.size() <= 32) {
                    // Each row uses the same vec_dot_row, SiLU and reduction
                    // order as the per-expert path. Two pool dispatches per
                    // layer replace three per selected expert.
                    latency::Span compute(&latency::Stages::cpu_compute);
                    const auto& slots = s.moe_plan.route_slots;
                    const int ff = cfg.n_ff_exp;
                    s.group_hidden.resize(slots.size()*ff);
                    s.group_outputs.resize(slots.size()*dim);
                    if (latency::active) latency::active->cpu_bytes += slots.size() * (
                        ff*(lw.ffn_gate_exps->row_bytes()+lw.ffn_up_exps->row_bytes()) +
                        dim*lw.ffn_down_exps->row_bytes());
                    const float* sums = reuse && (lw.ffn_gate_exps->type==GGMLType::Q4_K ||
                        lw.ffn_up_exps->type==GGMLType::Q4_K) ? prepare_q4_sums(q4_scratch,xb,dim) : nullptr;
                    auto dot = [&](const GGUFTensorInfo* matrix, int64_t row, const float* input) {
                        if (sums && input==xb && matrix->type==GGMLType::Q4_K)
                            return vec_dot_row<true>(matrix->row_ptr(row),matrix->type,input,dim,sums);
                        return vec_dot_row(static_cast<const uint8_t*>(matrix->row_ptr(row)),
                                           matrix->type, input, matrix->ne0());
                    };
                    pool.parallel_for(s.group_hidden.size(), [&](int64_t begin, int64_t end) {
                        for (auto i=begin; i<end; ++i) {
                            const int64_t e=s.moe_routes.expert_indices[slots[i/ff]];
                            const auto row=e*ff+i%ff;
                            const float gate=dot(lw.ffn_gate_exps,row,xb);
                            const float up=dot(lw.ffn_up_exps,row,xb);
                            s.group_hidden[i]=(gate/(1.0f+std::exp(-gate)))*up;
                        }
                    });
                    pool.parallel_for(s.group_outputs.size(), [&](int64_t begin, int64_t end) {
                        for (auto i=begin; i<end; ++i) {
                            const auto j=i/dim;
                            const int64_t e=s.moe_routes.expert_indices[slots[j]];
                            s.group_outputs[i]=dot(lw.ffn_down_exps,e*dim+i%dim,s.group_hidden.data()+j*ff);
                        }
                    });
                    for (size_t j=0;j<slots.size();++j) {
                        const float w=s.moe_routes.routing_weights[slots[j]];
                        for (int i=0;i<dim;++i) s.moe_accum[i]+=w*s.group_outputs[j*dim+i];
                    }
                } else for (size_t slot : s.moe_plan.route_slots) {
                    const int e = static_cast<int>(s.moe_routes.expert_indices[slot]);
                    const float w = s.moe_routes.routing_weights[slot];
                    GGUFTensorInfo gate_s, up_s, down_s;
                    const GGUFTensorInfo* g_ptr = lw.ffn_gate_exps ? (gate_s = expert_slice(lw.ffn_gate_exps, e), &gate_s) : lw.ffn_gate_e[e];
                    const GGUFTensorInfo* u_ptr = lw.ffn_up_exps   ? (up_s   = expert_slice(lw.ffn_up_exps, e),   &up_s)   : lw.ffn_up_e[e];
                    const GGUFTensorInfo* d_ptr = lw.ffn_down_exps ? (down_s = expert_slice(lw.ffn_down_exps, e), &down_s) : lw.ffn_down_e[e];
                    matmul(s.moe_hb.data(),  g_ptr, xb, nullptr, false, reuse);
                    matmul(s.moe_hb2.data(), u_ptr, xb, nullptr, false, reuse);
                    for (int i = 0; i < cfg.n_ff_exp; ++i) {
                        const float sv = s.moe_hb[i] / (1.0f + std::exp(-s.moe_hb[i]));
                        s.moe_hb[i] = sv * s.moe_hb2[i];
                    }
                    matmul(s.moe_exp_out.data(), d_ptr, s.moe_hb.data(), nullptr, false, reuse);
                    for (int i = 0; i < dim; ++i) {
                        s.moe_accum[i] += w * s.moe_exp_out[i];
                    }
                }

                if (lw.ffn_gate_shexp) {
                    const int sh_f = static_cast<int>(lw.ffn_gate_shexp->ne1());
                    matmul(s.moe_hb.data(),  lw.ffn_gate_shexp, xb, nullptr, false, reuse);
                    matmul(s.moe_hb2.data(), lw.ffn_up_shexp,   xb, nullptr, false, reuse);
                    for (int i = 0; i < sh_f; ++i) {
                        const float sv = s.moe_hb[i] / (1.0f + std::exp(-s.moe_hb[i]));
                        s.moe_hb[i] = sv * s.moe_hb2[i];
                    }
                    matmul(s.moe_exp_out.data(), lw.ffn_down_shexp, s.moe_hb.data(), nullptr, false, reuse);
                    float sh_scale = 1.0f;
                    if (!lw.ffn_gate_inp_shexp_f32.empty()) {
                        float dot_s = 0.0f;
                        for (int i = 0; i < dim; ++i) dot_s += lw.ffn_gate_inp_shexp_f32[i] * xb[i];
                        sh_scale = 1.0f / (1.0f + std::exp(-dot_s));
                    }
                    for (int i = 0; i < dim; ++i) {
                        s.moe_accum[i] += sh_scale * s.moe_exp_out[i];
                    }
                }

                for (int i = 0; i < dim; ++i) x[i] += s.moe_accum[i];
                capture(pos, x, dim);
            } else {
                matmul(hb,  lw.w_gate, xb, cpu ? nullptr : lw.d_w_gate, !cpu, reuse);
                capture(pos, hb, cfg.n_ff);
                matmul(hb2, lw.w_up,   xb, cpu ? nullptr : lw.d_w_up, !cpu, reuse);
                capture(pos, hb2, cfg.n_ff);
                for (int i = 0; i < cfg.n_ff; ++i) {
                    float sv = hb[i] / (1.0f + std::exp(-hb[i])); // SiLU
                    hb[i] = sv * hb2[i];
                }
                capture(pos, hb, cfg.n_ff);
                matmul(xb, lw.w_down, hb, cpu ? nullptr : lw.d_w_down, !cpu, reuse);
                capture(pos, xb, dim);
                for (int i = 0; i < dim; ++i) x[i] += xb[i];
                capture(pos, x, dim);
            }
            };
            for (int i=0; i<batch; ++i) cpu_row(x+size_t(i)*dim, pos+i);
        }
        if (hybrid_rows>1 && batch>1) x += size_t(batch-1)*dim;

        latency::Span output_span(&latency::Stages::output);
        if (trim_forwards && !final) return;
#ifdef BHRAMA_USE_CUDA
        if (!final) return;
        if (activation_on_device && d_output_weight && d_output_norm) {
            auto* d_xb = static_cast<float*>(bhrama_cuda::activation_buffer(bhrama_cuda::ActivationSlot::XB));
            auto* d_logits = static_cast<float*>(bhrama_cuda::activation_buffer(bhrama_cuda::ActivationSlot::LOGITS));
            if (!bhrama_cuda::rms_norm_device(d_xb,
                    static_cast<const float*>(bhrama_cuda::activation_buffer(bhrama_cuda::ActivationSlot::X))+size_t(batch-1)*dim,
                    static_cast<const float*>(d_output_norm), dim, 1, cfg.rms_eps) ||
                !bhrama_cuda::matmul_vec_device(d_output_weight, static_cast<int>(output_weight->type),
                    cfg.n_vocab, dim, output_weight->row_bytes(), d_xb, d_logits) ||
                !bhrama_cuda::download(s.logits.data(), d_logits, static_cast<size_t>(cfg.n_vocab)))
                throw std::runtime_error("CUDA output projection failed");
            capture(pos, d_xb, dim, true);
            capture(pos, s.logits.data(), cfg.n_vocab);
            return;
        }
        if (activation_on_device && !bhrama_cuda::download(x,
                static_cast<const float*>(bhrama_cuda::activation_buffer(bhrama_cuda::ActivationSlot::X))+size_t(batch-1)*dim,
                static_cast<size_t>(dim)))
            throw std::runtime_error("Failed to download final GPU activation");
#endif
        rms_norm_f32(x, x, output_norm_f32.data(), dim, cfg.rms_eps);
        capture(pos, x, dim);
        matmul(s.logits.data(), output_weight, x, cpu ? nullptr : d_output_weight, !cpu);
        capture(pos, s.logits.data(), cfg.n_vocab);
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

    std::string prefill_mode = "reference";
    int prefill_batch = 64, prefill_chunk = 64, capacity = 1;
    bool prefill_stats = false;

    void prefill(const std::vector<int>& tokens, int& pos, KVCache& cache, ForwardScratch& scratch,
                 const std::function<bool()>& cancelled = {}) const {
        int limit=hybrid_rows, chunks=0, retries=0, largest=0;
        write_ms = attention_kernel_ms = 0;
#ifdef BHRAMA_USE_CUDA
        if (gpu_layers_offloaded==cfg.n_layer && d_output_weight && d_output_norm) limit=capacity;
#endif
        while (pos<int(tokens.size())) {
            // Throw through generate's reset path. A partly overwritten KV
            // prefix must never be advertised as the previous cached prompt.
            if (cancelled && cancelled()) throw std::runtime_error("Client disconnected during prefill");
            const int n=std::min(limit,int(tokens.size())-pos);
            try {
                forward_into(tokens[pos],pos,cache,scratch,tokens.data()+pos,n,prefill_mode=="cpu",
                             (!trim_forwards && limit==1) || pos+n==int(tokens.size()),pos+n==int(tokens.size()));
            } catch (const RetryChunk&) {
                limit=std::max(1,n/2);
                ++retries;
                continue;
            }
            pos+=n;
            ++chunks;
            largest=std::max(largest,n);
        }
        if (prefill_stats || hybrid_rows>1) std::cerr<<"PREFILL chunks="<<chunks<<" max_batch="<<largest<<" retries="<<retries
            <<" kv_write_ms="<<write_ms<<" attention_kernel_ms="<<attention_kernel_ms<<"\n";
    }

    bool generate(
        const std::string& prompt,
        int max_tokens,
        float temperature,
        const std::function<bool(const std::string&)>& on_token,
        int top_k = 40,
        float top_p = 0.9f,
        float repeat_penalty = 1.1f,
        std::string* error = nullptr,
        uint32_t seed = 0,
        int thinking_budget = 0,
        const std::function<bool()>& cancelled = {}
    ) const {
        try {
        latency::Trace timing;
        std::vector<int> prompt_tokens = tokenizer.encode(prompt, true);
        if(latency::path()) timing.tokenize_ms=latency::elapsed(timing.start);
        if (prompt_tokens.empty()) prompt_tokens.push_back(tokenizer.bos_id);

        std::lock_guard<std::mutex> kv_lock(kv_cache_mtx_);
        latency::Bind profile_scope(timing.prompt);
        const auto initial_moe = moe_vram_cache.stats();
        cached_kv_.init(cfg, flash_kv_cfg);
#ifdef BHRAMA_USE_CUDA
        const bool report = std::getenv("BHRAMA_METRICS") != nullptr;
        auto before = cached_kv_.storage->get_statistics();
        bhrama_cuda::Profile m;
        m.counts_only = std::getenv("BHRAMA_PROFILE")==nullptr;
        struct ResetProfile { ~ResetProfile() { bhrama_cuda::profile(nullptr); } } reset_profile;
        if (report || latency::active) bhrama_cuda::profile(&m);
#endif
        attention_wall_ms = 0;
        scratch_.ensure(cfg);

        std::mt19937 rng(seed != 0 ? seed : static_cast<unsigned int>(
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
                if (cached_tokens_.size()==max_prompt) scratch_.logits = cached_logits_;
                else --prefix_len;
            }
        }

        int pos = static_cast<int>(prefix_len);
        std::vector<int> history(prompt_tokens.begin(), prompt_tokens.begin() + max_prompt);
        if(latency::active) std::ofstream(latency::path(),std::ios::app)
            << "{\"prompt_tokens\":" << prompt_tokens.size() << ",\"input\":" << max_prompt
            << ",\"prefix\":" << prefix_len << "}\n";
        auto prompt_start = std::chrono::steady_clock::now();
        prefill(history,pos,cached_kv_,scratch_,cancelled);
        double prompt_s = std::chrono::duration<double>(std::chrono::steady_clock::now()-prompt_start).count();
        latency::Bind decode_scope(timing.decode);
#ifdef BHRAMA_USE_CUDA
        if(report && prefill_stats && !m.counts_only && !m.failed) std::cerr<<"PROFILE prompt_kernel_ms="<<m.kernel_ms+attention_kernel_ms<<"\n";
#endif
        cached_tokens_ = history;
        cached_logits_ = scratch_.logits;

        auto first_output=prompt_start,last_output=prompt_start;
        const bool token_metrics=std::getenv("BHRAMA_METRICS")!=nullptr;
        int emitted=0;
        std::vector<double> intervals;
        // Optional offline evaluation. Teacher forcing only overwrites the generated suffix.
        std::vector<int> targets;
        std::ofstream trace;
        const char* eval_count=std::getenv("BHRAMA_EVAL_COUNT");
        if (const char* path=std::getenv("BHRAMA_EVAL_LOGITS");
            path && eval_count && std::to_string(max_tokens)==eval_count) {
            trace.open(path,std::ios::binary);
            if(!trace) throw std::runtime_error("Cannot open evaluation trace");
            if(const char* text=std::getenv("BHRAMA_EVAL_TEXT")) targets=tokenizer.encode(text,false);
        }
        const int im_end_id = [&]() {
            auto it = tokenizer.token_to_id.find("<|im_end|>");
            return it != tokenizer.token_to_id.end() ? it->second : -1;
        }();
        const int endo_id = [&]() {
            auto it = tokenizer.token_to_id.find("<|endoftext|>");
            return it != tokenizer.token_to_id.end() ? it->second : -1;
        }();
        const int think_start_id = [&]() {
            auto it = tokenizer.token_to_id.find("<think>");
            return it != tokenizer.token_to_id.end() ? it->second : -1;
        }();
        const int think_end_id = [&]() {
            auto it = tokenizer.token_to_id.find("</think>");
            return it != tokenizer.token_to_id.end() ? it->second : -1;
        }();
        bool in_thinking = false;
        int thinking_tokens = 0;
        if (think_start_id >= 0) {
            for (int id : history) {
                if (id == think_start_id) in_thinking = true;
                else if (id == think_end_id) in_thinking = false;
            }
        }
        for (int step = 0; step < max_tokens && pos < cfg.max_seq_len; ++step) {
            if (cancelled && cancelled()) break;
            if(trace.is_open()) {
                int target=step<int(targets.size()) ? targets[step] : -1;
                trace.write(reinterpret_cast<const char*>(&target),sizeof(target));
                trace.write(reinterpret_cast<const char*>(scratch_.logits.data()),sizeof(float)*cfg.n_vocab);
                if(!trace) throw std::runtime_error("Evaluation trace failed");
            }
            latency::Span sample_span(&latency::Stages::sample);
            int next_tok = -1;
            if (step < int(targets.size())) {
                next_tok = targets[step];
            } else if (thinking_budget > 0 && in_thinking && thinking_tokens >= thinking_budget && think_end_id >= 0) {
                // Thinking budget exhausted: force </think> and close thinking block.
                next_tok = think_end_id;
                in_thinking = false;
            } else {
                next_tok = sample_token(scratch_.logits, temperature, top_k, top_p, repeat_penalty, history, rng);
            }
            sample_span.end();
            if (next_tok == tokenizer.eos_id || next_tok == im_end_id || next_tok == endo_id) break;
            if(latency::active) timing.token(next_tok);
            if (next_tok == think_start_id) { in_thinking = true; thinking_tokens = 0; }
            else if (next_tok == think_end_id) { in_thinking = false; }
            else if (in_thinking) { ++thinking_tokens; }
            if(token_metrics) {
                auto now=std::chrono::steady_clock::now();
                if(emitted++) intervals.push_back(std::chrono::duration<double,std::milli>(now-last_output).count());
                else first_output=now;
                last_output=now;
            }
            std::string piece = tokenizer.decode(next_tok);
            if (!on_token(piece)) break;
            // Only the prompt is retained as a reusable KV prefix. There is
            // no consumer of logits past the token or context limit.
            if (trim_forwards && (step+1==max_tokens || pos+1==cfg.max_seq_len)) break;
            history.push_back(next_tok);
            forward_into(next_tok, pos, cached_kv_, scratch_);
            ++pos;
        }
        if (latency::active) {
            const auto ms=moe_vram_cache.stats();
            std::ofstream out(latency::path(),std::ios::app);
            out.precision(10);
            out << "{";
            timing.write(out);
            out << ",\"prefill_ms\":" << prompt_s*1000 << ",\"hits\":" << ms.hits-initial_moe.hits
                << ",\"misses\":" << ms.misses-initial_moe.misses << ",\"evictions\":" << ms.evictions-initial_moe.evictions
                << ",\"reused\":" << ms.reused-initial_moe.reused
                << ",\"prefetched\":" << ms.prefetch_requests-initial_moe.prefetch_requests
                << ",\"useful\":" << ms.prefetch_hits-initial_moe.prefetch_hits
                << ",\"expert_h2d\":" << ms.h2d_bytes-initial_moe.h2d_bytes
                << ",\"cache_bytes\":" << ms.used_bytes
                << ",\"attention_ms\":" << attention_wall_ms
#ifdef BHRAMA_USE_CUDA
                << ",\"expert_copy_ms\":" << m.expert_copy_ms << ",\"kernels\":" << m.kernels
                << ",\"cuda_h2d_calls\":" << m.h2d << ",\"cuda_d2h_calls\":" << m.d2h
                << ",\"cuda_uploads\":" << m.uploads << ",\"cuda_downloads\":" << m.downloads
                << ",\"cuda_upload_ms\":" << m.upload_ms << ",\"cuda_download_ms\":" << m.download_ms
                << ",\"cuda_kernel_ms\":" << m.kernel_ms << ",\"cuda_wait_ms\":" << m.wait_ms
                << ",\"kv_lookups\":" << cached_kv_.storage->get_statistics().lookups-before.lookups
#endif
                << "}\n";
        }
        if(token_metrics) {
            std::cerr<<"dense input="<<max_prompt<<" uncached="<<max_prompt-prefix_len
                     <<" generated="<<emitted<<" prefill_s="<<prompt_s
                     <<" ttft_s="<<std::chrono::duration<double>(first_output-prompt_start).count()
                     <<" decode_s="<<std::chrono::duration<double>(last_output-first_output).count()
                     <<"\ninterval_ms";
            for(double ms:intervals)std::cerr<<" "<<ms;
            std::cerr<<"\n";
        }
#ifdef BHRAMA_USE_CUDA
        if (flash_kv_cfg.selection_stats) {
            auto st=cached_kv_.storage->get_statistics();
            std::cerr<<"SELECTION blocks="<<st.accessed-before.accessed<<" skipped="<<st.skipped-before.skipped
                     <<" selection_ms="<<st.selection_ms-before.selection_ms
                     <<" kv_bytes="<<(st.accessed-before.accessed)*cached_kv_.block_size*cfg.n_head_kv*cfg.head_dim*8
                     <<" ssd_payload="<<(st.restorations-before.restorations)*cached_kv_.block_size*cfg.n_head_kv*cfg.head_dim*8<<"\n";
        }
        if (report) {
            auto st = cached_kv_.storage->get_statistics();
            std::cerr << "METRICS length=" << max_prompt << " prompt=" << max_prompt-prefix_len << " prompt_s=" << prompt_s
                      << " h2d=" << m.h2d+st.h2d-before.h2d << " d2h=" << m.d2h+st.d2h-before.d2h
                      << " hits=" << st.hits-before.hits << " lookups=" << st.lookups-before.lookups
                      << " direct=" << st.direct-before.direct << " staging_ms=" << st.staging_ms-before.staging_ms
                      << " attention_ms=" << attention_wall_ms << " writes=" << st.evictions-before.evictions
                      << " reads=" << st.restorations-before.restorations << "\n";
        }
#endif
        if (weight_stream)
            std::cerr << "WEIGHT_STREAM staging_bytes=" << 2*weight_stream->tile_bytes()
                      << " gpu_layers=" << gpu_layers_offloaded << "/" << cfg.n_layer
                      << " cuda_tile_bytes=" << (d_weight_tile ? stream_budget/2 : 0)
                      << " cuda_streamed_bytes=" << streamed_cuda_bytes
                      << " cached_bytes=" << projection_cache->used() << " hits=" << projection_cache->hits()
                      << " cumulative_tiles=" << weight_stream->reads()
                      << " cumulative_bytes=" << weight_stream->delivered_bytes()
                      << " prompt_tokens=" << max_prompt-prefix_len << " prompt_s=" << prompt_s << "\n";
        if (flash_kv_cfg.prefetch_stats) print_prefetch(cached_kv_);
        if (cfg.is_moe && std::getenv("BHRAMA_MOE_STATS")) {
            const auto ms = moe_vram_cache.stats();
            std::cerr << "MOE_CACHE gpu_layers=" << gpu_layers_offloaded << "/" << cfg.n_layer
                      << " hits=" << ms.hits << " misses=" << ms.misses
                      << " evictions=" << ms.evictions << " resident=" << ms.resident_experts
                      << " prefetch_req=" << ms.prefetch_requests << " prefetch_hits=" << ms.prefetch_hits
                      << " used_bytes=" << ms.used_bytes << " budget_bytes=" << ms.budget_bytes
                      << " expert_h2d_bytes=" << ms.h2d_bytes
#ifdef BHRAMA_USE_CUDA
                      << " cuda_h2d=" << m.h2d << " cuda_d2h=" << m.d2h
                      << " cuda_kernels=" << m.kernels << " cuda_kernel_ms=" << m.kernel_ms
#endif
                      << "\n";
        }
        return true;
        } catch (const std::exception& e) {
            std::cerr << "[BhramaEngine] inference failed: " << e.what() << "\n";
#ifdef BHRAMA_USE_CUDA
            bhrama_cuda::synchronize();
#endif
            {
                std::lock_guard<std::mutex> reset_lock(kv_cache_mtx_);
                cached_tokens_.clear();
                cached_logits_.clear();
                cached_kv_.reset();
            }
            if (error) *error = e.what();
            return false;
        }
    }
};

// ---------------------------------------------------------------------------
// OpenAI-Compatible HTTP/1.1 Server (WinSock2)
// ---------------------------------------------------------------------------
static std::string build_prompt_from_messages(
    const json::Value* messages,
    const std::string& chat_template,
    const json::Value* tools_val = nullptr,
    bool enable_thinking = false,
    architecture::ModelArchitecture arch = architecture::ModelArchitecture::Unknown
) {
    if (!messages || messages->type != json::Value::Array) return "";
    const bool use_chatml = (chat_template == "chatml" || chat_template.find("qwen") != std::string::npos);
    const bool use_qwen3 = (
        arch == architecture::ModelArchitecture::Qwen3 ||
        arch == architecture::ModelArchitecture::Qwen3Moe ||
        chat_template.find("qwen3") != std::string::npos ||
        (tools_val && tools_val->type == json::Value::Array && !tools_val->arr_val.empty())
    );
    if (use_chatml && use_qwen3) {
        std::vector<bhrama::agent::ChatMessage> chat_msgs;
        chat_msgs.reserve(messages->arr_val.size());
        for (const auto& m : messages->arr_val) {
            bhrama::agent::ChatMessage cm;
            if (const auto* r = m.get("role")) cm.role = r->as_string("user");
            else cm.role = "user";
            if (const auto* c = m.get("content")) cm.content = c->as_string("");
            if (const auto* rc = m.get("reasoning_content")) cm.reasoning_content = rc->as_string("");
            chat_msgs.push_back(std::move(cm));
        }
        std::vector<bhrama::agent::ToolDefinition> tools;
        if (tools_val && tools_val->type == json::Value::Array) {
            for (const auto& tv : tools_val->arr_val) {
                const auto* fn = tv.get("function");
                const json::Value* src = fn ? fn : &tv;
                bhrama::agent::ToolDefinition td;
                if (const auto* nm = src->get("name")) td.name = nm->as_string("");
                if (const auto* ds = src->get("description")) td.description = ds->as_string("");
                if (!td.name.empty()) tools.push_back(std::move(td));
            }
        }
        return bhrama::agent::serialize_qwen3_chat(chat_msgs, tools, true, enable_thinking);
    }
    if (use_chatml) {
        std::ostringstream oss;
        for (const auto& m : messages->arr_val) {
            const auto* r = m.get("role");
            const auto* c = m.get("content");
            std::string role = r ? r->as_string("user") : "user";
            std::string content = c ? c->as_string("") : "";
            oss << "<|im_start|>" << role << "\n" << content << "<|im_end|>\n";
        }
        oss << "<|im_start|>assistant\n";
        return oss.str();
    }
    std::ostringstream oss;
    for (const auto& m : messages->arr_val) {
        const auto* r = m.get("role");
        const auto* c = m.get("content");
        std::string role = r ? r->as_string("user") : "user";
        std::string content = c ? c->as_string("") : "";
        oss << "<|" << role << "|>\n" << content << "\n";
    }
    oss << "<|assistant|>\n";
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

// The desktop HTTP client closes its private connection on cancellation.
// Poll between chunks only, never from a kernel or a pool worker.
static bool client_disconnected(SOCKET s) {
    fd_set readable;
    FD_ZERO(&readable);
    FD_SET(s,&readable);
    timeval timeout{};
    if (::select(0,&readable,nullptr,nullptr,&timeout)<=0) return false;
    char byte;
    return ::recv(s,&byte,1,MSG_PEEK)<=0;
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
        std::string resp = "{\"object\":\"list\",\"data\":[{\"id\":\"" + json::escape(alias) + "\",\"object\":\"model\",\"owned_by\":\"bhrama-engine\"," +
            "\"gpu_layers\":" + std::to_string(engine.gpu_layers_offloaded) +
            ",\"total_layers\":" + std::to_string(engine.cfg.n_layer) + "}]}";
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
        const auto* tools_val = req.get("tools");
        bool enable_thinking = req.get("enable_thinking") ? req.get("enable_thinking")->as_bool(false) : false;
        std::string prompt = build_prompt_from_messages(msgs, engine.cfg.chat_template, tools_val, enable_thinking, engine.cfg.architecture);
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
            std::string generation_error;
            const bool generated = engine.generate(prompt, max_tokens, temp, [&](const std::string& delta) -> bool {
                std::string chunk = "data: {\"id\":\"bhrama-1\",\"object\":\"chat.completion.chunk\",\"model\":\"" +
                    json::escape(alias) + "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" +
                    json::escape(delta) + "\"},\"finish_reason\":null}]}\n\n";
                return send_str(client, chunk);
            }, top_k, top_p, repeat_penalty, &generation_error, 0, 0,
               (engine.trim_forwards || engine.hybrid_rows>1) ? std::function<bool()>([client]{return client_disconnected(client);})
                                    : std::function<bool()>{});
            if (!generated) send_str(client, "event: error\ndata: {\"error\":{\"message\":\"" + json::escape(generation_error) + "\"}}\n\n");
            send_str(client, "data: {\"id\":\"bhrama-1\",\"object\":\"chat.completion.chunk\",\"model\":\"" +
                json::escape(alias) + "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n");
            send_str(client, "data: [DONE]\n\n");
        } else {
            std::string full;
            std::string generation_error;
            const bool generated = engine.generate(prompt, max_tokens, temp, [&](const std::string& delta) -> bool {
                full += delta;
                return true;
            }, top_k, top_p, repeat_penalty, &generation_error);
            if (!generated) {
                send_http_json(client, 500, "Inference Failed", "{\"error\":{\"message\":\"" + json::escape(generation_error) + "\"}}");
                ::closesocket(client);
                return;
            }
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
              << (engine.gpu_name.empty() ? "" : ", vram_free_at_load_MiB=" + std::to_string(engine.gpu_free_vram_at_load_bytes / (1024.0 * 1024.0)) +
                    ", vram_weight_budget_MiB=" + std::to_string(engine.gpu_weight_budget_bytes / (1024.0 * 1024.0)) +
                    ", vram_reserved_by_engine_MiB=" + std::to_string(engine.gpu_workspace_bytes / (1024.0 * 1024.0)))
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
// Entry Point (native CLI)
// ---------------------------------------------------------------------------
#include "core/native/cli.hpp"
int main(int argc, char** argv) {
    if (argc > 1 && std::string_view(argv[1]) == "--experimental-cpu")
        return bhrama::native::run(argc, argv);
    std::string model_path;
    std::string alias = "local-model";
    std::string host = "127.0.0.1";
    std::string cli_prompt;
    bool inspect_model = false;
    bool dump_compatibility_json = false;
    bool tokenize_only = false;
    int port = 8080;
    int threads = 4;
    int ctx_size = 2048;
    int max_tokens = 128;
    int ngl = -1;
    auto weight_mode = bhrama::weights::WeightMode::Sync;
    bool stream_cuda = false;
    size_t stream_budget = 0, cache_budget = 0;
    std::string load_mode = "auto";
    std::string attention_backend = "auto", prefill_mode="reference";
    int prefill_batch=64, prefill_chunk=128;
    bool prefill_stats=false;
    std::string ssd_cache_dir;
    float cli_temp = 0.0f;
    int cli_top_k = 20;
    float cli_top_p = 0.95f;
    float cli_repeat_penalty = 1.05f;
    uint32_t cli_seed = 0;
    int cli_thinking_budget = 0;
    bhrama::flash_kv::BhramaFlashKVConfig flash_kv_cfg;
#ifdef BHRAMA_CPU_DIAGNOSTICS
    bool print_cpu_diag = false;
    bool cpu_kernel_bench = false;
    bool cpu_kernel_scalar = false;
    int cpu_bench_repetitions = 7;
    int cpu_bench_iterations = 3;
#endif

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&](std::string& dst) {
            if (i + 1 < argc) dst = argv[++i];
        };
        auto next_int = [&](int& dst) {
            if (i + 1 < argc) dst = std::atoi(argv[++i]);
        };
        if (arg=="--help" || arg=="-h") {
            std::cout<<"BhramaEngine -m MODEL [-p PROMPT] [-n TOKENS] [-t THREADS] [-c CONTEXT]\n"
                     <<"  BhramaEngine --experimental-cpu -m MODEL -p PROMPT [--image FILE --mmproj PROJECTOR] [-n TOKENS] [-t THREADS]\n"
                     <<"  --inspect-model MODEL.gguf  --dump-compatibility-json\n"
                     <<"  --task generate  --load-mode cpu|gpu|auto  --attention-backend auto|cpu|cuda\n"
                     <<"  --weight-stream-mb 1..2048 (two CPU staging buffers, total MiB)\n"
                     <<"  --weight-cache-mb 1..65536 (optional additional CPU weight cache)\n"
                     <<"  --placement fixed|mapped|auto (native preview, auto respects --expert-vram-mb)\n"
                     <<"  Native preview: --stream-ffn [--expert-vram-mb N] [--no-expert-prefetch] [--mtp 1..8]\n"
                     <<"  --flash-weight sync|pinned|async|both (with --weight-stream-cuda)\n"
                     <<"  --weight-stream-cuda (use one additional VRAM tile for streamed GEMV)\n"
                     <<"  Omit -p for a text server. Native options include --flash-kv --prefill-mode auto.\n";
            return 0;
        }
        if (arg == "--version" || arg == "-v") {
            std::cout << bhrama::ENGINE_VERSION << "\n";
            return 0;
        } else if(arg=="--task") {
            if (i + 1 >= argc || std::string(argv[++i]) != "generate") {
                std::cerr << "Only --task generate is supported\n";
                return 2;
            }
        } else if(arg=="--inspect-model") {
            next(model_path);
            inspect_model = true;
        } else if(arg=="--tokenize") {
            tokenize_only = true;
        } else if(arg=="--prompt-file") {
            std::string pfile;
            next(pfile);
            std::ifstream pfs(pfile, std::ios::binary);
            if (!pfs) { std::cerr << "Cannot open prompt file: " << pfile << "\n"; return 1; }
            cli_prompt.assign(std::istreambuf_iterator<char>(pfs), std::istreambuf_iterator<char>());
        } else if(arg=="--temp") {
            std::string v; next(v); cli_temp = std::strtof(v.c_str(), nullptr);
        } else if(arg=="--top-k") {
            next_int(cli_top_k);
        } else if(arg=="--top-p") {
            std::string v; next(v); cli_top_p = std::strtof(v.c_str(), nullptr);
        } else if(arg=="--repeat-penalty") {
            std::string v; next(v); cli_repeat_penalty = std::strtof(v.c_str(), nullptr);
        } else if(arg=="--seed") {
            int s = 0; next_int(s); cli_seed = static_cast<uint32_t>(s);
        } else if(arg=="--thinking-budget") {
            next_int(cli_thinking_budget);
        } else if(arg=="--dump-compatibility-json") {
            dump_compatibility_json = true;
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
        } else if (arg == "--flash-weight") {
            std::string value;
            next(value);
            try { weight_mode = bhrama::weights::parse_mode(value); }
            catch (const std::invalid_argument& e) { std::cerr << e.what() << "\n"; return 1; }
            if (weight_mode >= bhrama::weights::WeightMode::Predict) {
                std::cerr << "Predictive modes require --experimental-cpu hybrid execution\n";
                return 1;
            }
        } else if (arg == "--weight-stream-cuda") {
            stream_cuda = true;
        } else if (arg == "--weight-stream-mb" || arg == "--weight-cache-mb") {
            std::string value;
            next(value);
            unsigned mb = 0;
            const unsigned limit = arg == "--weight-stream-mb" ? 2048 : 65536;
            auto result = std::from_chars(value.data(), value.data()+value.size(), mb);
            if (result.ec != std::errc{} || result.ptr != value.data()+value.size() || !mb || mb > limit) {
                std::cerr << arg << " requires 1.." << limit << " MiB\n";
                return 2;
            }
            (arg == "--weight-stream-mb" ? stream_budget : cache_budget) = size_t(mb) << 20;
        } else if (arg == "--load-mode") {
            next(load_mode);
        } else if (arg == "--attention-backend") {
            next(attention_backend);
        } else if (arg == "--ssd-cache-dir") {
            next(ssd_cache_dir);
        } else if (arg=="--kv-selection") {
            using bhrama::flash_kv::Selection;
            std::string mode;
            next(mode);
            if(mode=="exact") flash_kv_cfg.selection=Selection::Exact;
            else if(mode=="importance") flash_kv_cfg.selection=Selection::Importance;
            else if(mode=="hybrid") flash_kv_cfg.selection=Selection::Hybrid;
            else if(mode=="recent") flash_kv_cfg.selection=Selection::Recent;
            else return 1;
        } else if (arg=="--kv-selection-budget" || arg=="--kv-selection-recent-window") {
            int n=0;
            next_int(n);
            if(n<1) return 1;
            (arg=="--kv-selection-budget" ? flash_kv_cfg.selection_budget : flash_kv_cfg.recent_window)=n;
        } else if (arg=="--kv-selection-percent") {
            int n=0;
            next_int(n);
            if(n<1 || n>100) return 1;
            flash_kv_cfg.selection_percent=n;
        } else if (arg=="--kv-selection-stats") {
            flash_kv_cfg.selection_stats=true;
        } else if (arg=="--kv-block-size") {
            int n=0;
            next_int(n);
            if(n<1 || n>256) return 1;
            flash_kv_cfg.block_size_tokens=n;
        } else if (arg=="--prefill-mode") {
            next(prefill_mode);
            if (prefill_mode!="reference" && prefill_mode!="cpu" && prefill_mode!="auto" && prefill_mode!="cuda") return 1;
        } else if (arg=="--prefill-stats") {
            prefill_stats=true;
        } else if (arg=="--prefill-batch-size" || arg=="--prefill-chunk-size") {
            int n=0;
            next_int(n);
            if (n<1 || n>4096) return 1;
            (arg=="--prefill-batch-size" ? prefill_batch : prefill_chunk)=n;
        } else if (arg=="--kv-policy" || arg=="--kv-min" || arg=="--kv-max" || arg=="--kv-margin-ms" || arg=="--kv-frequency" || arg=="--kv-recent" || arg=="--kv-progression") {
            std::string value;
            next(value);
            if (!flash_kv_cfg.prediction.option(arg,value)) return 1;
        } else if (arg == "--kv-prefetch") {
            std::string mode;
            next(mode);
            if(!flash_kv_cfg.lookahead.parse(mode))return 1;
            flash_kv_cfg.enable_prefetch = mode != "off";
        } else if(arg=="--kv-timeline"){
            flash_kv_cfg.lookahead.trace=true;
            flash_kv_cfg.prefetch_stats=true;
        } else if(arg=="--kv-pinned-mb" || arg=="--kv-reserve-mb"){
            int n=0;next_int(n);
            if(n<1 || n>16384)return 1;
            (arg=="--kv-pinned-mb"?flash_kv_cfg.lookahead.pinned:flash_kv_cfg.lookahead.reserve)=size_t(n)<<20;
        } else if (arg == "--kv-prefetch-stats") {
            flash_kv_cfg.prefetch_stats = true;
        } else if (arg == "--kv-prefetch-lookahead" || arg == "--kv-prefetch-max-inflight" ||
                   arg == "--kv-prefetch-vram-mb" || arg == "--kv-prefetch-ram-mb") {
            int n = 0;
            next_int(n);
            if (n < 1 || n > 4096) return 1;
            if (arg == "--kv-prefetch-lookahead") flash_kv_cfg.prefetch_lookahead_layers = n;
            else if (arg == "--kv-prefetch-max-inflight") flash_kv_cfg.prefetch_inflight = n;
            else if (arg == "--kv-prefetch-vram-mb") flash_kv_cfg.prefetch_vram = uint64_t(n)<<20;
            else flash_kv_cfg.prefetch_ram = uint64_t(n)<<20;
        } else if (arg == "--flash-kv") {
            flash_kv_cfg.enabled = true;
        } else if (arg == "--flash-kv-vram-mb") {
            int mb = 0;
            next_int(mb);
            flash_kv_cfg.vram_budget_bytes = uint64_t(std::max(1, mb))*1024*1024;
        } else if (arg == "--flash-kv-ram-mb") {
            int mb = 512;
            next_int(mb);
            flash_kv_cfg.ram_budget_bytes = static_cast<uint64_t>(std::max(1, mb)) * 1024ULL * 1024ULL;
        } else if (arg == "--flash-kv-dir") {
            std::string dir;
            next(dir);
            flash_kv_cfg.cache_directory = dir;
        } else if (arg == "--no-webui") {
            // accepted for BrahmaDesk CLI compatibility
#ifdef BHRAMA_CPU_DIAGNOSTICS
        } else if (arg == "--cpu-diagnostics") {
            print_cpu_diag = true;
        } else if (arg == "--cpu-kernel-bench") {
            cpu_kernel_bench = true;
        } else if (arg == "--cpu-force-scalar") {
            cpu_kernel_scalar = true;
        } else if (arg == "--cpu-bench-repetitions") {
            next_int(cpu_bench_repetitions);
        } else if (arg == "--cpu-bench-iterations") {
            next_int(cpu_bench_iterations);
#endif
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            return 2;
        }
    }

    if (dump_compatibility_json) {
        std::cout << bhrama::architecture::compatibility_manifest_json();
        return 0;
    }
    if (tokenize_only) {
        if (model_path.empty()) {
            std::cerr << "Usage: BhramaEngine.exe -m <model.gguf> --tokenize -p <text>\n";
            return 1;
        }
        bhrama::GGUFFile gguf;
        std::string tok_err;
        if (!gguf.load(model_path, tok_err)) {
            std::cerr << "[Tokenizer] ERROR: " << tok_err << "\n";
            return 2;
        }
        bhrama::Tokenizer tok;
        tok.init(gguf);
        auto ids = tok.encode(cli_prompt, false);
        std::cout << "[";
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i) std::cout << ",";
            std::cout << ids[i];
        }
        std::cout << "]\n";
        return 0;
    }
    if (inspect_model) {
        if (model_path.empty()) {
            std::cerr << "Usage: BhramaEngine.exe --inspect-model <model.gguf>\n";
            return 1;
        }
        bhrama::GGUFFile gguf;
        std::string inspect_error;
        if (!gguf.load(model_path, inspect_error)) {
            std::cerr << "[Architecture] ERROR: " << inspect_error << "\n";
            return 2;
        }
        auto report = bhrama::architecture::make_compatibility_report(
            model_path, bhrama::architecture_metadata_view(gguf), bhrama::architecture_tensor_view(gguf),
            gguf.architecture_conflicts);
        std::cout << bhrama::architecture::render_compatibility_report(report);
        return 0;
    }

    if (flash_kv_cfg.selection!=bhrama::flash_kv::Selection::Exact &&
        (!flash_kv_cfg.enabled || (bool(flash_kv_cfg.selection_budget)==bool(flash_kv_cfg.selection_percent)) || !flash_kv_cfg.recent_window)) {
        std::cerr<<"Sparse selection requires FlashKV, a block budget and a recent window\n";
        return 1;
    }
    if (model_path.empty()) {
        std::cerr << "Usage: BhramaEngine.exe -m <model.gguf> [--host 127.0.0.1] [--port 8080] [-c 2048] [-t 4] [-ngl -1] [--load-mode auto|cpu|cpu+ram|hybrid|cpu+gpu|cpu+ram+gpu|cpu+ram+ssd+gpu|gpu] [--attention-backend auto|cpu|cuda] [--flash-kv] [--ssd-cache-dir <dir>] [-p \"prompt\"]\n";
        return 1;
    }

    bhrama::TransformerEngine engine;
    engine.prefill_mode=prefill_mode;
    engine.prefill_stats=prefill_stats;
    engine.prefill_batch=prefill_batch;
    if (weight_mode != bhrama::weights::WeightMode::Sync && !stream_cuda) {
        std::cerr << "Dense FlashWeight requires --weight-stream-cuda\n";
        return 1;
    }
    engine.weight_mode = weight_mode;
    engine.stream_cuda = stream_cuda;
    if ((stream_cuda || cache_budget) && !stream_budget) {
        std::cerr << "--weight-stream-cuda or --weight-cache-mb requires --weight-stream-mb\n";
        return 2;
    }
    engine.cache_budget = cache_budget;
    engine.stream_budget = stream_budget;
    engine.prefill_chunk=prefill_chunk;
    if(flash_kv_cfg.lookahead.enabled && (!flash_kv_cfg.enabled ||
        flash_kv_cfg.selection!=bhrama::flash_kv::Selection::Exact)){
        std::cerr<<"lookahead requires --flash-kv with exact attention\n";
        return 2;
    }
    engine.flash_kv_cfg = flash_kv_cfg;
    if (attention_backend == "cpu") engine.attention_mode = bhrama::AttentionExecutionMode::CPU;
    else if (attention_backend == "cuda") engine.attention_mode = bhrama::AttentionExecutionMode::CUDA;
    else if (attention_backend == "auto") engine.attention_mode = bhrama::AttentionExecutionMode::AUTO;
    else {
        std::cerr << "[BhramaEngine] ERROR: --attention-backend must be auto, cpu, or cuda\n";
        return 1;
    }
    std::string err;
    if (!engine.load(model_path, ctx_size, threads, err, ngl, load_mode, ssd_cache_dir)) {
        std::cerr << "[BhramaEngine] ERROR: " << err << "\n";
        return 1;
    }

    const auto& compatibility = engine.last_compatibility_report;
    std::cerr << "[Architecture] Detected: " << compatibility.detection.original_identifier
              << " | Registry entry: " << (compatibility.detection.recognized ?
                    bhrama::architecture::to_string(compatibility.detection.architecture) : "Unknown")
              << " | Native support: " << bhrama::architecture::to_string(compatibility.native_status)
              << " | Metadata: " << (compatibility.metadata_validation.state == bhrama::architecture::ValidationState::Valid ? "PASS" : "REVIEW")
              << " | Tensor layout: " << (compatibility.tensor_validation.state == bhrama::architecture::ValidationState::Valid ? "PASS" : "REVIEW")
              << " | Execution route: NATIVE\n";

#ifdef BHRAMA_CPU_DIAGNOSTICS
    if (cpu_kernel_bench) {
        engine.run_cpu_kernel_benchmark(cpu_bench_repetitions, cpu_bench_iterations, cpu_kernel_scalar);
        return 0;
    }
#endif

#ifdef BHRAMA_USE_CUDA
    if (const char* path = std::getenv("BHRAMA_CHECK_PREFILL")) {
        auto& cache=engine.cached_kv_;
        cache.init(engine.cfg,engine.flash_kv_cfg);
        std::ofstream out(path,std::ios::binary);
        std::vector<int> tokens;
        int pos=0;
        for(int n : {1,7,16,17,34,67,99,127}) {
            if(n>engine.cfg.max_seq_len) return 2;
            while(int(tokens.size())<n) tokens.push_back((100+31*int(tokens.size()))%engine.cfg.n_vocab);
            engine.prefill(tokens,pos,cache,engine.scratch_);
            out.write(reinterpret_cast<const char*>(engine.scratch_.logits.data()),engine.cfg.n_vocab*sizeof(float));
        }
        const auto bytes=sizeof(float)*engine.cfg.n_head_kv*engine.cfg.head_dim;
        for(int l=0;l<engine.cfg.n_layer;++l) for(int t=0;t<pos;++t) {
            if(!cache.acquire(l,t)) return 3;
            for(auto ptr : {cache.k_ptr_read(l,t),cache.v_ptr_read(l,t)}) {
                if(!ptr) return 3;
                out.write(reinterpret_cast<const char*>(ptr),bytes);
            }
            cache.release(l,t);
        }
        out.close();
        cache.reset();
        engine.release_gpu();
        return out ? 0 : 4;
    }
    if (const char* count = std::getenv("BHRAMA_VALIDATE_TOKENS")) {
        const int n = std::stoi(count);
        if (n < 1 || n > engine.cfg.max_seq_len) return 2;
        if (auto path = std::getenv("BHRAMA_TRACE")) {
            engine.checkpoints.open(path, std::ios::binary);
            if (!engine.checkpoints) return 2;
        }
        auto& cache = engine.cached_kv_;
        cache.init(engine.cfg, engine.flash_kv_cfg);
        auto slot = bhrama_cuda::activation_buffer(bhrama_cuda::ActivationSlot::X);
        bhrama_cuda::Profile m;
        if (std::getenv("BHRAMA_PROFILE")) bhrama_cuda::profile(&m);
        for (int i=0; i<n; ++i) {
            engine.forward_into((100+i*31)%engine.cfg.n_vocab, i, cache, engine.scratch_);
            if (slot != bhrama_cuda::activation_buffer(bhrama_cuda::ActivationSlot::X)) return 3;
        }
        bhrama_cuda::profile(nullptr);
        auto st = cache.storage->get_statistics();
        std::cout << "layers=" << engine.gpu_layers_offloaded << " tokens=" << n << " ram=" << st.ram_used_bytes
                  << " vram=" << st.vram_used_bytes << " ssd=" << st.ssd_used_bytes
                  << " direct=" << st.direct << " table_and_kv_h2d=" << st.h2d << " kv_d2h=" << st.d2h << " H2D=" << m.h2d << " uploads=" << m.uploads << " upload_ms=" << m.upload_ms
                  << " D2H=" << m.d2h << " downloads=" << m.downloads << " download_ms=" << m.download_ms
                  << " kernels=" << m.kernels << " kernel_ms=" << m.kernel_ms << " wait_ms=" << m.wait_ms << "\n";
        engine.print_prefetch(cache);
        cache.reset();
        engine.release_gpu();
        return m.failed || bhrama_cuda::activation_bytes() != 0 ? 4 : 0;
    }
#endif
    if (!cli_prompt.empty()) {
#ifdef BHRAMA_CPU_DIAGNOSTICS
        if (print_cpu_diag) {
            std::string warmup_error;
            if (!engine.generate("Warmup request. " + cli_prompt, std::min(16, std::max(1, max_tokens)), 0.0f,
                            [](const std::string&) { return true; }, 40, 0.9f, 1.1f, &warmup_error)) {
                std::cerr << "[BhramaEngine] warmup failed: " << warmup_error << "\n";
                return 1;
            }
            engine.reset_inference_cache_for_diagnostics();
            engine.reset_cpu_diagnostics();
        }
#endif
        std::string generation_error;
        if (!engine.generate(cli_prompt, max_tokens, cli_temp, [](const std::string& tok) {
            std::cout << tok << std::flush;
            return true;
        }, cli_top_k, cli_top_p, cli_repeat_penalty, &generation_error, cli_seed, cli_thinking_budget)) {
            std::cerr << "[BhramaEngine] ERROR: " << generation_error << "\n";
            return 1;
        }
        std::cout << "\n";
#ifdef BHRAMA_CPU_DIAGNOSTICS
        if (print_cpu_diag) engine.print_cpu_diagnostics(std::cerr);
#endif
        return 0;
    }

    return bhrama::run_server(engine, host, port, alias);
}

#pragma once
#include "packed_dot.hpp"
#include <cstdint>
#include <vector>
// Included after the engine's CPU pool and GGUF kernels.
namespace bhrama::native {
using V = std::vector<float>;
using S = std::string;
inline void check(bool ok, const S &what) {
    if (!ok)
        throw std::runtime_error(what);
}
inline float silu(float x) { return x / (1 + std::exp(-x)); }
inline float gelu(float x) { return .5f * x * (1 + std::tanh(.79788456f * x * (1 + .044715f * x * x))); }
inline V part(const V &x, size_t i, size_t n) {
    check(i <= x.size() && n <= x.size() - i, "invalid tensor slice");
    return {x.begin() + i, x.begin() + i + n};
}
inline void add(V &x, const V &y, float scale = 1) {
    check(x.size() == y.size(), "residual size mismatch");
    for (size_t i = 0; i < x.size(); ++i)
        x[i] += scale * y[i];
}
inline void softmax(V &x, float sink = -INFINITY) {
    check(!x.empty(), "empty softmax");
    float hi = std::max(sink, *std::max_element(x.begin(), x.end()));
    float sum = std::exp(sink - hi);
    for (auto &a : x)
        sum += a = std::exp(a - hi);
    check(sum > 0 && std::isfinite(sum), "non-finite attention");
    for (auto &a : x)
        a /= sum;
}
struct Weights {
    GGUFFile file;
    // Retain every mapping for as long as tensor descriptors can be accessed.
    std::vector<std::unique_ptr<GGUFFile>> shards;
    PersistentThreadPool &pool;
    bool parallel_decode_router=false, fast_logit_check=false;
    struct Timings {
        bool active=false;
        bool decode_detail=false;
        double final_norm=0, logits=0;
        double router=0, dispatch=0, experts=0, attention=0, kv=0, head=0, lookup=0, admission=0, allocation=0, download=0;
        struct Layer {
            double attention_total=0, attention_norm=0, qkv=0, qk_norm=0, rope=0, kv_write=0;
            double attention_api=0, attention_kernel=0, attention_h2d=0, attention_d2h=0, attention_sync=0;
            double attention_output=0, ffn_norm=0, router=0, dispatch=0, expert_total=0;
            double expert_projection_wall=0, expert_output_download=0;
            uint64_t attention_calls=0, expert_calls=0, expert_projection_calls=0;
            double residual=0, selection=0, combine=0, predict=0, lookup=0;
            double weight_copy=0, gemv=0, fence=0, gap=0, expert_launch=0, input_upload=0;
            double score=0, attn_wait=0, attn_launch=0, softmax_cycles=0, aggregation_cycles=0;
            double kv_stage=0, notify=0, join=0;
            double read_wait=0, read_service=0, read_queue=0, mapped_copy=0;
            uint64_t hits=0, misses=0, evicted=0, uploaded=0, launches=0, selected=0;
            std::vector<uint32_t> route;
        };
        enum class LayerField {
            attention_total, attention_norm, qkv, qk_norm, rope, kv_write, attention_api,
            attention_output, ffn_norm, router, dispatch, expert_total,
            expert_projection_wall, expert_output_download
        };
        std::vector<Layer> per_layer;
        bool collecting_prefill=false;
        uint64_t prefill_tokens=0;
        double start() const {return active ? weights::clock_ms() : 0;}
        void stop(double &sum,double t) const {if(t)sum+=weights::clock_ms()-t;}
        void stop_layer(int layer,LayerField field,double t) {
            if(!t || !active || layer<0 || size_t(layer)>=per_layer.size())return;
            auto &r=per_layer[size_t(layer)];
            double *sum=nullptr;
            switch(field) {
            case LayerField::attention_total:sum=&r.attention_total;break;
            case LayerField::attention_norm:sum=&r.attention_norm;break;
            case LayerField::qkv:sum=&r.qkv;break;
            case LayerField::qk_norm:sum=&r.qk_norm;break;
            case LayerField::rope:sum=&r.rope;break;
            case LayerField::kv_write:sum=&r.kv_write;break;
            case LayerField::attention_api:sum=&r.attention_api;break;
            case LayerField::attention_output:sum=&r.attention_output;break;
            case LayerField::ffn_norm:sum=&r.ffn_norm;break;
            case LayerField::router:sum=&r.router;break;
            case LayerField::dispatch:sum=&r.dispatch;break;
            case LayerField::expert_total:sum=&r.expert_total;break;
            case LayerField::expert_projection_wall:sum=&r.expert_projection_wall;break;
            case LayerField::expert_output_download:sum=&r.expert_output_download;break;
            }
            if(sum)*sum+=weights::clock_ms()-t;
        }
    } timing;
    S arch;
    Weights(const S &path, PersistentThreadPool &p) : pool(p) {
        S err;
        if (!file.load(path, err))
            throw std::runtime_error(err);
        check(file.architecture_conflicts.empty() && file.meta("general.architecture"),
              "missing or conflicting architecture");
        arch = file.meta("general.architecture")->str;
        validate_payload(file);
        const auto count = file.meta("split.count") ? file.meta("split.count")->as_int() : 1;
        check(count > 0 && count <= 1024, "invalid GGUF shard count");
        if (count == 1)
            return;
        auto suffix = [&](int index) {
            std::ostringstream result;
            result << "-" << std::setw(5) << std::setfill('0') << index << "-of-" << std::setw(5) << count
                   << ".gguf";
            return result.str();
        };
        auto total = file.meta("split.tensors.count");
        check(path.ends_with(suffix(1)) && file.meta("split.no") && file.meta("split.no")->as_int(-1) == 0 &&
                  total && total->as_int() > 0,
              "open the first numbered shard with valid split metadata");
        auto prefix = path.substr(0, path.size() - suffix(1).size());
        for (int index = 2; index <= count; ++index) {
            auto next = std::make_unique<GGUFFile>();
            S filename = prefix + suffix(index);
            if (!next->load(filename, err))
                throw std::runtime_error(filename + ": " + err);
            auto match = [&](S key, int64_t value) {
                auto m = next->meta(key);
                return m && m->as_int(-1) == value;
            };
            auto identifier = next->meta("general.architecture");
            check(next->architecture_conflicts.empty() && (!identifier || identifier->str == arch) &&
                      match("split.count", count) && match("split.no", index - 1) &&
                      match("split.tensors.count", total->as_int()),
                  "mismatched GGUF shard " + filename);
            validate_payload(*next);
            file.tensors.merge(next->tensors);
            check(next->tensors.empty(), "duplicate tensor in " + filename);
            shards.push_back(std::move(next));
        }
        check(file.tensors.size() == total->as_int(), "incomplete split model");
    }
    static void validate_payload(const GGUFFile &file) {
        for (auto &[name, t] : file.tensors) {
            check(t.ne0() <= 16777216 && uintptr_t(t.data) % 2 == 0 &&
                      (t.type != GGMLType::F32 || uintptr_t(t.data) % 4 == 0),
                  "invalid width or alignment: " + name);
            size_t bs = ggml_block_size(t.type);
            check(bs && t.ne0() % bs == 0 && t.row_bytes(), "unsupported type or alignment: " + name);
            size_t available = file.file_size() - size_t(t.data - file.raw_base());
            for (unsigned i = 1; i < t.n_dims; i++)
                available /= t.dims[i];
            check(t.row_bytes() <= available, "truncated tensor: " + name);
        }
    }
    int number(S key, int fallback = 0) const {
        auto m = file.meta(arch + "." + key);
        if (!m)
            return fallback;
        auto x = m->as_int(-1);
        check(x >= 0 && x <= 1048576, "invalid " + key);
        return int(x);
    }
    float real(S key, float fallback) const {
        auto m = file.meta(arch + "." + key);
        return m ? m->as_float(fallback) : fallback;
    }
    bool has(S name) const { return file.tensor(name) != nullptr; }
    const GGUFTensorInfo &get(S name) const {
        auto t = file.tensor(name);
        check(t != nullptr, "missing " + name);
        return *t;
    }
    V row(S name, int i = 0) const {
        auto &t = get(name);
        check(i >= 0 && i < t.ne1() && t.n_dims <= 2 && t.ne0() <= 16777216, "bad row " + name);
        V v(t.ne0());
        dequantize_row(t.row_ptr(i), t.type, v.data(), t.ne0());
        return v;
    }
    V linear(S name, const V &x, int batch = 1, int expert = -1, bool bias = true) const {
        auto &t = get(name + ".weight");
        int n = int(t.ne0()), m = int(t.ne1());
        check(t.n_dims == (expert < 0 ? 2 : 3) && (expert < 0 || expert < t.dims[2]) && batch > 0 &&
                  size_t(n) * batch == x.size() && size_t(m) * batch <= 67108864,
              "invalid projection " + name);
        V out(size_t(m) * batch), b;
        if (bias && has(name + ".bias")) {
            b = row(name + ".bias", std::max(0, expert));
            check(b.size() == m, "invalid bias " + name);
        }
        const int64_t offset = int64_t(std::max(0, expert)) * m;
        pool.parallel_for(m, [&](int64_t start, int64_t end) {
            V tmp(batch > 1 ? n : 0);
            for (auto j = start; j < end; ++j) {
                auto ptr = t.row_ptr(offset + j);
                if(batch==1) out[j]=dot(ptr,t.type,x.data(),n);
                else {
                    dequantize_row(ptr,t.type,tmp.data(),n);
                    batch_dot(tmp.data(),x.data(),n,batch,out.data()+j,m);
                }
                if(!b.empty())for(int i=0;i<batch;++i)out[i*m+j]+=b[j];
            }
        });
        return out;
    }
    V norm(S name, V x, float eps, bool center = false) const {
        auto w = row(name + ".weight");
        V b;
        if (center)
            b = row(name + ".bias");
        check(x.size() % w.size() == 0 && (!center || b.size() == w.size()), "bad norm " + name);
        for (size_t i = 0; i < x.size(); i += w.size()) {
            float mean =
                center ? std::accumulate(x.begin() + i, x.begin() + i + w.size(), 0.f) / w.size() : 0;
            float sum = 0;
            for (size_t j = 0; j < w.size(); ++j) {
                float z = x[i + j] - mean;
                sum += z * z;
            }
            float r = 1 / std::sqrt(sum / w.size() + eps);
            for (size_t j = 0; j < w.size(); ++j)
                x[i + j] = (x[i + j] - mean) * r * w[j] + (center ? b[j] : 0);
        }
        return x;
    }
};
} // namespace bhrama::native

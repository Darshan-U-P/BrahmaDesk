#pragma once
#include "branches.hpp"
#include "tensors.hpp"
#include "vision.hpp"
namespace bhrama::native {
struct Decoder : Weights {
    int width, layers, heads, kv, hd, vd, rot;
    float eps;
    bool gemma, deep;
    std::vector<V> keys, values;
    std::vector<Recurrent> recurrent;
    std::unique_ptr<moe::StreamedExperts> experts;
    Tokenizer tokenizer;
    Decoder(const S &path, PersistentThreadPool &p) : Weights(path, p) {
        check(arch == "llama" || arch == "mistral" || arch == "mixtral" || arch == "qwen3moe" ||
                  arch == "phi3" || arch == "gemma2" || arch == "gemma3" || arch == "gpt-oss" ||
                  arch == "mamba" || arch == "deepseek2",
              "unsupported reference model " + arch);
        width = number("embedding_length");
        layers = number("block_count");
        heads = number("attention.head_count");
        check(width && width <= 32768 && layers && layers <= 256, "invalid decoder dimensions");
        gemma = arch == "gemma2" || arch == "gemma3";
        deep = arch == "deepseek2";
        eps = real("attention.layer_norm_rms_epsilon", 1e-5f);
        if (arch == "mamba")
            recurrent.resize(layers);
        else {
            kv = deep ? heads : number("attention.head_count_kv", heads);
            check(heads && kv && heads <= 512 && heads % kv == 0, "invalid GQA heads");
            hd = number("attention.key_length", width / heads);
            vd = number("attention.value_length", hd);
            if (deep) {
                hd = number("attention.key_length_mla", hd);
                vd = number("attention.value_length_mla", vd);
            }
            rot = number("rope.dimension_count", hd);
            check(hd && vd && hd <= 1024 && vd <= 1024 && rot && rot <= hd && rot % 2 == 0,
                  "invalid attention width");
            keys.resize(layers);
            values.resize(layers);
            if (arch == "qwen3moe" || arch == "mixtral" || arch == "gpt-oss")
                check(number("expert_count") > 0, "missing expert metadata");
            if (number("expert_count") && !deep && arch != "gpt-oss") {
                check(arch == "qwen3moe" || arch == "llama" || arch == "mixtral",
                      "unrecognized expert layout");
                if (shards.empty() && has("blk.0.ffn_gate_exps.weight"))
                    experts = std::make_unique<moe::StreamedExperts>(path, 4 << 20, 32 << 20);
            }
        }
        tokenizer.init(file);
        auto &emb = get("token_embd.weight");
        check(emb.ne0() == width && emb.ne1() == tokenizer.vocab.size() && !tokenizer.vocab.empty(),
              "invalid embedding or tokenizer");
    }
    void rotate(V &data, int step, int pos, float base, bool split) {
        check(data.size() % step == 0 && base > 0, "invalid RoPE");
        V factors;
        if (has("rope_freqs.weight"))
            factors = row("rope_freqs.weight");
        else if (has("rope_factors_short.weight"))
            factors = row("rope_factors_short.weight");
        check(factors.empty() || factors.size() == rot / 2, "invalid RoPE factors");
        for (int j = 0; j < rot / 2; ++j) {
            float freq = std::pow(base, -2.f * j / rot) / (factors.empty() ? 1 : factors[j]);
            auto scaling = file.meta(arch + ".rope.scaling.type");
            float factor = real("rope.scaling.factor", 1);
            if (scaling && factor > 1 && factors.empty()) {
                if (scaling->str == "linear" &&
                    !(arch == "gemma3" && base == real("rope.freq_base_swa", 10000)))
                    freq /= factor;
                else if (scaling->str == "yarn") {
                    const float context = float(number("rope.scaling.original_context_length", 4096));
                    auto boundary = [&](float beta) {
                        return rot * std::log(context / (6.2831853f * beta)) / (2 * std::log(base));
                    };
                    float fast = std::floor(boundary(real("rope.scaling.yarn_beta_fast", 32))),
                          slow = std::ceil(boundary(real("rope.scaling.yarn_beta_slow", 1)));
                    float blend = std::clamp((j - fast) / std::max(.001f, slow - fast), 0.f, 1.f);
                    freq *= 1 - blend + blend / factor;
                }
            }
            float angle = pos * freq;
            float c = std::cos(angle), s = std::sin(angle);
            for (size_t i = deep ? step - rot : 0; i < data.size(); i += step) {
                auto &a = data[i + (split ? j : 2 * j)];
                auto &b = data[i + (split ? j + rot / 2 : 2 * j + 1)];
                float tmp = c * a - s * b;
                b = s * a + c * b;
                a = tmp;
            }
        }
    }
    V attend(int l, S p, const V &x, int pos) {
        V q, k, v;
        if (deep)
            mla(*this, p, x, heads, hd, vd, rot, eps, q, k, v);
        else if (has(p + "attn_qkv.weight")) {
            auto all = linear(p + "attn_qkv", x);
            check(all.size() == heads * hd + kv * (hd + vd), "invalid QKV");
            q = part(all, 0, heads * hd);
            k = part(all, q.size(), kv * hd);
            v = part(all, q.size() + k.size(), kv * vd);
        } else {
            q = linear(p + "attn_q", x);
            k = linear(p + "attn_k", x);
            v = linear(p + "attn_v", x);
        }
        check(q.size() == heads * hd && k.size() == kv * hd && v.size() == kv * vd,
              "bad attention projections");
        if (has(p + "attn_q_norm.weight") || arch == "qwen3moe" || arch == "gemma3") {
            check(get(p + "attn_q_norm.weight").ne0() == hd && get(p + "attn_k_norm.weight").ne0() == hd,
                  "invalid QK norm");
            q = norm(p + "attn_q_norm", q, eps);
            k = norm(p + "attn_k_norm", k, eps);
        }
        int window = number("attention.sliding_window");
        if ((arch == "gemma2" || arch == "gpt-oss") && l % 2 == 1)
            window = 0;
        if (arch == "gemma3" && l % 6 == 5)
            window = 0;
        float base =
            window && arch == "gemma3" ? real("rope.freq_base_swa", 10000) : real("rope.freq_base", 10000);
        bool split = arch == "qwen3moe" || arch == "phi3" || gemma || arch == "gpt-oss";
        rotate(q, hd, pos, base, split);
        rotate(k, hd, pos, base, split);
        auto &K = keys[l];
        auto &B = values[l];
        K.insert(K.end(), k.begin(), k.end());
        B.insert(B.end(), v.begin(), v.end());
        int first = window ? std::max(0, pos - window + 1) : 0;
        V out(heads * vd), scores(pos - first + 1), sinks;
        if (arch == "gpt-oss") {
            sinks = row(p + "attn_sinks.weight");
            check(sinks.size() == heads, "invalid sinks");
        }
        float scale = real("attention.scale", 1.f / std::sqrt(float(hd)));
        if (gemma && width == 4608)
            scale = 1 / std::sqrt(float(width / heads));
        auto scaling = file.meta(arch + ".rope.scaling.type");
        if (scaling && scaling->str == "yarn") {
            float mag = 1 + .1f * real("rope.scaling.yarn_log_multiplier", 1) *
                                std::log(std::max(1.f, real("rope.scaling.factor", 1)));
            scale *= mag * mag;
        }
        float cap = real("attn_logit_softcapping", 0);
        for (int h = 0; h < heads; h++) {
            int group = h / (heads / kv);
            for (int i = first; i <= pos; i++) {
                float z = scale * vec_dot_row(K.data() + size_t(i) * k.size() + group * hd, GGMLType::F32,
                                              q.data() + h * hd, hd);
                scores[i - first] = cap ? cap * std::tanh(z / cap) : z;
            }
            softmax(scores, sinks.empty() ? -INFINITY : sinks[h]);
            for (int i = first; i <= pos; i++)
                for (int j = 0; j < vd; j++)
                    out[h * vd + j] += scores[i - first] * B[size_t(i) * v.size() + group * vd + j];
        }
        return linear(p + "attn_output", out);
    }
    V forward(V x, int pos, bool logits) {
        check(x.size() == width, "bad embedding");
        if (gemma)
            for (auto &a : x)
                a *= std::sqrt(float(width));
        for (int l = 0; l < layers; l++) {
            S p = "blk." + std::to_string(l) + ".";
            auto z = norm(p + "attn_norm", x, eps);
            if (arch == "mamba") {
                add(x, recurrent[l].step(*this, p, z));
                continue;
            }
            auto a = attend(l, p, z, pos);
            if (gemma)
                a = norm(p + "post_attention_norm", a, eps);
            add(x, a);
            auto y =
                feed(*this, p, l, norm(p + (arch == "gpt-oss" ? "post_attention_norm" : "ffn_norm"), x, eps),
                     experts.get());
            if (gemma)
                y = norm(p + "post_ffw_norm", y, eps);
            add(x, y);
        }
        if (!logits)
            return {};
        auto y = linear(has("output.weight") ? "output" : "token_embd", norm("output_norm", x, eps));
        check(y.size() == tokenizer.vocab.size(), "invalid output vocabulary");
        float cap = real("final_logit_softcapping", 0);
        for (auto &a : y) {
            check(std::isfinite(a), "nonfinite logits");
            if (cap)
                a = cap * std::tanh(a / cap);
        }
        return y;
    }
};
} // namespace bhrama::native

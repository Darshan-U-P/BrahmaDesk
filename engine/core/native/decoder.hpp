#pragma once
#include "../../storage/bhrama_flash_kv/flash_kv.hpp"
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
    std::unique_ptr<Hybrid> hybrid;
    std::unique_ptr<flash_kv::FlashKVCacheStorage> flash;
    bool cuda_kv = false;
    bool batch_prefill_attention = false;
    bool batch_prefill_output_projection = false;
    void use_flash(const flash_kv::BhramaFlashKVConfig &cfg, int context) {
        check(hybrid && hd == vd, "FlashKV preview requires streamed SwiGLU and equal KV widths");
#ifndef BHRAMA_USE_CUDA
        check(!cfg.vram_budget_bytes, "CUDA KV on CPU-only build");
#endif
        cuda_kv = cfg.allow_cuda && cfg.vram_budget_bytes != 0;
        auto effective = cfg;
        effective.allow_cuda = cuda_kv;
        flash = std::make_unique<flash_kv::FlashKVCacheStorage>(effective);
        check(flash->initialize(layers, context, kv * hd), "FlashKV initialization failed");
    }
    bool capture_head = false;
    V head_input;
    Tokenizer tokenizer;
    Decoder(const S &path, PersistentThreadPool &p, const StreamOptions *opts = nullptr) : Weights(path, p) {
        if (opts || (arch == "llama" && has("blk.0.ffn_gate.0.weight")))
            hybrid = std::make_unique<Hybrid>(*this, path, opts ? *opts : StreamOptions{});
        check(arch == "llama" || arch == "mistral" || arch == "mixtral" || arch == "qwen3moe" ||
                  arch == "phi3" || arch == "gemma2" || arch == "gemma3" || arch == "gpt-oss" ||
                  arch == "mamba" || arch == "deepseek2",
              "unsupported reference model " + arch);
        width = number("embedding_length");
        layers = number("block_count");
        heads = number("attention.head_count");
        check(width && width <= 32768 && layers && layers <= 256, "invalid decoder dimensions");
        timing.per_layer.resize(size_t(layers));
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
                if (!hybrid && shards.empty() && has("blk.0.ffn_gate_exps.weight"))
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
    struct PromptQKV { V q, k, v, attention; };
    V attend(int l, S p, const V &x, int pos, bool defer_output=false, bool defer_cuda=false,
             const PromptQKV *projected=nullptr) {
        V q, k, v;
        auto stage=timing.start();
        if (projected) {
            q = part(projected->q, size_t(pos)*heads*hd, heads*hd);
            k = part(projected->k, size_t(pos)*kv*hd, kv*hd);
            v = part(projected->v, size_t(pos)*kv*vd, kv*vd);
        } else if (deep)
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
        timing.stop_layer(l,Weights::Timings::LayerField::qkv,stage);
        check(q.size() == heads * hd && k.size() == kv * hd && v.size() == kv * vd,
              "bad attention projections");
        stage=timing.start();
        if (has(p + "attn_q_norm.weight") || arch == "qwen3moe" || arch == "gemma3") {
            check(get(p + "attn_q_norm.weight").ne0() == hd && get(p + "attn_k_norm.weight").ne0() == hd,
                  "invalid QK norm");
            q = norm(p + "attn_q_norm", q, eps);
            k = norm(p + "attn_k_norm", k, eps);
        }
        timing.stop_layer(l,Weights::Timings::LayerField::qk_norm,stage);
        int window = number("attention.sliding_window");
        if ((arch == "gemma2" || arch == "gpt-oss") && l % 2 == 1)
            window = 0;
        if (arch == "gemma3" && l % 6 == 5)
            window = 0;
        float base =
            window && arch == "gemma3" ? real("rope.freq_base_swa", 10000) : real("rope.freq_base", 10000);
        bool split = arch == "qwen3moe" || arch == "phi3" || gemma || arch == "gpt-oss";
        stage=timing.start();
        rotate(q, hd, pos, base, split);
        rotate(k, hd, pos, base, split);
        timing.stop_layer(l,Weights::Timings::LayerField::rope,stage);
        auto kv_start=timing.start();
        auto &K = keys[l];
        auto &B = values[l];
        if (flash) {
            auto *key = flash->k_ptr_for_write(l, pos);
            check(key, "FlashKV key allocation failed");
            std::copy(k.begin(), k.end(), key);
            auto *value = flash->v_ptr_for_write(l, pos);
            check(value, "FlashKV value allocation failed");
            std::copy(v.begin(), v.end(), value);
        } else {
            K.insert(K.end(), k.begin(), k.end());
            B.insert(B.end(), v.begin(), v.end());
        }
        timing.stop_layer(l,Weights::Timings::LayerField::kv_write,kv_start);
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
#ifdef BHRAMA_USE_CUDA
        if (flash && cuda_kv) {
            check(!first && cap == 0 && scale == 1.f / std::sqrt(float(hd)),
                  "CUDA KV preview requires standard full attention");
            if(defer_cuda) {
                timing.stop(timing.kv,kv_start);
                return q;
            }
            bhrama::cuda_attention::AttentionTiming cuda_time;
            cuda_time.detail=timing.decode_detail;
            stage=timing.start();
            check(flash->run_cuda_attention(l, q.data(), heads, kv, hd, pos + 1, out.data(),
                                             timing.active?&cuda_time:nullptr),
                  "FlashKV attention failed, check VRAM budget and head width");
            timing.stop_layer(l,Weights::Timings::LayerField::attention_api,stage);
            if(timing.active) {
                auto &row=timing.per_layer[size_t(l)];
                row.attention_kernel+=cuda_time.kernel_ms;
                row.score+=cuda_time.score_ms;
                row.attn_launch+=cuda_time.launch_ms;
                row.attn_wait+=cuda_time.wait_ms;
                row.kv_stage+=cuda_time.staging_ms;
                row.softmax_cycles+=cuda_time.softmax_cycles;
                row.aggregation_cycles+=cuda_time.aggregation_cycles;
                row.attention_h2d+=cuda_time.h2d_ms;
                row.attention_d2h+=cuda_time.d2h_ms;
                row.attention_sync+=std::max(0.0,(weights::clock_ms()-stage)-cuda_time.kernel_ms-
                                                cuda_time.h2d_ms-cuda_time.d2h_ms-cuda_time.write_ms);
                ++row.attention_calls;
            }
            timing.stop(timing.kv,kv_start);
            if(defer_output)return out;
            stage=timing.start();
            V projected=linear(p + "attn_output", out);
            timing.stop_layer(l,Weights::Timings::LayerField::attention_output,stage);
            return projected;
        }
#endif
        // Reuse a single FlashKV lookup for all heads consuming a position.
        // Never retain a pointer across a call that could evict its block.
        if(flash && heads>1 && size_t(heads)*scores.size()<=1048576) {
            std::vector<V> logits(heads,V(scores.size()));
            for(int i=first;i<=pos;++i) {
                auto key=flash->k_ptr_for_read(l,i);
                check(key,"FlashKV key read failed");
                for(int h=0;h<heads;++h) {
                    int group=h/(heads/kv);
                    float z=scale*vec_dot_row(key+group*hd,GGMLType::F32,q.data()+h*hd,hd);
                    logits[h][i-first]=cap?cap*std::tanh(z/cap):z;
                }
            }
            for(int h=0;h<heads;++h)softmax(logits[h],sinks.empty()?-INFINITY:sinks[h]);
            for(int i=first;i<=pos;++i) {
                auto value=flash->v_ptr_for_read(l,i);
                check(value,"FlashKV value read failed");
                for(int h=0;h<heads;++h) {
                    int group=h/(heads/kv);
                    for(int j=0;j<vd;++j)out[h*vd+j]+=logits[h][i-first]*value[group*vd+j];
                }
            }
            timing.stop(timing.kv,kv_start);
            if(defer_output)return out;
            return linear(p+"attn_output",out);
        }
        for (int h = 0; h < heads; h++) {
            int group = h / (heads / kv);
            for (int i = first; i <= pos; i++) {
                const auto *key = flash ? flash->k_ptr_for_read(l, i) : K.data() + size_t(i) * k.size();
                check(key, "FlashKV key read failed");
                float z = scale * vec_dot_row(key + group * hd, GGMLType::F32, q.data() + h * hd, hd);
                scores[i - first] = cap ? cap * std::tanh(z / cap) : z;
            }
            softmax(scores, sinks.empty() ? -INFINITY : sinks[h]);
            for (int i = first; i <= pos; i++) {
                const auto *value = flash ? flash->v_ptr_for_read(l, i) : B.data() + size_t(i) * v.size();
                check(value, "FlashKV value read failed");
                for (int j = 0; j < vd; j++)
                    out[h * vd + j] += scores[i - first] * value[group * vd + j];
            }
        }
        timing.stop(timing.kv,kv_start);
        if(defer_output)return out;
        return linear(p + "attn_output", out);
    }
    V forward(V x, int pos, bool logits) {
        check(x.size() == width, "bad embedding");
        if (gemma)
            for (auto &a : x)
                a *= std::sqrt(float(width));
        for (int l = 0; l < layers; l++) {
            auto detail = timing.decode_detail ? &timing.per_layer[l] : nullptr;
            if (detail) {
                detail->notify -= pool.notify_ms;
                detail->join -= pool.join_ms;
                if (hybrid) hybrid->record_boundary(l,-1);
            }
            S p = "blk." + std::to_string(l) + ".";
            auto stage=timing.start();
            auto z = norm(p + "attn_norm", x, eps);
            timing.stop_layer(l,Weights::Timings::LayerField::attention_norm,stage);
            if (arch == "mamba") {
                add(x, recurrent[l].step(*this, p, z));
                continue;
            }
            if (flash && flash->config().enable_prefetch && !flash->config().lookahead.enabled)
                flash->schedule(l, pos, cuda_kv ? layers : 0);
            stage=detail ? timing.start() : 0;
            if (hybrid)
                hybrid->predict(l);
            if (detail) timing.stop(detail->predict,stage);
            auto start=timing.start();
            auto a = attend(l, p, z, pos);
            timing.stop(timing.attention,start);
            timing.stop_layer(l,Weights::Timings::LayerField::attention_total,start);
            if (gemma)
                a = norm(p + "post_attention_norm", a, eps);
            stage=detail ? timing.start() : 0;
            add(x, a);
            if (detail) timing.stop(detail->residual,stage);
            if(flash && flash->config().lookahead.enabled)
                flash->schedule(l,pos,cuda_kv?layers:0,true,x);
            stage=timing.start();
            auto ffn_input=norm(p + (arch == "gpt-oss" ? "post_attention_norm" : "ffn_norm"), x, eps);
            timing.stop_layer(l,Weights::Timings::LayerField::ffn_norm,stage);
            stage=timing.start();
            auto y=feed(*this,p,l,ffn_input,experts.get(),hybrid.get());
            timing.stop_layer(l,Weights::Timings::LayerField::expert_total,stage);
            if(timing.active)++timing.per_layer[size_t(l)].expert_calls;
            if (gemma)
                y = norm(p + "post_ffw_norm", y, eps);
            stage=detail ? timing.start() : 0;
            add(x, y);
            if (detail) {
                timing.stop(detail->residual,stage);
                if (hybrid) hybrid->record_boundary(l,1);
                detail->notify += pool.notify_ms;
                detail->join += pool.join_ms;
            }
        }
        if (!logits)
            return {};
        return output_logits(std::move(x));
    }
    bool group_prefill_experts = false;
    bool parallel_prefill_router = false;
    bool cuda_prefill_projections = false;
    void prefill_attention(int l, const S &p, size_t base, std::span<V> x, PromptQKV *projected=nullptr) {
        constexpr int tile=8;
        const int n=int(x.size());
        auto &t=get(p+"attn_output.weight");
        bool batch_projection=n>1 && !has(p+"attn_output.bias") &&
                              (batch_prefill_output_projection || t.type==GGMLType::Q5_K);
        bool batch_cuda=false;
#ifdef BHRAMA_USE_CUDA
        batch_cuda=batch_prefill_attention && flash && cuda_kv && n>1;
#endif
        auto layer_attention_start=timing.start();
        auto start=timing.start();
        std::array<V,tile> a;
        for(int i=0;i<n;++i) {
            if(flash && flash->config().enable_prefetch && !flash->config().lookahead.enabled) flash->schedule(l,int(base+i),cuda_kv?layers:0);
            V normalized;
            if (!projected) {
                auto norm_start=timing.start();
                normalized=norm(p+"attn_norm",x[i],eps);
                timing.stop_layer(l,Weights::Timings::LayerField::attention_norm,norm_start);
            }
            a[i]=attend(l,p,normalized,int(base+i),projected||batch_projection||batch_cuda,batch_cuda,projected);
        }
#ifdef BHRAMA_USE_CUDA
        if(batch_cuda) {
            V queries(size_t(n)*heads*hd),outputs(size_t(n)*heads*vd);
            for(int i=0;i<n;++i)
                std::copy(a[i].begin(),a[i].end(),queries.begin()+size_t(i)*heads*hd);
            bhrama::cuda_attention::AttentionTiming cuda_time;
            auto kv_gpu_start=timing.start();
            auto cuda_start=timing.start();
            check(flash->run_cuda_attention(l,queries.data(),heads,kv,hd,int(base)+n,outputs.data(),
                                             timing.active?&cuda_time:nullptr,nullptr,nullptr,n),
                  "batched FlashKV prefill attention failed, check VRAM budget and head width");
            timing.stop(timing.kv,kv_gpu_start);
            timing.stop_layer(l,Weights::Timings::LayerField::attention_api,cuda_start);
            if(timing.active) {
                auto &profile=timing.per_layer[size_t(l)];
                profile.attention_kernel+=cuda_time.kernel_ms;
                profile.attention_h2d+=cuda_time.h2d_ms;
                profile.attention_d2h+=cuda_time.d2h_ms;
                profile.attention_sync+=std::max(0.0,(weights::clock_ms()-cuda_start)-cuda_time.kernel_ms-
                                                  cuda_time.h2d_ms-cuda_time.d2h_ms-cuda_time.write_ms);
                ++profile.attention_calls;
            }
            for(int i=0;i<n;++i)
                a[i].assign(outputs.begin()+size_t(i)*heads*vd,
                            outputs.begin()+size_t(i+1)*heads*vd);
        }
#endif
        if (projected) {
            for(int i=0;i<n;++i)
                std::copy(a[i].begin(),a[i].end(),projected->attention.begin()+(base+i)*heads*vd);
        } else if(batch_projection) {
            auto projection_start=timing.start();
            check(t.n_dims==2 && t.ne0()==a[0].size() && t.ne1()==width,"invalid output projection");
            int cols=int(t.ne0());
            V activations(size_t(cols)*tile);
            for(int i=0;i<n;++i)
                for(int c=0;c<cols;++c)activations[c*tile+i]=a[i][c];
            pool.parallel_for(width,[&](int64_t j,int64_t end){
                V row_data(cols);
                for(;j<end;++j) {
                    dequantize_row(t.row_ptr(j),t.type,row_data.data(),cols);
                    float sums[tile]={};
                    for(int c=0;c<cols;++c)
                        for(int i=0;i<tile;++i)sums[i]+=row_data[c]*activations[c*tile+i];
                    for(int i=0;i<n;++i)x[i][j]+=sums[i];
                }
            });
            timing.stop_layer(l,Weights::Timings::LayerField::attention_output,projection_start);
        }
#ifdef BHRAMA_USE_CUDA
        else if(batch_cuda) {
            auto projection_start=timing.start();
            for(int i=0;i<n;++i)add(x[i],linear(p+"attn_output",a[i]));
            timing.stop_layer(l,Weights::Timings::LayerField::attention_output,projection_start);
        }
        else
#endif
        for(int i=0;i<n;++i)add(x[i],a[i]);
        timing.stop(timing.attention,start);
        timing.stop_layer(l,Weights::Timings::LayerField::attention_total,layer_attention_start);
    }
    void projected_attention(int l, const S &p, std::span<V> states, V &normalized) {
        const size_t n = states.size();
        auto start = timing.start();
        for (size_t i = 0; i < n; ++i) {
            auto z = norm(p+"attn_norm",states[i],eps);
            std::copy(z.begin(), z.end(), normalized.begin() + i * width);
        }
        timing.stop_layer(l,Weights::Timings::LayerField::attention_norm,start);
        const auto qkv_start = timing.start();
        PromptQKV inputs;
        inputs.q = hybrid->prompt_projection(p+"attn_q",normalized,n,width,heads*hd);
        inputs.k = hybrid->prompt_projection(p+"attn_k",normalized,n,width,kv*hd);
        inputs.v = hybrid->prompt_projection(p+"attn_v",normalized,n,width,kv*vd);
        inputs.attention.resize(n*heads*vd);
        timing.stop_layer(l,Weights::Timings::LayerField::qkv,qkv_start);
        timing.stop(timing.attention,start);
        timing.stop_layer(l,Weights::Timings::LayerField::attention_total,start);
        for (size_t base = 0; base < n; base += 8)
            prefill_attention(l,p,base,states.subspan(base,std::min<size_t>(8,n-base)),&inputs);
        start = timing.start();
        auto out = hybrid->prompt_projection(p+"attn_output",inputs.attention,n,heads*vd,width);
        for (size_t t = 0; t < n; ++t)
            for (int i = 0; i < width; ++i) states[t][i] += out[t*width+i];
        timing.stop_layer(l,Weights::Timings::LayerField::attention_output,start);
        timing.stop(timing.attention,start);
        timing.stop_layer(l,Weights::Timings::LayerField::attention_total,start);
    }
    // Block the prompt along the token dimension. KV writes remain causal.
    // Q5_K output rows are unpacked once per tile. Each lane accumulates
    // one token in the same column order as the reference GEMV.
    V prefill_moe(const std::vector<int>& ids) {
        check(arch=="qwen3moe" && hybrid && !ids.empty(),"invalid MoE prefill");
        constexpr int tile=8;
        timing.collecting_prefill=true;
        if (group_prefill_experts) {
            check(ids.size() <= 2048, "grouped expert prefill supports at most 2048 input tokens");
            std::vector<V> states;
            states.reserve(ids.size());
            for (int id : ids) states.push_back(row("token_embd.weight",id));
            V normalized(ids.size() * size_t(width));
            for (int l = 0; l < layers; ++l) {
                S p = "blk." + std::to_string(l) + ".";
                // Causal attention still advances in the same eight-row tiles.
                if (cuda_prefill_projections)
                    projected_attention(l,p,states,normalized);
                else for (size_t base = 0; base < states.size(); base += tile)
                    prefill_attention(l, p, base, std::span<V>(states).subspan(
                        base, std::min<size_t>(tile, states.size() - base)));
                auto start = timing.start();
                for (size_t i = 0; i < states.size(); ++i) {
                    auto z = norm(p+"ffn_norm",states[i],eps);
                    std::copy(z.begin(), z.end(), normalized.begin() + i * width);
                }
                timing.stop_layer(l,Weights::Timings::LayerField::ffn_norm,start);
                start = timing.start();
                grouped_feed(*this,p,l,normalized,states,*hybrid,parallel_prefill_router);
                timing.stop_layer(l,Weights::Timings::LayerField::expert_total,start);
                if (timing.active) timing.per_layer[size_t(l)].expert_calls += states.size();
                if (timing.active && ((l+1)%4 == 0 || l+1 == layers))
                    std::cerr << "prefill_progress layers=" << l+1 << " total=" << layers
                              << " attention_ms=" << timing.attention << " kv_ms=" << timing.kv
                              << " router_ms=" << timing.router << " expert_ms=" << timing.experts
                              << " download_ms=" << timing.download << "\n";
            }
            timing.prefill_tokens += states.size();
            timing.collecting_prefill=false;
            return output_logits(std::move(states.back()));
        }
        for(size_t base=0;base<ids.size();base+=tile) {
            int n=int(std::min<size_t>(tile,ids.size()-base));
            timing.prefill_tokens+=uint64_t(n);
            std::array<V,tile> x;
            for(int i=0;i<n;++i)x[i]=row("token_embd.weight",ids[base+i]);
            for(int l=0;l<layers;++l) {
                S p="blk."+std::to_string(l)+".";
                prefill_attention(l,p,base,std::span<V>(x.data(),n));
                for(int i=0;i<n;++i) {
                    hybrid->predict(l);
                    auto norm_start=timing.start();
                    V normalized=norm(p+"ffn_norm",x[i],eps);
                    timing.stop_layer(l,Weights::Timings::LayerField::ffn_norm,norm_start);
                    auto expert_start=timing.start();
                    add(x[i],feed(*this,p,l,normalized,experts.get(),hybrid.get()));
                    timing.stop_layer(l,Weights::Timings::LayerField::expert_total,expert_start);
                    if(timing.active)++timing.per_layer[size_t(l)].expert_calls;
                }
            }
            if(base+n==ids.size()) {
                timing.collecting_prefill=false;
                return output_logits(std::move(x[n-1]));
            }
        }
        throw std::runtime_error("empty prompt");
    }
    V output_logits(V x) {
        auto mark=timing.decode_detail ? timing.start() : 0;
        auto h = norm("output_norm", x, eps);
        timing.stop(timing.final_norm,mark);
        auto start=timing.start();
        auto y = linear(has("output.weight") ? "output" : "token_embd", h);
        timing.stop(timing.head,start);
        mark=timing.decode_detail ? timing.start() : 0;
        if (capture_head)
            head_input = std::move(h);
        check(y.size() == tokenizer.vocab.size(), "invalid output vocabulary");
        float cap = real("final_logit_softcapping", 0);
        for (auto &a : y) {
            if (fast_logit_check) {
                if (!std::isfinite(a)) throw std::runtime_error("nonfinite logits");
            } else check(std::isfinite(a), "nonfinite logits");
            if (cap)
                a = cap * std::tanh(a / cap);
        }
        timing.stop(timing.logits,mark);
        return y;
    }
};
} // namespace bhrama::native

#pragma once
#include "../moe/moe_dispatcher.hpp"
#include "../moe/moe_router.hpp"
#include "../moe/moe_streamed_experts.hpp"
#include "hybrid.hpp"
namespace bhrama::native {
// Mamba-1 GGUF stores negative A (already transformed) and channel-major kernels.
struct Recurrent {
    V conv, state;
    V step(Weights &a, S p, const V &x) {
        int n = a.number("ssm.inner_size"), k = a.number("ssm.conv_kernel"), s = a.number("ssm.state_size"),
            r = a.number("ssm.time_step_rank");
        check(n && n <= 65536 && k && k <= 64 && s && s <= 256 && r, "invalid Mamba dimensions");
        if (conv.empty()) {
            conv.resize(n * k);
            state.resize(n * s);
        }
        auto u = a.linear(p + "ssm_in", x), b = a.row(p + "ssm_conv1d.bias");
        check(u.size() == 2 * n && b.size() == n, "invalid Mamba input");
        V y(n);
        for (int i = 0; i < n; ++i) {
            auto w = a.row(p + "ssm_conv1d.weight", i);
            check(w.size() == k, "bad convolution");
            auto start = conv.begin() + i * k;
            std::move(start + 1, start + k, start);
            start[k - 1] = u[i];
            y[i] = silu(std::inner_product(w.begin(), w.end(), start, b[i]));
        }
        auto bc = a.linear(p + "ssm_x", y);
        auto dt = a.linear(p + "ssm_dt", part(bc, 0, r));
        auto d = a.row(p + "ssm_d");
        check(dt.size() == n && d.size() == n && bc.size() == r + 2 * s, "invalid SSM projections");
        for (int i = 0; i < n; ++i) {
            auto A = a.row(p + "ssm_a", i);
            check(A.size() == s, "bad A");
            float delta = dt[i] > 20 ? dt[i] : std::log1p(std::exp(dt[i])), sum = y[i] * d[i];
            for (int j = 0; j < s; ++j) {
                float &z = state[i * s + j];
                z = z * std::exp(delta * A[j]) + delta * bc[r + j] * y[i];
                sum += z * bc[r + s + j];
            }
            y[i] = sum * silu(u[n + i]);
        }
        return a.linear(p + "ssm_out", y);
    }
};
// Expand the compressed KV latent into ordinary heads for reference attention.
inline void mla(Weights &a, S p, const V &x, int h, int d, int dv, int rot, float eps, V &q, V &k, V &v) {
    int rank = a.number("attention.kv_lora_rank");
    check(rank && rot < d, "invalid MLA configuration");
    q = a.has(p + "attn_q.weight")
            ? a.linear(p + "attn_q", x)
            : a.linear(p + "attn_q_b", a.norm(p + "attn_q_a_norm", a.linear(p + "attn_q_a", x), eps));
    auto latent = a.linear(p + "attn_kv_a_mqa", x);
    check(latent.size() == rank + rot, "bad MLA latent");
    auto z = a.norm(p + "attn_kv_a_norm", part(latent, 0, rank), eps);
    V all;
    if (a.has(p + "attn_kv_b.weight")) {
        all = a.linear(p + "attn_kv_b", z);
        check(all.size() == h * (d - rot + dv), "bad MLA expansion");
    }
    for (int i = 0; i < h; i++) {
        V key, val;
        if (all.empty()) {
            auto &t = a.get(p + "attn_k_b.weight");
            check(t.n_dims == 3 && t.dims[0] == d - rot && t.dims[1] == rank && t.dims[2] == h,
                  "invalid split MLA");
            key.resize(d - rot);
            V tmp(key.size());
            for (int j = 0; j < rank; ++j) {
                dequantize_row(t.row_ptr(int64_t(i) * rank + j), t.type, tmp.data(), d - rot);
                add(key, tmp, z[j]);
            }
            val = a.linear(p + "attn_v_b", z, 1, i);
        } else {
            int start = i * (d - rot + dv);
            key = part(all, start, d - rot);
            val = part(all, start + d - rot, dv);
        }
        k.insert(k.end(), key.begin(), key.end());
        k.insert(k.end(), latent.begin() + rank, latent.end());
        v.insert(v.end(), val.begin(), val.end());
    }
}
inline V mlp(Weights &a, S p, const V &x, S suffix = "", int expert = -1) {
    V g, u;
    if (a.has(p + "ffn_gate" + suffix + ".weight")) {
        g = a.linear(p + "ffn_gate" + suffix, x, 1, expert);
        u = a.linear(p + "ffn_up" + suffix, x, 1, expert);
    } else {
        auto fused =
            a.linear(p + (a.has(p + "ffn_gate_up" + suffix + ".weight") ? "ffn_gate_up" : "ffn_up") + suffix,
                     x, 1, expert);
        check(fused.size() % 2 == 0, "odd fused width");
        g = part(fused, 0, fused.size() / 2);
        u = part(fused, g.size(), g.size());
    }
    check(g.size() == u.size(), "gate mismatch");
    for (size_t i = 0; i < g.size(); i++) {
        if (a.arch == "gpt-oss") {
            float t = std::min(g[i], 7.f);
            g[i] = t / (1 + std::exp(-1.702f * t)) * (std::clamp(u[i], -7.f, 7.f) + 1);
        } else
            g[i] = (a.arch.starts_with("gemma") ? gelu(g[i]) : silu(g[i])) * u[i];
    }
    return a.linear(p + "ffn_down" + suffix, g, 1, expert);
}
inline void route_and_dispatch(Weights &a, const S &p, int layer, const V &x, size_t rows,
                               moe::RoutingResult &routes, moe::MoeDispatchPlan &plan, bool parallel=false) {
    const int e = a.number("expert_count"), k = a.number("expert_used_count");
    check(rows && x.size() % rows == 0 && k && k <= e && e <= 4096, "invalid router dimensions");
    const size_t width = x.size() / rows;
    auto start=a.timing.start();
    moe::MoEConfig c;
    c.num_experts = e;
    c.experts_per_token = k;
    c.hidden_size = width;
    if (a.arch == "qwen3moe") {
        c.architecture = architecture::ModelArchitecture::Qwen3Moe;
        c.architecture_options = moe::Qwen3MoeRoutingOptions{};
    } else {
        c.architecture = architecture::ModelArchitecture::Mixtral;
        c.architecture_options = moe::MixtralRoutingOptions{};
    }
    auto &t = a.get(p + "ffn_gate_inp.weight");
    check(t.ne0() == width && t.ne1() == e && !a.has(p + "ffn_gate_inp.bias") &&
              !a.number("expert_shared_count"),
          "invalid router");
    V decoded;
    std::span<const float> w;
    check(t.n_dims==2,"invalid router rank");
    if(t.type==GGMLType::F32) {
        w={reinterpret_cast<const float*>(t.data),width*e};
    } else {
        decoded.resize(width*e);
        for(int i=0;i<e;++i)
            dequantize_row(t.row_ptr(i),t.type,decoded.data()+i*width,width);
        w=decoded;
    }
    moe::RoutingScratch scratch;
    moe::DispatchScratch group;
    S err;
    moe::RouterRows executor;
    if (parallel) executor = [&](const auto &project) { a.pool.parallel_for(rows, project); };
    moe::RouterRows experts;
    if (a.parallel_decode_router && rows==1)
        experts = [&](const auto &project) { a.pool.parallel_for(e, project); };
    auto detail = a.timing.decode_detail ? &a.timing.per_layer[layer] : nullptr;
    if (!moe::route_moe(c, x, rows, w, {}, routes, scratch, err, executor,
                        detail ? &detail->selection : nullptr,experts)) throw std::runtime_error(err);
    if (detail) {
        detail->selected += routes.expert_indices.size();
        detail->route.assign(routes.expert_indices.begin(),routes.expert_indices.end());
    }
    a.timing.stop(a.timing.router,start);
    a.timing.stop_layer(layer,Weights::Timings::LayerField::router,start);
    start=a.timing.start();
    if (!moe::build_dispatch_plan(routes, plan, group, err))
        throw std::runtime_error(err);
    a.timing.stop(a.timing.dispatch,start);
    a.timing.stop_layer(layer,Weights::Timings::LayerField::dispatch,start);
}

// Each token sees exactly its original expert-major reduction order. Other tokens
// sharing an expert are packed into independent rows of the same CUDA projection.
inline void grouped_feed(Weights &a, const S &p, int layer, const V &normalized,
                         std::span<V> states, Hybrid &hybrid, bool parallel) {
    const size_t width = states.front().size();
    moe::RoutingResult routes;
    moe::MoeDispatchPlan plan;
    route_and_dispatch(a, p, layer, normalized, states.size(), routes, plan, parallel);
    auto start = a.timing.start();
    hybrid.plan_residency(layer,plan.expert_offsets);
    // Seed the next decode hint with just the most recent token's actual route.
    hybrid.observe(layer, std::vector<int>(routes.expert_indices.end() - routes.experts_per_token,
                                          routes.expert_indices.end()));
    V sums(normalized.size()), packed;
    for (size_t expert = 0; expert < routes.expert_count; ++expert) {
        size_t first = plan.expert_offsets[expert], end = plan.expert_offsets[expert + 1];
        if (first == end) continue;
        const size_t limit = hybrid.expert_batch_limit(layer, int(expert));
        while (first < end) {
            size_t count = std::min(end - first, limit);
            packed.resize(count * width);
            for (size_t j = 0; j < count; ++j) {
                size_t token = plan.token_indices[first + j];
                std::copy_n(normalized.data() + token * width, width, packed.data() + j * width);
            }
            auto result = hybrid.execute(layer, int(expert), packed, int(count));
            for (size_t j = 0; j < count; ++j) {
                const float weight = routes.routing_weights[plan.route_slots[first + j]];
                auto *out = sums.data() + plan.token_indices[first + j] * width;
                for (size_t i = 0; i < width; ++i) out[i] += weight * result[j * width + i];
            }
            first += count;
        }
    }
    for (size_t t = 0; t < states.size(); ++t)
        for (size_t i = 0; i < width; ++i) states[t][i] += sums[t * width + i];
    a.timing.stop(a.timing.experts, start);
}

inline V feed(Weights &a, S p, int layer, const V &x, moe::StreamedExperts *stream, Hybrid *hybrid) {
    int e = a.number("expert_count"), k = a.number("expert_used_count");
    if (!a.has(p + "ffn_gate_inp.weight")) {
        check(!e || layer < a.number("leading_dense_block_count"), "missing expert router");
        if (hybrid) return hybrid->execute(layer,-1,x);
        return mlp(a, p, x);
    }
    check(k && k <= e && e <= 4096, "invalid expert counts");
    V out(x.size());
    if (stream || a.arch == "mixtral" || a.arch == "qwen3moe" || a.arch == "llama") {
        moe::RoutingResult routes;
        moe::MoeDispatchPlan plan;
        route_and_dispatch(a, p, layer, x, 1, routes, plan);
        if (hybrid) {
            auto start=a.timing.start();
            hybrid->observe(layer, std::vector<int>(routes.expert_indices.begin(),routes.expert_indices.end()));
            std::array<int,8> offsets;
            const bool group=hybrid->grouped_decode_enabled() && plan.route_slots.size()<=offsets.size();
            if (group) hybrid->run_resident(layer,x,plan.route_slots,routes.expert_indices,offsets);
            for (size_t j=0;j<plan.route_slots.size();++j) {
                auto slot=plan.route_slots[j];
                bool ready=group && offsets[j]>=0;
                V single;
                if (!ready) single=hybrid->execute(layer,routes.expert_indices[slot],x);
                auto tick=a.timing.decode_detail ? weights::clock_ms() : 0;
                if (ready) {
                    auto values=hybrid->routed_row(offsets[j],x.size());
                    for (size_t i=0;i<x.size();++i) out[i]+=routes.routing_weights[slot]*values[i];
                } else add(out,single,routes.routing_weights[slot]);
                if (tick) a.timing.stop(a.timing.per_layer[layer].combine,tick);
            }
            a.timing.stop(a.timing.experts,start);
            return out;
        }
        if (!stream) {
            for (auto slot : plan.route_slots)
                add(out, mlp(a, p, x, "_exps", routes.expert_indices[slot]), routes.routing_weights[slot]);
            return out;
        }
        S err;
        if (!stream->execute(layer, routes, plan, x.size(), a.get(p + "ffn_down_exps.weight").ne0(), x, out,
                             err))
            throw std::runtime_error(err);
        return out;
    }
    auto prob = a.linear(p + "ffn_gate_inp", x);
    check(prob.size() == e, "bad routing scores");
    bool sigmoid = a.number("expert_gating_func") == 2 || a.has(p + "exp_probs_b.bias");
    if (sigmoid)
        for (auto &z : prob)
            z = 1 / (1 + std::exp(-z));
    else
        softmax(prob);
    auto score = prob;
    if (a.has(p + "exp_probs_b.bias"))
        add(score, a.row(p + "exp_probs_b.bias"));
    for (float z : score)
        check(std::isfinite(z), "invalid routing score");
    int groups = a.number("expert_group_count", 1), take = a.number("expert_group_used_count", groups);
    auto top = [](const V &scores, int count) {
        std::vector<int> ids(scores.size());
        std::iota(ids.begin(), ids.end(), 0);
        std::stable_sort(ids.begin(), ids.end(), [&](int i, int j) { return scores[i] > scores[j]; });
        ids.resize(count);
        return ids;
    };
    if (groups > 1) {
        check(take > 0 && take <= groups && e % groups == 0 && e / groups >= 2 && k <= take * (e / groups),
              "invalid expert groups");
        int span = e / groups;
        V gs(groups);
        for (int i = 0; i < groups; i++) {
            auto z = part(score, i * span, span);
            auto order = top(z, 2);
            gs[i] = z[order[0]] + (sigmoid ? z[order[1]] : 0);
        }
        auto best = top(gs, take);
        for (int i = 0; i < e; i++)
            if (std::find(best.begin(), best.end(), i / span) == best.end())
                score[i] = -INFINITY;
    }
    auto selected = top(score, k);
    float sum = 0;
    for (int i : selected)
        sum += prob[i];
    auto normalize = a.file.meta(a.arch + ".expert_weights_norm");
    if (a.arch == "deepseek2" && normalize && !normalize->b)
        sum = 1;
    check(sum > 0, "zero selected probability");
    for (int i : selected)
        add(out, mlp(a, p, x, "_exps", i), prob[i] * a.real("expert_weights_scale", 1) / sum);
    if (a.number("expert_shared_count") || a.has(p + "ffn_gate_shexp.weight"))
        add(out, mlp(a, p, x, "_shexp"));
    return out;
}
} // namespace bhrama::native

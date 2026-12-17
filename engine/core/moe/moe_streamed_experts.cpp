#include "moe_streamed_experts.hpp"
#include "moe_aggregate.hpp"

namespace bhrama::moe {
StreamedExperts::StreamedExperts(const std::string& path, std::size_t staging_bytes,
                                 std::size_t cache_bytes)
    : reader_(path, staging_bytes), cache_(cache_bytes, weights::ProjectionCache::Policy::Lru) {
    std::string error;
    if (!file_.load(path, error)) throw std::runtime_error(error);
    if (file_.file_size() != reader_.file_size()) throw std::runtime_error("GGUF size changed");
}

bool StreamedExperts::execute(std::size_t layer, const RoutingResult& routing,
        const MoeDispatchPlan& plan, std::size_t hidden, std::size_t intermediate,
        std::span<const float> input, std::span<float> output, std::string& error) {
    if (!validate_dispatch_plan(routing, plan, error)) return false;
    try {
        const auto routes = plan.route_slots.size();
        if (!hidden || !intermediate || routes > outputs_.max_size()/hidden ||
            routes > activation_.max_size()/intermediate ||
            input.size() != routing.token_count*hidden || output.size() != input.size())
            throw std::invalid_argument("Invalid streamed expert dimensions");
        const auto prefix = "blk." + std::to_string(layer) + ".ffn_";
        struct Matrix {
            std::size_t start, stride, rows, cols;
            GGMLType type;
        };
        auto bind = [&](const char* name, std::size_t cols, std::size_t rows) {
            const auto key = prefix + name + "_exps.weight";
            const auto* t = file_.tensor(key);
            if (!t || t->n_dims != 3 || t->dims[0] != cols || t->dims[1] != rows ||
                t->dims[2] != routing.expert_count || !ggml_block_size(t->type) ||
                cols % ggml_block_size(t->type))
                throw std::invalid_argument("Missing or invalid expert tensor " + key);
            const auto start = std::size_t(t->data - file_.raw_base());
            const auto stride = t->row_bytes();
            if (!stride || stride > reader_.tile_bytes() ||
                (file_.file_size()-start)/stride/rows < routing.expert_count)
                throw std::out_of_range("Truncated expert tensor or tile too small for " + key);
            return Matrix{start, stride, rows, cols, t->type};
        };
        const auto gate = bind("gate", hidden, intermediate);
        const auto up = bind("up", hidden, intermediate);
        const auto down = bind("down", intermediate, hidden);
        const Matrix matrices[] = {gate,up,down};
        for (const auto& a : matrices) for (const auto& b : matrices)
            if (&a != &b && a.start <= b.start && b.start-a.start < a.stride*a.rows*routing.expert_count)
                throw std::invalid_argument("Overlapping expert tensors");
        outputs_.resize(routes*hidden);
        for (std::size_t e = 0; e < routing.expert_count; ++e) {
            const auto begin = plan.expert_offsets[e];
            const auto count = plan.expert_offsets[e+1] - begin;
            if (!count) continue;
            gate_.resize(count*intermediate);
            activation_.resize(count*intermediate);
            // Each tile is consumed by every token routed to this expert before eviction.
            auto project = [&](const Matrix& m, bool final, float* dst) {
                cache_.project(reader_, m.start + e*m.rows*m.stride, m.stride, m.rows,
                    [&](auto first, auto n, const auto* data) {
                        for (std::size_t i=0; i<count; ++i) {
                            const auto* x = final ? activation_.data()+i*intermediate :
                                input.data()+plan.token_indices[begin+i]*hidden;
                            auto* y = dst + (final ? plan.route_slots[begin+i] : i)*m.rows;
                            for (std::size_t j=0; j<n; ++j)
                                y[first+j] = vec_dot_row(data+j*m.stride, m.type, x, m.cols);
                        }
                    });
            };
            project(gate, false, gate_.data());
            project(up, false, activation_.data());
            for (std::size_t i=0; i<activation_.size(); ++i) {
                const float g = gate_[i];
                if (!std::isfinite(g) || !std::isfinite(activation_[i]))
                    throw std::runtime_error("Non-finite streamed projection");
                activation_[i] *= g/(1.0f+std::exp(-g));
            }
            project(down, true, outputs_.data());
        }
        return detail::aggregate(routing, hidden, outputs_, output, error);
    } catch (const std::exception& ex) {
        error = ex.what();
        return false;
    }
}
} // namespace bhrama::moe

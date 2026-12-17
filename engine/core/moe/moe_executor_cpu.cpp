#include "moe_executor_cpu.hpp"
#include "moe_aggregate.hpp"

#include <cmath>
#include <new>
#include <numeric>

namespace bhrama::moe {
namespace {
float dot(std::span<const float> matrix, std::size_t row, std::span<const float> x) {
    const auto weights = matrix.subspan(row * x.size(), x.size());
    return std::inner_product(weights.begin(), weights.end(), x.begin(), 0.0f);
}
} // namespace

bool execute_experts_cpu(const RoutingResult& routing, const MoeDispatchPlan& plan,
                         std::span<const ExpertWeights> experts,
                         std::size_t hidden, std::size_t intermediate,
                         std::span<const float> input, std::span<float> output,
                         ExpertScratch& scratch, std::string& error) {
    const auto fail = [&](const char* message) { error = message; return false; };
    if (!validate_dispatch_plan(routing, plan, error)) return false;
    const auto routes = plan.route_slots.size();
    const auto limit = scratch.route_outputs.max_size();
    if (!hidden || !intermediate || intermediate > limit / hidden || routes > limit / hidden)
        return fail("Invalid or overflowing expert dimensions");
    // Validated K >= 1 bounds token_count by routes.
    if (input.size() != routing.token_count * hidden || output.size() != input.size())
        return fail("Expected input and output of shape [tokens, hidden]");
    if (experts.size() != routing.expert_count) return fail("Expert count mismatch");
    const auto elements = intermediate * hidden;
    for (const auto& e : experts) {
        if (e.gate.size() != elements || e.up.size() != elements || e.down.size() != elements)
            return fail("Expert projection size mismatch");
    }
    if (!routes) return true;
    try {
        scratch.activation.resize(intermediate);
        scratch.route_outputs.resize(routes * hidden);
    } catch (const std::bad_alloc&) {
        return fail("Unable to allocate CPU expert scratch");
    }

    for (std::size_t e = 0; e < experts.size(); ++e) {
        const auto& w = experts[e];
        for (auto i = plan.expert_offsets[e]; i < plan.expert_offsets[e + 1]; ++i) {
            const auto x = input.subspan(plan.token_indices[i] * hidden, hidden);
            for (std::size_t j = 0; j < intermediate; ++j) {
                const float gate = dot(w.gate, j, x);
                const float up = dot(w.up, j, x);
                if (!std::isfinite(gate) || !std::isfinite(up))
                    return fail("Non-finite expert projection");
                scratch.activation[j] = (gate / (1.0f + std::exp(-gate))) * up;
            }
            const auto base = plan.route_slots[i] * hidden;
            for (std::size_t d = 0; d < hidden; ++d)
                scratch.route_outputs[base + d] = dot(w.down, d, scratch.activation);
        }
    }

    return detail::aggregate(routing, hidden, scratch.route_outputs, output, error);
}

} // namespace bhrama::moe

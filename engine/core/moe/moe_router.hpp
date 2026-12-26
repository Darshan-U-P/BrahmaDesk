#pragma once

#include "moe_config.hpp"
#include "moe_routing_result.hpp"

#include "routing/topk_selector.hpp"
#include "routing/routing_strategy.hpp"

#include <cstddef>
#include <functional>
#include <span>
#include <string>

namespace bhrama::moe {

// Synchronous executor, disjoint token ranges, all work joined on return.
using RouterRows = std::function<void(const std::function<void(std::size_t, std::size_t)>&)>;

// Computes row-major router logits [token, expert] and transformed scores.
// Router weights are row-major [expert, hidden_size]; bias may be empty or [expert].
bool calculate_router_scores(
    const MoEConfig& config,
    std::span<const float> hidden_states,
    std::size_t token_count,
    std::span<const float> router_weights,
    std::span<const float> router_bias,
    RouterScores& result,
    std::string& error,
    const RouterRows& parallel_rows = {},
    const RouterRows& parallel_experts = {});

// Architecture-neutral CPU reference routing from configured scores to stable top-K routes.
// The caller can retain result and scratch across calls to reuse vector capacity.
bool route_moe(
    const MoEConfig& config,
    std::span<const float> hidden_states,
    std::size_t token_count,
    std::span<const float> router_weights,
    std::span<const float> router_bias,
    RoutingResult& result,
    RoutingScratch& scratch,
    std::string& error,
    const RouterRows& parallel_rows = {},
    double* selection_ms = nullptr,
    const RouterRows& parallel_experts = {});

} // namespace bhrama::moe

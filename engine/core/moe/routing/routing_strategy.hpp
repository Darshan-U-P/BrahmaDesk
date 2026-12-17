#pragma once

#include "../moe_types.hpp"

#include <span>
#include <string>

namespace bhrama::moe {

// Applies an architecture-neutral activation to one row of router logits.
bool apply_router_scoring(
    RouterScoringMethod method,
    std::span<const float> logits,
    std::span<float> scores,
    std::string& error);

// Converts selected pre-normalization scores to the route weights consumed by a later dispatcher.
bool calculate_routing_weights(
    RoutingNormalization normalization,
    float scale,
    std::span<const float> selected_scores,
    std::span<float> routing_weights,
    std::string& error);

} // namespace bhrama::moe

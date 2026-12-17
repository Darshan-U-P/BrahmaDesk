#pragma once
#include "moe_dispatcher.hpp"
#include <span>
#include <cmath>

namespace bhrama::moe::detail {
// Both executors validate the dispatch permutation and storage sizes first.
inline bool aggregate(const RoutingResult& routing, std::size_t hidden,
                      std::span<const float> route_outputs, std::span<float> output,
                      std::string& error) {
    // Accumulate in the router's order, independent of expert grouping.
    for (std::size_t t = 0; t < routing.token_count; ++t) {
        for (std::size_t d = 0; d < hidden; ++d) {
            float sum = 0;
            for (auto s = routing.token_offsets[t]; s < routing.token_offsets[t + 1]; ++s)
                sum += routing.routing_weights[s] * route_outputs[s * hidden + d];
            if (!std::isfinite(sum)) { error = "Non-finite expert result"; return false; }
            output[t * hidden + d] = sum;
        }
    }
    return true;
}
} // namespace bhrama::moe::detail

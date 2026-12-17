#pragma once

#include "../moe_router.hpp"

namespace bhrama::moe {

class Qwen3MoeRouter {
public:
    static bool route(
        const MoEConfig& config,
        std::span<const float> hidden_states,
        std::size_t token_count,
        std::span<const float> router_weights,
        std::span<const float> router_bias,
        RoutingResult& result,
        RoutingScratch& scratch,
        std::string& error);
};

} // namespace bhrama::moe

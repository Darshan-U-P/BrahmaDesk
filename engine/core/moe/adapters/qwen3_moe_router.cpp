#include "qwen3_moe_router.hpp"

namespace bhrama::moe {

bool Qwen3MoeRouter::route(
    const MoEConfig& config,
    std::span<const float> hidden_states,
    std::size_t token_count,
    std::span<const float> router_weights,
    std::span<const float> router_bias,
    RoutingResult& result,
    RoutingScratch& scratch,
    std::string& error) {
    if (!validate_moe_config(config, error)) return false;
    if (config.architecture != architecture::ModelArchitecture::Qwen3Moe) {
        error = "Qwen3MoeRouter requires the Qwen3 MoE architecture";
        return false;
    }
    if (config.scoring_method != RouterScoringMethod::Softmax) {
        error = "Qwen3 MoE routing requires softmax over all experts";
        return false;
    }
    if (config.routing_scale != 1.0f) {
        error = "Qwen3 reference routing does not apply an additional routing scale";
        return false;
    }
    if (!router_bias.empty()) {
        error = "Qwen3 MoE reference router has no bias tensor";
        return false;
    }
    if (config.shared_expert.has_value()) {
        error = "Qwen3 MoE routing adapter does not accept a shared expert branch";
        return false;
    }
    error.clear();
    return route_moe(config, hidden_states, token_count, router_weights, router_bias, result, scratch, error);
}

} // namespace bhrama::moe

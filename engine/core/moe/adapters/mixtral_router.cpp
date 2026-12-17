#include "mixtral_router.hpp"

namespace bhrama::moe {

bool MixtralRouter::route(
    const MoEConfig& config,
    std::span<const float> hidden_states,
    std::size_t token_count,
    std::span<const float> router_weights,
    std::span<const float> router_bias,
    RoutingResult& result,
    RoutingScratch& scratch,
    std::string& error) {
    if (!validate_moe_config(config, error)) return false;
    if (config.architecture != architecture::ModelArchitecture::Mixtral) {
        error = "MixtralRouter requires the Mixtral architecture";
        return false;
    }
    if (config.scoring_method != RouterScoringMethod::Softmax
        || config.normalization != RoutingNormalization::SelectedSum) {
        error = "Mixtral requires softmax over all experts and selected-score renormalization";
        return false;
    }
    if (config.routing_scale != 1.0f) {
        error = "Mixtral reference routing does not apply an additional routing scale";
        return false;
    }
    if (!router_bias.empty()) {
        error = "Mixtral reference router has no bias tensor";
        return false;
    }
    if (config.shared_expert.has_value()) {
        error = "Mixtral routing adapter does not accept a shared expert branch";
        return false;
    }
    error.clear();
    return route_moe(config, hidden_states, token_count, router_weights, router_bias, result, scratch, error);
}

} // namespace bhrama::moe

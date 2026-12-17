#include "moe_config.hpp"

#include <cmath>
#include <limits>
#include <type_traits>

namespace bhrama::moe {
namespace {

bool checked_product(std::size_t a, std::size_t b, std::size_t& result) noexcept {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) return false;
    result = a * b;
    return true;
}

bool fail(std::string& error, const char* message) {
    error = message;
    return false;
}

} // namespace

bool validate_moe_config(const MoEConfig& config, std::string& error) {
    error.clear();

    if (config.num_experts == 0) return fail(error, "num_experts must be greater than zero");
    if (config.num_experts - 1 > std::numeric_limits<std::uint32_t>::max()) {
        return fail(error, "num_experts exceeds the routing index representation");
    }
    if (config.experts_per_token == 0) {
        return fail(error, "experts_per_token must be greater than zero");
    }
    if (config.experts_per_token > config.num_experts) {
        return fail(error, "experts_per_token cannot exceed num_experts");
    }
    if (config.hidden_size == 0) return fail(error, "hidden_size must be greater than zero");

    std::size_t weight_count = 0;
    if (!checked_product(config.num_experts, config.hidden_size, weight_count)) {
        return fail(error, "router weight dimensions overflow size_t");
    }
    (void)weight_count;

    switch (config.scoring_method) {
    case RouterScoringMethod::Softmax:
    case RouterScoringMethod::Sigmoid:
        break;
    default:
        return fail(error, "unsupported router scoring method");
    }

    switch (config.normalization) {
    case RoutingNormalization::None:
    case RoutingNormalization::SelectedSum:
        break;
    default:
        return fail(error, "unsupported routing normalization method");
    }

    if (config.selection_policy != ExpertSelectionPolicy::TopK) {
        return fail(error, "unsupported expert selection policy");
    }
    if (!std::isfinite(config.routing_scale) || config.routing_scale <= 0.0f) {
        return fail(error, "routing_scale must be finite and greater than zero");
    }

    using Arch = architecture::ModelArchitecture;
    if (config.architecture == Arch::Qwen3Moe) {
        if (!std::holds_alternative<Qwen3MoeRoutingOptions>(config.architecture_options)) {
            return fail(error, "Qwen3 MoE requires Qwen3MoeRoutingOptions");
        }
        const auto& options = std::get<Qwen3MoeRoutingOptions>(config.architecture_options);
        const auto expected = options.norm_topk_prob
            ? RoutingNormalization::SelectedSum
            : RoutingNormalization::None;
        if (config.normalization != expected) {
            return fail(error, "Qwen3 normalization must match norm_topk_prob");
        }
    } else if (config.architecture == Arch::Mixtral) {
        if (!std::holds_alternative<MixtralRoutingOptions>(config.architecture_options)) {
            return fail(error, "Mixtral requires MixtralRoutingOptions");
        }
        if (config.normalization != RoutingNormalization::SelectedSum) {
            return fail(error, "Mixtral selected routing weights must be renormalized");
        }
    } else {
        return fail(error, "MoE routing configuration supports Qwen3 MoE and Mixtral in this step");
    }

    if (config.shared_expert.has_value()) {
        if (config.shared_expert->expert_count == 0 || config.shared_expert->intermediate_size == 0) {
            return fail(error, "shared expert count and intermediate size must be greater than zero");
        }
    }

    return true;
}

} // namespace bhrama::moe

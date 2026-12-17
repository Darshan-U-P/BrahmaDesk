#pragma once

#include "../architecture/architecture_types.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

namespace bhrama::moe {

enum class RouterScoringMethod {
    Softmax,
    Sigmoid
};

enum class RoutingNormalization {
    None,
    SelectedSum
};

enum class ExpertSelectionPolicy {
    TopK
};

struct Qwen3MoeRoutingOptions {
    bool norm_topk_prob = true;
};

struct MixtralRoutingOptions {};

using ArchitectureRoutingOptions =
    std::variant<std::monostate, Qwen3MoeRoutingOptions, MixtralRoutingOptions>;

struct SharedExpertConfig {
    std::size_t expert_count = 0;
    std::size_t intermediate_size = 0;
};

struct MoEConfig {
    std::size_t num_experts = 0;
    std::size_t experts_per_token = 0;
    std::size_t hidden_size = 0;

    RouterScoringMethod scoring_method = RouterScoringMethod::Softmax;
    RoutingNormalization normalization = RoutingNormalization::SelectedSum;
    float routing_scale = 1.0f;
    ExpertSelectionPolicy selection_policy = ExpertSelectionPolicy::TopK;

    architecture::ModelArchitecture architecture = architecture::ModelArchitecture::Unknown;
    ArchitectureRoutingOptions architecture_options{};
    std::optional<SharedExpertConfig> shared_expert;
};

struct RouterScores {
    std::size_t token_count = 0;
    std::size_t expert_count = 0;
    // Row-major [token, expert] values before and after the configured score transform.
    std::vector<float> logits;
    std::vector<float> scores;
};

struct RoutingResult {
    std::size_t token_count = 0;
    std::size_t expert_count = 0;
    std::size_t experts_per_token = 0;

    RouterScores router;
    // Flattened [token, route slot]; route slots are ordered by descending selected score.
    std::vector<std::uint32_t> expert_indices;
    std::vector<float> selected_scores;
    std::vector<float> routing_weights;

    // Explicit token-to-route mapping. For fixed top-K, token_offsets[t] == t * K.
    std::vector<std::size_t> token_offsets;
};

struct RoutingScratch {
    // Reused by partial_sort, so repeated calls need no per-token candidate allocation.
    std::vector<std::uint32_t> candidate_indices;
};

} // namespace bhrama::moe

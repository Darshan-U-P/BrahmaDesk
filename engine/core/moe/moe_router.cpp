#include "moe_router.hpp"

#include <limits>
#include <chrono>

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

bool calculate_router_scores(
    const MoEConfig& config,
    std::span<const float> hidden_states,
    std::size_t token_count,
    std::span<const float> router_weights,
    std::span<const float> router_bias,
    RouterScores& result,
    std::string& error,
    const RouterRows& parallel_rows,
    const RouterRows& parallel_experts) {
    error.clear();
    if (!validate_moe_config(config, error)) return false;

    std::size_t expected_input_count = 0;
    std::size_t expected_weight_count = 0;
    std::size_t expected_score_count = 0;
    if (!checked_product(token_count, config.hidden_size, expected_input_count)
        || !checked_product(config.num_experts, config.hidden_size, expected_weight_count)
        || !checked_product(token_count, config.num_experts, expected_score_count)) {
        return fail(error, "router input or output dimensions overflow size_t");
    }
    if (hidden_states.size() != expected_input_count) {
        return fail(error, "hidden-state span size does not match token_count * hidden_size");
    }
    if (router_weights.size() != expected_weight_count) {
        return fail(error, "router weight span size does not match num_experts * hidden_size");
    }
    if (!router_bias.empty() && router_bias.size() != config.num_experts) {
        return fail(error, "router bias must be empty or contain one value per expert");
    }

    result.token_count = token_count;
    result.expert_count = config.num_experts;
    result.logits.resize(expected_score_count);
    result.scores.resize(expected_score_count);

    auto dot_range = [&](std::size_t token, std::size_t first, std::size_t end) {
        const std::size_t input_row = token * config.hidden_size;
        const std::size_t score_row = token * config.num_experts;
        for (std::size_t expert = first; expert < end; ++expert) {
            const std::size_t weight_row = expert * config.hidden_size;
            float accumulator = router_bias.empty() ? 0.0f : router_bias[expert];
            for (std::size_t column = 0; column < config.hidden_size; ++column) {
                accumulator += hidden_states[input_row + column] * router_weights[weight_row + column];
            }
            result.logits[score_row + expert] = accumulator;
        }
    };
    auto project = [&](std::size_t first, std::size_t end) {
        for (std::size_t token=first; token<end; ++token)
            dot_range(token,0,config.num_experts);
    };
    if (parallel_experts && token_count==1)
        parallel_experts([&](std::size_t first,std::size_t end) { dot_range(0,first,end); });
    else if (parallel_rows) parallel_rows(project);
    else project(0,token_count);
    for (std::size_t token = 0; token < token_count; ++token) {
        const std::size_t score_row = token * config.num_experts;
        const auto logits = std::span<const float>(result.logits).subspan(score_row, config.num_experts);
        for (float value : logits)
            if (!std::isfinite(value)) return fail(error, "router projection produced a non-finite logit");
        const auto scores = std::span<float>(result.scores).subspan(score_row, config.num_experts);
        if (!apply_router_scoring(config.scoring_method, logits, scores, error)) return false;
    }
    return true;
}

bool route_moe(
    const MoEConfig& config,
    std::span<const float> hidden_states,
    std::size_t token_count,
    std::span<const float> router_weights,
    std::span<const float> router_bias,
    RoutingResult& result,
    RoutingScratch& scratch,
    std::string& error,
    const RouterRows& parallel_rows,
    double* selection_ms,
    const RouterRows& parallel_experts) {
    error.clear();
    if (!validate_moe_config(config, error)) return false;

    std::size_t route_count = 0;
    if (!checked_product(token_count, config.experts_per_token, route_count)) {
        return fail(error, "routing result dimensions overflow size_t");
    }
    if (token_count == std::numeric_limits<std::size_t>::max()) {
        return fail(error, "routing token-offset dimensions overflow size_t");
    }

    if (!calculate_router_scores(
            config, hidden_states, token_count, router_weights, router_bias, result.router, error,
            parallel_rows, parallel_experts)) {
        return false;
    }

    using Clock = std::chrono::steady_clock;
    auto started = selection_ms ? Clock::now() : Clock::time_point{};
    result.token_count = token_count;
    result.expert_count = config.num_experts;
    result.experts_per_token = config.experts_per_token;
    result.expert_indices.resize(route_count);
    result.selected_scores.resize(route_count);
    result.routing_weights.resize(route_count);
    result.token_offsets.resize(token_count + 1);
    scratch.candidate_indices.resize(config.num_experts);

    for (std::size_t token = 0; token < token_count; ++token) {
        const std::size_t score_offset = token * config.num_experts;
        const std::size_t route_offset = token * config.experts_per_token;
        result.token_offsets[token] = route_offset;

        const auto scores = std::span<const float>(result.router.scores).subspan(score_offset, config.num_experts);
        const auto indices_out = std::span<std::uint32_t>(result.expert_indices)
            .subspan(route_offset, config.experts_per_token);
        const auto scores_out = std::span<float>(result.selected_scores)
            .subspan(route_offset, config.experts_per_token);
        const auto weights_out = std::span<float>(result.routing_weights)
            .subspan(route_offset, config.experts_per_token);
        if (!select_top_k(
                scores,
                config.experts_per_token,
                indices_out,
                scores_out,
                scratch.candidate_indices,
                error)) {
            return false;
        }
        if (!calculate_routing_weights(
                config.normalization, config.routing_scale, scores_out, weights_out, error)) {
            return false;
        }
    }
    result.token_offsets[token_count] = route_count;
    if (selection_ms) *selection_ms += std::chrono::duration<double,std::milli>(Clock::now()-started).count();
    return true;
}

} // namespace bhrama::moe

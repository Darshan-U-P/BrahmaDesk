#include "routing_normalizer.hpp"

#include <cmath>

namespace bhrama::moe {
namespace {

bool fail(std::string& error, const char* message) {
    error = message;
    return false;
}

} // namespace

bool apply_router_scoring(
    RouterScoringMethod method,
    std::span<const float> logits,
    std::span<float> scores,
    std::string& error) {
    error.clear();
    if (logits.size() != scores.size()) return fail(error, "router score input/output sizes do not match");

    if (method == RouterScoringMethod::Softmax) {
        if (logits.empty()) return true;
        float maximum = logits.front();
        if (!std::isfinite(maximum)) return fail(error, "router logits must be finite");
        for (float value : logits) {
            if (!std::isfinite(value)) return fail(error, "router logits must be finite");
            if (value > maximum) maximum = value;
        }

        float denominator = 0.0f;
        for (std::size_t i = 0; i < logits.size(); ++i) {
            const float value = std::exp(logits[i] - maximum);
            scores[i] = value;
            denominator += value;
        }
        if (!std::isfinite(denominator) || denominator <= 0.0f) {
            return fail(error, "softmax normalization produced an invalid denominator");
        }
        for (float& value : scores) value /= denominator;
        return true;
    }

    if (method == RouterScoringMethod::Sigmoid) {
        for (std::size_t i = 0; i < logits.size(); ++i) {
            const float x = logits[i];
            if (!std::isfinite(x)) return fail(error, "router logits must be finite");
            if (x >= 0.0f) {
                const float exp_negative = std::exp(-x);
                scores[i] = 1.0f / (1.0f + exp_negative);
            } else {
                const float exp_positive = std::exp(x);
                scores[i] = exp_positive / (1.0f + exp_positive);
            }
        }
        return true;
    }

    return fail(error, "unsupported router scoring method");
}

bool calculate_routing_weights(
    RoutingNormalization normalization,
    float scale,
    std::span<const float> selected_scores,
    std::span<float> routing_weights,
    std::string& error) {
    error.clear();
    if (selected_scores.size() != routing_weights.size()) {
        return fail(error, "selected score and routing weight sizes do not match");
    }
    if (!std::isfinite(scale) || scale <= 0.0f) {
        return fail(error, "routing scale must be finite and greater than zero");
    }

    if (normalization != RoutingNormalization::None
        && normalization != RoutingNormalization::SelectedSum) {
        return fail(error, "unsupported routing normalization method");
    }
    if (selected_scores.empty()) return true;

    float denominator = 0.0f;
    if (normalization == RoutingNormalization::SelectedSum) {
        for (float score : selected_scores) {
            if (!std::isfinite(score)) return fail(error, "selected router scores must be finite");
            denominator += score;
        }
        if (!std::isfinite(denominator) || denominator <= 0.0f) {
            return fail(error, "selected-score normalization requires a positive finite sum");
        }
    }

    for (std::size_t i = 0; i < selected_scores.size(); ++i) {
        const float score = selected_scores[i];
        if (!std::isfinite(score)) return fail(error, "selected router scores must be finite");
        const float normalized = normalization == RoutingNormalization::SelectedSum
            ? score / denominator
            : score;
        routing_weights[i] = normalized * scale;
        if (!std::isfinite(routing_weights[i])) {
            return fail(error, "routing weight calculation produced a non-finite value");
        }
    }
    return true;
}

} // namespace bhrama::moe

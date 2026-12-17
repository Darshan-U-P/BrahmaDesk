#include "topk_selector.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace bhrama::moe {
namespace {

bool fail(std::string& error, const char* message) {
    error = message;
    return false;
}

} // namespace

bool select_top_k(
    std::span<const float> scores,
    std::size_t k,
    std::span<std::uint32_t> selected_indices,
    std::span<float> selected_scores,
    std::span<std::uint32_t> candidate_scratch,
    std::string& error) {
    error.clear();
    if (scores.empty()) return fail(error, "top-K selection requires at least one expert score");
    if (scores.size() - 1 > std::numeric_limits<std::uint32_t>::max()) {
        return fail(error, "expert count exceeds the routing index representation");
    }
    if (k == 0 || k > scores.size()) return fail(error, "top-K value must be in [1, expert_count]");
    if (selected_indices.size() != k || selected_scores.size() != k) {
        return fail(error, "top-K output spans must have exactly K elements");
    }
    if (candidate_scratch.size() < scores.size()) {
        return fail(error, "top-K candidate scratch is smaller than the expert count");
    }
    for (float value : scores) {
        if (!std::isfinite(value)) return fail(error, "top-K scores must be finite");
    }

    auto candidates = candidate_scratch.first(scores.size());
    std::iota(candidates.begin(), candidates.end(), std::uint32_t{0});
    const auto before = [&scores](std::uint32_t lhs, std::uint32_t rhs) {
        const float left_score = scores[lhs];
        const float right_score = scores[rhs];
        return left_score == right_score ? lhs < rhs : left_score > right_score;
    };
    std::partial_sort(candidates.begin(), candidates.begin() + static_cast<std::ptrdiff_t>(k), candidates.end(), before);

    for (std::size_t slot = 0; slot < k; ++slot) {
        selected_indices[slot] = candidates[slot];
        selected_scores[slot] = scores[candidates[slot]];
    }
    return true;
}

} // namespace bhrama::moe

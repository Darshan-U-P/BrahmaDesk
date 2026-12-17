#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace bhrama::moe {

// Stable expert-major permutation of the token-major routes in RoutingResult.
// Expert e owns [expert_offsets[e], expert_offsets[e + 1]).
struct MoeDispatchPlan {
    std::vector<std::size_t> expert_offsets;
    std::vector<std::uint32_t> token_indices;
    std::vector<std::uint32_t> route_slots;
};

// Caller-owned temporary counts/cursors; reuse across calls to retain capacity.
struct DispatchScratch {
    std::vector<std::size_t> expert_counts;
    std::vector<std::size_t> expert_cursors;
};

} // namespace bhrama::moe

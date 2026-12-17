#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace bhrama::moe {

// Returns the K largest values in descending order. Equal values prefer lower indices.
// candidate_scratch must have capacity for at least scores.size() elements.
bool select_top_k(
    std::span<const float> scores,
    std::size_t k,
    std::span<std::uint32_t> selected_indices,
    std::span<float> selected_scores,
    std::span<std::uint32_t> candidate_scratch,
    std::string& error);

} // namespace bhrama::moe

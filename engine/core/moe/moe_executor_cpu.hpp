#pragma once
#include "moe_dispatcher.hpp"
#include <span>

namespace bhrama::moe {

// Non-owning row-major FP32 matrices. Gate/up are [F,D], down is [D,F].
struct ExpertWeights {
    std::span<const float> gate, up, down;
};

struct ExpertScratch {
    std::vector<float> activation;
    std::vector<float> route_outputs;
};

// Input and output are [T,D]. Scratch must be disjoint from inputs and output.
// Use output only on success. No residual connection or shared branch is added.
bool execute_experts_cpu(const RoutingResult& routing, const MoeDispatchPlan& plan,
                         std::span<const ExpertWeights> experts,
                         std::size_t hidden, std::size_t intermediate,
                         std::span<const float> input, std::span<float> output,
                         ExpertScratch& scratch, std::string& error);

} // namespace bhrama::moe

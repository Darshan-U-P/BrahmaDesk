#include "../core/moe/moe_dispatcher.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace bhrama::moe;

#define REQUIRE(condition) do { \
    if (!(condition)) { \
        std::cerr << "[FAIL] " << __FILE__ << ':' << __LINE__ << " condition: " #condition << '\n'; \
        std::exit(EXIT_FAILURE); \
    } \
} while (false)

static RoutingResult make_routing(
    std::size_t token_count,
    std::size_t expert_count,
    std::size_t experts_per_token,
    std::vector<std::uint32_t> expert_indices) {
    RoutingResult routing;
    routing.token_count = token_count;
    routing.expert_count = expert_count;
    routing.experts_per_token = experts_per_token;
    routing.expert_indices = std::move(expert_indices);
    routing.selected_scores.assign(routing.expert_indices.size(), 0.25f);
    routing.routing_weights.assign(routing.expert_indices.size(), 0.5f);
    routing.token_offsets.resize(token_count + 1);
    for (std::size_t token = 0; token <= token_count; ++token) {
        routing.token_offsets[token] = token * experts_per_token;
    }
    return routing;
}

static bool same_routing(const RoutingResult& lhs, const RoutingResult& rhs) {
    return lhs.token_count == rhs.token_count
        && lhs.expert_count == rhs.expert_count
        && lhs.experts_per_token == rhs.experts_per_token
        && lhs.expert_indices == rhs.expert_indices
        && lhs.selected_scores == rhs.selected_scores
        && lhs.routing_weights == rhs.routing_weights
        && lhs.token_offsets == rhs.token_offsets
        && lhs.router.token_count == rhs.router.token_count
        && lhs.router.expert_count == rhs.router.expert_count
        && lhs.router.logits == rhs.router.logits
        && lhs.router.scores == rhs.router.scores;
}

static void require_valid_plan(const RoutingResult& routing, const MoeDispatchPlan& plan) {
    std::string error;
    if (!validate_dispatch_plan(routing, plan, error)) {
        std::cerr << "[FAIL] generated dispatch plan did not validate: " << error << '\n';
        std::exit(EXIT_FAILURE);
    }
}

static void require_invalid_plan(const RoutingResult& routing, const MoeDispatchPlan& plan) {
    std::string error;
    REQUIRE(!validate_dispatch_plan(routing, plan, error));
    REQUIRE(!error.empty());
}

static void build(const RoutingResult& routing, MoeDispatchPlan& plan, DispatchScratch& scratch) {
    std::string error;
    if (!build_dispatch_plan(routing, plan, scratch, error)) {
        std::cerr << "[FAIL] dispatch build failed: " << error << '\n';
        std::exit(EXIT_FAILURE);
    }
    REQUIRE(error.empty());
    require_valid_plan(routing, plan);
}

static void test_hand_calculated_stable_grouping() {
    const auto routing = make_routing(3, 4, 2, {2, 0, 1, 2, 0, 1});
    const auto original = routing;
    MoeDispatchPlan plan;
    DispatchScratch scratch;
    build(routing, plan, scratch);

    REQUIRE(plan.expert_offsets == std::vector<std::size_t>({0, 2, 4, 6, 6}));
    REQUIRE(plan.token_indices == std::vector<std::uint32_t>({0, 2, 1, 2, 0, 1}));
    REQUIRE(plan.route_slots == std::vector<std::uint32_t>({1, 4, 2, 5, 0, 3}));
    REQUIRE(same_routing(routing, original));

    // Every original route slot is present once and maps to its original token and expert.
    std::vector<std::size_t> seen(routing.expert_indices.size(), 0);
    for (std::size_t expert = 0; expert < routing.expert_count; ++expert) {
        for (std::size_t position = plan.expert_offsets[expert];
             position < plan.expert_offsets[expert + 1]; ++position) {
            const std::size_t token = plan.token_indices[position];
            const std::size_t route_slot = plan.route_slots[position];
            REQUIRE(token < routing.token_count);
            REQUIRE(route_slot < routing.expert_indices.size());
            REQUIRE(routing.expert_indices[route_slot] == expert);
            REQUIRE(route_slot >= routing.token_offsets[token]);
            REQUIRE(route_slot < routing.token_offsets[token + 1]);
            ++seen[route_slot];
        }
    }
    for (const auto count : seen) REQUIRE(count == 1);
}

static void test_empty_groups_and_empty_batch() {
    const auto routing = make_routing(2, 5, 1, {1, 4});
    MoeDispatchPlan plan;
    DispatchScratch scratch;
    build(routing, plan, scratch);
    REQUIRE(plan.expert_offsets == std::vector<std::size_t>({0, 0, 1, 1, 1, 2}));
    REQUIRE(plan.token_indices == std::vector<std::uint32_t>({0, 1}));
    REQUIRE(plan.route_slots == std::vector<std::uint32_t>({0, 1}));

    const auto empty = make_routing(0, 4, 2, {});
    build(empty, plan, scratch);
    REQUIRE(plan.expert_offsets == std::vector<std::size_t>({0, 0, 0, 0, 0}));
    REQUIRE(plan.token_indices.empty());
    REQUIRE(plan.route_slots.empty());
}

static void test_single_expert_and_uneven_distribution() {
    const auto single = make_routing(4, 1, 1, {0, 0, 0, 0});
    MoeDispatchPlan plan;
    DispatchScratch scratch;
    build(single, plan, scratch);
    REQUIRE(plan.expert_offsets == std::vector<std::size_t>({0, 4}));
    REQUIRE(plan.token_indices == std::vector<std::uint32_t>({0, 1, 2, 3}));
    REQUIRE(plan.route_slots == std::vector<std::uint32_t>({0, 1, 2, 3}));

    const auto uneven = make_routing(5, 5, 2, {4, 4, 4, 4, 4, 4, 4, 1, 4, 0});
    build(uneven, plan, scratch);
    REQUIRE(plan.expert_offsets == std::vector<std::size_t>({0, 1, 2, 2, 2, 10}));
    REQUIRE(plan.token_indices == std::vector<std::uint32_t>({4, 3, 0, 0, 1, 1, 2, 2, 3, 4}));
    REQUIRE(plan.route_slots == std::vector<std::uint32_t>({9, 7, 0, 1, 2, 3, 4, 5, 6, 8}));
}

static void test_invalid_expert_and_routing_arrays() {
    MoeDispatchPlan plan;
    DispatchScratch scratch;
    std::string error;
    auto routing = make_routing(2, 3, 1, {0, 3});
    plan.expert_offsets = {0, 1};
    plan.token_indices = {99};
    plan.route_slots = {99};
    REQUIRE(!build_dispatch_plan(routing, plan, scratch, error));
    REQUIRE(error.find("expert index") != std::string::npos);
    REQUIRE(plan.expert_offsets.empty() && plan.token_indices.empty() && plan.route_slots.empty());

    routing = make_routing(2, 3, 1, {0, 1});
    routing.expert_indices.pop_back();
    REQUIRE(!build_dispatch_plan(routing, plan, scratch, error));
    REQUIRE(error.find("expert_indices size") != std::string::npos);

    routing = make_routing(2, 3, 1, {0, 1});
    routing.selected_scores.clear();
    REQUIRE(!build_dispatch_plan(routing, plan, scratch, error));
    REQUIRE(error.find("selected_scores size") != std::string::npos);

    routing = make_routing(2, 3, 1, {0, 1});
    routing.routing_weights.pop_back();
    REQUIRE(!build_dispatch_plan(routing, plan, scratch, error));
    REQUIRE(error.find("routing_weights size") != std::string::npos);

    routing = make_routing(2, 3, 1, {0, 1});
    routing.token_offsets.pop_back();
    REQUIRE(!build_dispatch_plan(routing, plan, scratch, error));
    REQUIRE(error.find("token_offsets size") != std::string::npos);

    routing = make_routing(2, 3, 1, {0, 1});
    routing.token_offsets[1] = 0;
    REQUIRE(!build_dispatch_plan(routing, plan, scratch, error));
    REQUIRE(error.find("fixed top-K") != std::string::npos);

    routing = make_routing(2, 3, 1, {0, 1});
    routing.expert_count = 0;
    REQUIRE(!build_dispatch_plan(routing, plan, scratch, error));

    routing = make_routing(2, 3, 0, {});
    REQUIRE(!build_dispatch_plan(routing, plan, scratch, error));
}

static void test_non_finite_values() {
    MoeDispatchPlan plan;
    DispatchScratch scratch;
    std::string error;

    auto routing = make_routing(1, 2, 1, {1});
    routing.selected_scores[0] = std::numeric_limits<float>::quiet_NaN();
    REQUIRE(!build_dispatch_plan(routing, plan, scratch, error));
    REQUIRE(error.find("selected_scores") != std::string::npos);

    routing = make_routing(1, 2, 1, {1});
    routing.routing_weights[0] = std::numeric_limits<float>::infinity();
    REQUIRE(!build_dispatch_plan(routing, plan, scratch, error));
    REQUIRE(error.find("routing_weights") != std::string::npos);
}

static void test_validator_rejects_incorrect_mapping() {
    const auto routing = make_routing(3, 4, 2, {2, 0, 1, 2, 0, 1});
    MoeDispatchPlan plan;
    DispatchScratch scratch;
    build(routing, plan, scratch);

    auto invalid = plan;
    invalid.route_slots[0] = invalid.route_slots[1]; // Duplicate/misplaced route slot.
    require_invalid_plan(routing, invalid);

    invalid = plan;
    invalid.token_indices[0] = 2; // Wrong source token.
    require_invalid_plan(routing, invalid);

    invalid = plan;
    invalid.expert_offsets[2] = invalid.expert_offsets[1] - 1; // Non-monotonic boundary.
    require_invalid_plan(routing, invalid);

    invalid = plan;
    invalid.expert_offsets.back() -= 1; // Dropped route.
    require_invalid_plan(routing, invalid);

    invalid = plan;
    invalid.token_indices.pop_back();
    require_invalid_plan(routing, invalid);
}

static void test_determinism_and_scratch_reuse() {
    const auto routing = make_routing(5, 4, 2, {2, 0, 1, 2, 2, 0, 3, 2, 1, 3});
    MoeDispatchPlan first;
    MoeDispatchPlan second;
    DispatchScratch scratch;
    build(routing, first, scratch);
    const auto counts_capacity = scratch.expert_counts.capacity();
    const auto cursors_capacity = scratch.expert_cursors.capacity();
    build(routing, second, scratch);
    REQUIRE(first.expert_offsets == second.expert_offsets);
    REQUIRE(first.token_indices == second.token_indices);
    REQUIRE(first.route_slots == second.route_slots);
    REQUIRE(scratch.expert_counts.capacity() == counts_capacity);
    REQUIRE(scratch.expert_cursors.capacity() == cursors_capacity);
}

static void test_overflow_and_index_conversion() {
    MoeDispatchPlan plan;
    DispatchScratch scratch;
    std::string error;

    auto routing = make_routing(0, 2, 2, {});
    routing.token_count = std::numeric_limits<std::size_t>::max();
    REQUIRE(!build_dispatch_plan(routing, plan, scratch, error));
    REQUIRE(error.find("overflows") != std::string::npos);

    if constexpr (std::numeric_limits<std::size_t>::max()
                  > std::numeric_limits<std::uint32_t>::max()) {
        routing = make_routing(0, 2, 1, {});
        routing.token_count = static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) + 2;
        REQUIRE(!build_dispatch_plan(routing, plan, scratch, error));
        REQUIRE(error.find("token_count") != std::string::npos);

        routing = make_routing(0, 2, 2, {});
        routing.token_count = static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max() / 2) + 2;
        REQUIRE(!build_dispatch_plan(routing, plan, scratch, error));
        REQUIRE(error.find("route slot") != std::string::npos);
    }
}

int main() {
    test_hand_calculated_stable_grouping();
    test_empty_groups_and_empty_batch();
    test_single_expert_and_uneven_distribution();
    test_invalid_expert_and_routing_arrays();
    test_non_finite_values();
    test_validator_rejects_incorrect_mapping();
    test_determinism_and_scratch_reuse();
    test_overflow_and_index_conversion();
    std::cout << "[PASS] test_moe_dispatcher\n";
    return EXIT_SUCCESS;
}

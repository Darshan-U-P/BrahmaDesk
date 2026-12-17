#include "moe_dispatcher.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <stdexcept>

namespace bhrama::moe {
namespace {

struct ValidatedRouting {
    std::size_t assignment_count = 0;
    std::size_t offset_count = 0;
};

bool checked_product(std::size_t lhs, std::size_t rhs, std::size_t& product) noexcept {
    if (lhs != 0 && rhs > std::numeric_limits<std::size_t>::max() / lhs) return false;
    product = lhs * rhs;
    return true;
}

bool fail(std::string& error, const char* message) {
    error = message;
    return false;
}

bool validate_routing_input(
    const RoutingResult& routing,
    ValidatedRouting& validated,
    std::string& error) {
    error.clear();
    validated = {};

    if (routing.expert_count == 0) return fail(error, "routing expert_count must be greater than zero");
    if (routing.expert_count - 1 > std::numeric_limits<std::uint32_t>::max()) {
        return fail(error, "routing expert_count exceeds the expert index representation");
    }
    if (routing.experts_per_token == 0) {
        return fail(error, "routing experts_per_token must be greater than zero");
    }
    if (routing.experts_per_token > routing.expert_count) {
        return fail(error, "routing experts_per_token cannot exceed expert_count");
    }
    if (routing.token_count == std::numeric_limits<std::size_t>::max()) {
        return fail(error, "routing token offset count overflows size_t");
    }

    std::size_t assignment_count = 0;
    if (!checked_product(routing.token_count, routing.experts_per_token, assignment_count)) {
        return fail(error, "routing token_count * experts_per_token overflows size_t");
    }
    if (routing.token_count != 0
        && routing.token_count - 1 > std::numeric_limits<std::uint32_t>::max()) {
        return fail(error, "routing token_count exceeds the token index representation");
    }
    if (assignment_count != 0
        && assignment_count - 1 > std::numeric_limits<std::uint32_t>::max()) {
        return fail(error, "routing assignment count exceeds the route slot representation");
    }
    if (routing.expert_count == std::numeric_limits<std::size_t>::max()) {
        return fail(error, "routing expert offset count overflows size_t");
    }

    const std::size_t offset_count = routing.token_count + 1;
    if (routing.expert_indices.size() != assignment_count) {
        return fail(error, "routing expert_indices size must equal token_count * experts_per_token");
    }
    if (routing.selected_scores.size() != assignment_count) {
        return fail(error, "routing selected_scores size must equal token_count * experts_per_token");
    }
    if (routing.routing_weights.size() != assignment_count) {
        return fail(error, "routing routing_weights size must equal token_count * experts_per_token");
    }
    if (routing.token_offsets.size() != offset_count) {
        return fail(error, "routing token_offsets size must equal token_count + 1");
    }

    for (std::size_t token = 0; token <= routing.token_count; ++token) {
        const std::size_t expected_offset = token * routing.experts_per_token;
        if (routing.token_offsets[token] != expected_offset) {
            return fail(error, "routing token_offsets do not match fixed top-K token-major ranges");
        }
    }
    if (routing.token_offsets.front() != 0 || routing.token_offsets.back() != assignment_count) {
        return fail(error, "routing token_offsets must begin at zero and end at the assignment count");
    }

    for (std::size_t route_slot = 0; route_slot < assignment_count; ++route_slot) {
        if (routing.expert_indices[route_slot] >= routing.expert_count) {
            return fail(error, "routing contains an expert index outside expert_count");
        }
        if (!std::isfinite(routing.selected_scores[route_slot])) {
            return fail(error, "routing selected_scores contains a non-finite value");
        }
        if (!std::isfinite(routing.routing_weights[route_slot])) {
            return fail(error, "routing routing_weights contains a non-finite value");
        }
    }

    validated.assignment_count = assignment_count;
    validated.offset_count = offset_count;
    return true;
}

void clear_plan(MoeDispatchPlan& plan) noexcept {
    plan.expert_offsets.clear();
    plan.token_indices.clear();
    plan.route_slots.clear();
}

bool fail_build(MoeDispatchPlan& output, std::string& error, const char* message) {
    clear_plan(output);
    error = message;
    return false;
}

} // namespace

bool build_dispatch_plan(
    const RoutingResult& routing,
    MoeDispatchPlan& output,
    DispatchScratch& scratch,
    std::string& error) {
    clear_plan(output);
    error.clear();

    ValidatedRouting validated;
    if (!validate_routing_input(routing, validated, error)) {
        clear_plan(output);
        return false;
    }

    try {
        scratch.expert_counts.assign(routing.expert_count, 0);
        scratch.expert_cursors.resize(routing.expert_count);

        output.expert_offsets.assign(routing.expert_count + 1, 0);
        output.token_indices.resize(validated.assignment_count);
        output.route_slots.resize(validated.assignment_count);

        // Count all token-to-expert assignments.
        for (std::size_t route_slot = 0; route_slot < validated.assignment_count; ++route_slot) {
            const std::size_t expert = routing.expert_indices[route_slot];
            if (scratch.expert_counts[expert] == std::numeric_limits<std::size_t>::max()) {
                return fail_build(output, error, "expert assignment count overflows size_t");
            }
            ++scratch.expert_counts[expert];
        }

        // Exclusive prefix sum gives the contiguous output segment for each expert.
        std::size_t prefix = 0;
        for (std::size_t expert = 0; expert < routing.expert_count; ++expert) {
            output.expert_offsets[expert] = prefix;
            if (scratch.expert_counts[expert] > std::numeric_limits<std::size_t>::max() - prefix) {
                return fail_build(output, error, "expert assignment prefix sum overflows size_t");
            }
            prefix += scratch.expert_counts[expert];
        }
        output.expert_offsets[routing.expert_count] = prefix;
        if (prefix != validated.assignment_count) {
            return fail_build(output, error, "expert assignment counts do not match routing assignment count");
        }

        std::copy_n(output.expert_offsets.begin(), routing.expert_count, scratch.expert_cursors.begin());

        // Token-major traversal makes each expert's grouped assignments stable by route slot.
        for (std::size_t token = 0; token < routing.token_count; ++token) {
            for (std::size_t route_slot = routing.token_offsets[token];
                 route_slot < routing.token_offsets[token + 1]; ++route_slot) {
                const std::size_t expert = routing.expert_indices[route_slot];
                const std::size_t destination = scratch.expert_cursors[expert]++;
                if (destination >= output.expert_offsets[expert + 1]) {
                    return fail_build(output, error, "expert scatter cursor exceeded its assigned range");
                }
                output.token_indices[destination] = static_cast<std::uint32_t>(token);
                output.route_slots[destination] = static_cast<std::uint32_t>(route_slot);
            }
        }

        for (std::size_t expert = 0; expert < routing.expert_count; ++expert) {
            if (scratch.expert_cursors[expert] != output.expert_offsets[expert + 1]) {
                return fail_build(output, error, "expert scatter did not fill its complete assigned range");
            }
        }
    } catch (const std::bad_alloc&) {
        return fail_build(output, error, "allocation failed while building the dispatch plan");
    } catch (const std::length_error&) {
        return fail_build(output, error, "dispatch plan dimensions exceed vector capacity");
    }

    return true;
}

bool validate_dispatch_plan(
    const RoutingResult& routing,
    const MoeDispatchPlan& plan,
    std::string& error) {
    ValidatedRouting validated;
    if (!validate_routing_input(routing, validated, error)) return false;

    if (plan.expert_offsets.size() != routing.expert_count + 1) {
        return fail(error, "dispatch expert_offsets size must equal expert_count + 1");
    }
    if (plan.token_indices.size() != validated.assignment_count) {
        return fail(error, "dispatch token_indices size does not match the assignment count");
    }
    if (plan.route_slots.size() != validated.assignment_count) {
        return fail(error, "dispatch route_slots size does not match the assignment count");
    }
    if (plan.expert_offsets.front() != 0
        || plan.expert_offsets.back() != validated.assignment_count) {
        return fail(error, "dispatch expert_offsets must begin at zero and end at the assignment count");
    }
    for (std::size_t expert = 0; expert < routing.expert_count; ++expert) {
        if (plan.expert_offsets[expert] > plan.expert_offsets[expert + 1]) {
            return fail(error, "dispatch expert_offsets must be monotonic");
        }
    }

    try {
        std::vector<std::size_t> expected_cursors(routing.expert_count);
        std::copy_n(plan.expert_offsets.begin(), routing.expert_count, expected_cursors.begin());

        // Compare each source route against its exact stable destination. This verifies
        // expert ownership, token identity, uniqueness, and conservation in one pass.
        for (std::size_t token = 0; token < routing.token_count; ++token) {
            for (std::size_t route_slot = routing.token_offsets[token];
                 route_slot < routing.token_offsets[token + 1]; ++route_slot) {
                const std::size_t expert = routing.expert_indices[route_slot];
                const std::size_t position = expected_cursors[expert]++;
                if (position >= plan.expert_offsets[expert + 1]) {
                    return fail(error, "dispatch expert range is too short for its source assignments");
                }
                if (plan.token_indices[position] != token) {
                    return fail(error, "dispatch token index does not match its source route");
                }
                if (plan.route_slots[position] != route_slot) {
                    return fail(error, "dispatch route slot is missing, duplicated, or unstable");
                }
            }
        }
        for (std::size_t expert = 0; expert < routing.expert_count; ++expert) {
            if (expected_cursors[expert] != plan.expert_offsets[expert + 1]) {
                return fail(error, "dispatch expert range contains an unassigned or duplicate route");
            }
        }
    } catch (const std::bad_alloc&) {
        return fail(error, "allocation failed while validating the dispatch plan");
    } catch (const std::length_error&) {
        return fail(error, "dispatch validation dimensions exceed vector capacity");
    }

    error.clear();
    return true;
}

} // namespace bhrama::moe

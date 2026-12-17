#pragma once

#include "moe_routing_result.hpp"
#include "moe_dispatch_plan.hpp"

#include <string>

namespace bhrama::moe {

// Builds a stable expert-major assignment plan from token-major routing output.
// Invalidates output on failure. Routing data is read-only; scratch may be reused.
bool build_dispatch_plan(
    const RoutingResult& routing,
    MoeDispatchPlan& output,
    DispatchScratch& scratch,
    std::string& error);

// Verifies offsets and the complete, stable route-slot -> expert/token mapping.
bool validate_dispatch_plan(
    const RoutingResult& routing,
    const MoeDispatchPlan& plan,
    std::string& error);

} // namespace bhrama::moe

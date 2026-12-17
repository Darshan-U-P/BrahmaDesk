#pragma once

#include "moe_types.hpp"

#include <string>

namespace bhrama::moe {

// Validates common fields, architecture option types, and config-declared normalization policy.
// Adapters additionally enforce their supported score, bias, scale, and shared-branch semantics.
bool validate_moe_config(const MoEConfig& config, std::string& error);

} // namespace bhrama::moe

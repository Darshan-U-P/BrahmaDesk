#pragma once

#include "architecture_types.hpp"

#include <string>
#include <vector>

namespace bhrama::architecture {

struct OperatorCapability {
    Operator operation = Operator::Embedding;
    ComputeBackend backend = ComputeBackend::CPU;
    CapabilityStatus status = CapabilityStatus::Unavailable;
    std::string implementation;
    std::string evidence;
};

class OperatorRegistry {
public:
    static const OperatorRegistry& instance();
    CapabilityStatus status(Operator operation, ComputeBackend backend) const noexcept;
    const std::vector<OperatorCapability>& capabilities() const noexcept { return capabilities_; }

private:
    OperatorRegistry();
    std::vector<OperatorCapability> capabilities_;
};

} // namespace bhrama::architecture

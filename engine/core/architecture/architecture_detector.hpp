#pragma once

#include "architecture_registry.hpp"

namespace bhrama::architecture {

class ArchitectureDetector {
public:
    explicit ArchitectureDetector(const ArchitectureRegistry& registry = ArchitectureRegistry::instance())
        : registry_(registry) {}

    ArchitectureDetectionResult detect(
        const MetadataMap& metadata,
        const std::vector<MetadataConflict>& conflicts = {}) const;

private:
    const ArchitectureRegistry& registry_;
};

} // namespace bhrama::architecture

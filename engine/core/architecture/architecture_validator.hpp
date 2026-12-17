#pragma once

#include "architecture_detector.hpp"

namespace bhrama::architecture {

ValidationResult validate_metadata(
    const ArchitectureDetectionResult& detection,
    const MetadataMap& metadata,
    const ArchitectureRegistry& registry = ArchitectureRegistry::instance());

ValidationResult validate_tensors(
    const ArchitectureDetectionResult& detection,
    const MetadataMap& metadata,
    const std::vector<TensorDescriptor>& tensors,
    const ArchitectureRegistry& registry = ArchitectureRegistry::instance());

} // namespace bhrama::architecture

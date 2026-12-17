#pragma once

#include "architecture_descriptor.hpp"

namespace bhrama::architecture {

// Static extensions describe architecture-specific validation and requirements.
// Runtime construction remains bound to the existing engine until its monolithic
// TransformerEngine is split into a reusable runtime interface.
class IArchitectureExtension {
public:
    virtual ~IArchitectureExtension() = default;
    virtual const ArchitectureDescriptor& descriptor() const noexcept = 0;
    virtual ValidationResult validate_metadata(const MetadataMap& metadata) const = 0;
    virtual ValidationResult validate_tensors(
        const MetadataMap& metadata,
        const std::vector<TensorDescriptor>& tensors) const = 0;
};

} // namespace bhrama::architecture

#pragma once

#include "architecture_descriptor.hpp"

#include <optional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace bhrama::architecture {

class IArchitectureExtension;

class ArchitectureRegistry {
public:
    ArchitectureRegistry();
    static const ArchitectureRegistry& instance();

    const ArchitectureDescriptor* find(ModelArchitecture architecture) const noexcept;
    const ArchitectureDescriptor* find_identifier(std::string_view identifier) const noexcept;
    const std::vector<ArchitectureDescriptor>& descriptors() const noexcept { return descriptors_; }
    const IArchitectureExtension* extension(ModelArchitecture architecture) const noexcept;
    bool register_extension(std::shared_ptr<const IArchitectureExtension> extension, std::string& error);
    void freeze() noexcept { frozen_ = true; }
    bool frozen() const noexcept { return frozen_; }

    static std::string normalize_identifier(std::string_view identifier);
    static std::vector<std::string> validate_descriptor_set(
        const std::vector<ArchitectureDescriptor>& descriptors);

private:
    std::vector<ArchitectureDescriptor> descriptors_;
    std::vector<std::shared_ptr<const IArchitectureExtension>> extensions_;
    bool frozen_ = false;
};

const char* to_string(ModelArchitecture value) noexcept;
const char* to_string(ArchitectureFamily value) noexcept;
const char* to_string(NativeSupportStatus value) noexcept;
const char* to_string(ComputeBackend value) noexcept;
const char* to_string(CapabilityStatus value) noexcept;
const char* to_string(Operator value) noexcept;
const char* to_string(Severity value) noexcept;

} // namespace bhrama::architecture

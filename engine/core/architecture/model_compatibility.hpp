#pragma once

#include "architecture_validator.hpp"
#include "operator_registry.hpp"

#include <string>

namespace bhrama::architecture {

struct BackendCompatibility {
    ComputeBackend backend = ComputeBackend::CPU;
    bool complete = false;
    std::vector<std::pair<Operator, CapabilityStatus>> operators;
};

struct ModelCompatibilityReport {
    std::string model_path;
    std::string format = "GGUF";
    ArchitectureDetectionResult detection;
    ValidationResult metadata_validation;
    ValidationResult tensor_validation;
    NativeSupportStatus native_status = NativeSupportStatus::Unsupported;
    bool native_available = false;
    ExecutionRoute selected_route = ExecutionRoute::None;
    std::string route_reason;
    std::vector<BackendCompatibility> backends;
};

ModelCompatibilityReport make_compatibility_report(
    const std::string& model_path,
    const MetadataMap& metadata,
    const std::vector<TensorDescriptor>& tensors,
    const std::vector<MetadataConflict>& conflicts = {},
    const ArchitectureRegistry& registry = ArchitectureRegistry::instance());

void choose_execution_route(ModelCompatibilityReport& report, ExecutionMode mode);

std::string render_compatibility_report(const ModelCompatibilityReport& report);
std::string compatibility_manifest_json(const ArchitectureRegistry& registry = ArchitectureRegistry::instance());

} // namespace bhrama::architecture

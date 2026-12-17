#include "model_compatibility.hpp"

#include <algorithm>
#include <sstream>

namespace bhrama::architecture {
namespace {

std::string json_escape(const std::string& value) {
    std::string out;
    out.reserve(value.size() + 2);
    for (unsigned char c : value) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: if (c >= 0x20) out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

template <typename Range, typename Convert>
std::string json_array(const Range& values, Convert convert) {
    std::string out = "[";
    bool first = true;
    for (const auto& value : values) {
        if (!first) out += ",";
        first = false;
        out += convert(value);
    }
    out += "]";
    return out;
}

std::string quote(const std::string& value) { return "\"" + json_escape(value) + "\""; }

bool capability_satisfies(CapabilityStatus status) {
    return status == CapabilityStatus::Implemented || status == CapabilityStatus::Tested;
}

std::string validation_name(ValidationState state) {
    switch (state) {
        case ValidationState::Valid: return "PASS";
        case ValidationState::Invalid: return "FAIL";
        default: return "NOT IMPLEMENTED";
    }
}

} // namespace

ModelCompatibilityReport make_compatibility_report(const std::string& model_path, const MetadataMap& metadata,
    const std::vector<TensorDescriptor>& tensors, const std::vector<MetadataConflict>& conflicts,
    const ArchitectureRegistry& registry) {
    ModelCompatibilityReport report;
    report.model_path = model_path;
    report.detection = ArchitectureDetector(registry).detect(metadata, conflicts);
    report.metadata_validation = validate_metadata(report.detection, metadata, registry);
    report.tensor_validation = validate_tensors(report.detection, metadata, tensors, registry);

    const auto* descriptor = report.detection.recognized ? registry.find(report.detection.architecture) : nullptr;
    if (descriptor) {
        report.native_status = descriptor->native_status;
    }

    const auto& operators = OperatorRegistry::instance();
    for (ComputeBackend backend : {ComputeBackend::CPU, ComputeBackend::CUDA}) {
        BackendCompatibility compatibility;
        compatibility.backend = backend;
        compatibility.complete = descriptor && !descriptor->required_operators.empty();
        if (descriptor) {
            for (const auto operation : descriptor->required_operators) {
                const auto status = operators.status(operation, backend);
                compatibility.operators.emplace_back(operation, status);
                if (!capability_satisfies(status)) compatibility.complete = false;
            }
        }
        report.backends.push_back(std::move(compatibility));
    }

    const auto cpu = std::find_if(report.backends.begin(), report.backends.end(), [](const auto& b) { return b.backend == ComputeBackend::CPU; });
    report.native_available = report.detection.errors.empty() && descriptor && descriptor->native_status == NativeSupportStatus::NativeValidated &&
        report.metadata_validation.state == ValidationState::Valid &&
        report.tensor_validation.state == ValidationState::Valid && cpu != report.backends.end() && cpu->complete;
    choose_execution_route(report, ExecutionMode::Automatic);
    return report;
}

void choose_execution_route(ModelCompatibilityReport& report, ExecutionMode mode) {
    // Both modes require the same validated path.
    report.selected_route = report.native_available ? ExecutionRoute::Native : ExecutionRoute::None;
    if (report.native_available) {
        report.route_reason = mode == ExecutionMode::Native ? "Explicit native request accepted" : "Validated native path selected";
        return;
    }
    std::string reason;
    if (!report.detection.errors.empty()) reason = report.detection.errors.front();
    else if (!report.detection.recognized) reason = "Unknown architecture. No native implementation registered";
    else if (report.native_status == NativeSupportStatus::NativePartial)
        reason = "Native implementation is partial. Real-checkpoint numerical validation is incomplete";
    else if (report.native_status == NativeSupportStatus::Unsupported)
        reason = "Native implementation unavailable";
    else if (report.metadata_validation.state != ValidationState::Valid) reason = "Metadata validation failed";
    else if (report.tensor_validation.state != ValidationState::Valid) reason = "Tensor validation failed";
    else reason = "Missing native CPU operators";
    const auto& id = report.detection.original_identifier;
    report.route_reason = "Architecture " + (id.empty() ? std::string("unknown") : id) +
        " [" + to_string(report.native_status) + "] " + reason + ". External runtime delegation is disabled.";
}

std::string render_compatibility_report(const ModelCompatibilityReport& report) {
    std::ostringstream out;
    const auto* descriptor = report.detection.recognized ? ArchitectureRegistry::instance().find(report.detection.architecture) : nullptr;
    out << "BhramaEngine Model Compatibility Report\n"
        << "========================================\n\n"
        << "Model: " << report.model_path << "\n"
        << "Format: " << report.format << "\n\n"
        << "Architecture:\n  ";
    if (descriptor) out << to_string(descriptor->architecture) << " (" << report.detection.original_identifier << ")\n";
    else out << "Unknown (" << (report.detection.original_identifier.empty() ? "missing" : report.detection.original_identifier) << ")\n";
    out << "  Recognized: " << (report.detection.recognized ? "YES" : "NO") << "\n"
        << "  Native support: " << to_string(report.native_status) << "\n"
        << "  Metadata validation: " << validation_name(report.metadata_validation.state) << "\n"
        << "  Tensor validation: " << validation_name(report.tensor_validation.state) << "\n";

    for (const auto& backend : report.backends) {
        out << "  " << to_string(backend.backend) << " operator primitives: " << (backend.complete ? "AVAILABLE" : "PARTIAL/UNAVAILABLE") << "\n";
        for (const auto& [operation, status] : backend.operators)
            out << "    " << to_string(operation) << ": " << to_string(status) << "\n";
    }
    if (descriptor) {
        out << "\nKnown limitations:\n";
        for (const auto& limitation : descriptor->known_limitations) out << "  - " << limitation << "\n";
    }
    for (const auto& warning : report.detection.warnings) out << "\nWarning: " << warning << "\n";
    for (const auto& error : report.detection.errors) out << "\nError: " << error << "\n";
    for (const auto& issue : report.metadata_validation.issues)
        out << "\n" << to_string(issue.severity) << " metadata " << issue.field << ": " << issue.message << "\n";
    for (const auto& issue : report.tensor_validation.issues)
        out << "\n" << to_string(issue.severity) << " tensor " << issue.field << ": " << issue.message << "\n";
    out << "\nNative execution: " << (report.native_available ? "AVAILABLE" : "NO")
        << "\nSelected route: " << (report.selected_route == ExecutionRoute::Native ? "NATIVE" : "NONE")
        << "\nReason: " << report.route_reason << "\n";
    return out.str();
}

std::string compatibility_manifest_json(const ArchitectureRegistry& registry) {
    std::ostringstream out;
    out << "{\n  \"schema_version\": 2,\n  \"source\": \"BhramaEngine architecture registry\",\n  \"architectures\": [\n";
    for (size_t i = 0; i < registry.descriptors().size(); ++i) {
        const auto& d = registry.descriptors()[i];
        out << "    {\n"
            << "      \"architecture\": " << quote(d.canonical_name) << ",\n"
            << "      \"enum\": " << quote(to_string(d.architecture)) << ",\n"
            << "      \"identifiers\": " << json_array(d.metadata_names, [](const auto& n) { return quote(n); }) << ",\n"
            << "      \"family\": " << quote(to_string(d.family)) << ",\n"
            << "      \"native_status\": " << quote(to_string(d.native_status)) << ",\n"
            << "      \"native_runtime_available\": " << (d.native_status == NativeSupportStatus::NativeValidated ? "true" : "false") << ",\n"
            << "      \"required_metadata\": " << json_array(d.required_metadata, [](const auto& n) { return quote(n); }) << ",\n"
            << "      \"optional_metadata\": " << json_array(d.optional_metadata, [](const auto& n) { return quote(n); }) << ",\n"
            << "      \"required_tensor_groups\": " << json_array(d.required_tensor_groups, [](const auto& n) { return quote(n); }) << ",\n"
            << "      \"required_operators\": " << json_array(d.required_operators, [](auto op) { return quote(to_string(op)); }) << ",\n"
            << "      \"cpu_support\": [";
        for (size_t j = 0; j < d.required_operators.size(); ++j) {
            const auto op = d.required_operators[j];
            if (j) out << ", ";
            out << "{\"operator\":" << quote(to_string(op)) << ",\"status\":" << quote(to_string(OperatorRegistry::instance().status(op, ComputeBackend::CPU))) << "}";
        }
        out << "],\n      \"cuda_support\": [";
        for (size_t j = 0; j < d.required_operators.size(); ++j) {
            const auto op = d.required_operators[j];
            if (j) out << ", ";
            out << "{\"operator\":" << quote(to_string(op)) << ",\"status\":" << quote(to_string(OperatorRegistry::instance().status(op, ComputeBackend::CUDA))) << "}";
        }
        out << "],\n"
            << "      \"supported_variants\": " << json_array(d.supported_variants, [](const auto& n) { return quote(n); }) << ",\n"
            << "      \"known_limitations\": " << json_array(d.known_limitations, [](const auto& n) { return quote(n); }) << ",\n"
            << "      \"validation_evidence\": " << json_array(d.validation_evidence, [](const auto& n) { return quote(n); }) << ",\n"
            << "      \"tested_checkpoints\": " << json_array(d.tested_checkpoints, [](const auto& n) { return quote(n); }) << ",\n"
            << "      \"last_validation_version\": " << quote(d.last_validation_version) << "\n"
            << "    }" << (i + 1 == registry.descriptors().size() ? "\n" : ",\n");
    }
    out << "  ]\n}\n";
    return out.str();
}

} // namespace bhrama::architecture

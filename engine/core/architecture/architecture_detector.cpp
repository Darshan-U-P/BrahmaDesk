#include "architecture_detector.hpp"

#include <algorithm>

namespace bhrama::architecture {
namespace {

std::string value_as_string(const MetadataValue& value) {
    if (const auto* text = std::get_if<std::string>(&value)) return *text;
    if (const auto* integer = std::get_if<int64_t>(&value)) return std::to_string(*integer);
    if (const auto* real = std::get_if<double>(&value)) return std::to_string(*real);
    return std::get<bool>(value) ? "true" : "false";
}

bool is_architecture_metadata_key(std::string_view suffix) {
    return suffix == "embedding_length" || suffix == "block_count" || suffix == "attention.head_count" ||
        suffix == "attention.head_count_kv" || suffix == "attention.key_length" || suffix == "attention.value_length" ||
        suffix == "attention.sliding_window" || suffix == "expert_count" || suffix == "expert_used_count" ||
        suffix == "attention.kv_lora_rank" || suffix == "attention.q_lora_rank" || suffix == "ssm.state_size" ||
        suffix == "ssm.inner_size" || suffix == "ssm.conv_kernel" || suffix == "encoder.block_count" ||
        suffix == "decoder.block_count";
}

} // namespace

ArchitectureDetectionResult ArchitectureDetector::detect(
    const MetadataMap& metadata,
    const std::vector<MetadataConflict>& conflicts) const {
    ArchitectureDetectionResult result;
    const auto arch_it = metadata.find("general.architecture");
    if (arch_it == metadata.end()) {
        result.errors.emplace_back("Missing GGUF metadata general.architecture");
    } else if (const auto* identifier = std::get_if<std::string>(&arch_it->second)) {
        result.original_identifier = *identifier;
        if (result.original_identifier.empty()) {
            result.errors.emplace_back("GGUF metadata general.architecture is empty");
        } else if (const auto* descriptor = registry_.find_identifier(result.original_identifier)) {
            result.recognized = true;
            result.architecture = descriptor->architecture;
            result.family = descriptor->family;
            result.canonical_identifier = descriptor->canonical_name;
            result.metadata_namespace = descriptor->canonical_name;
            const auto has_namespace = [&metadata](const std::string& name) {
                const auto prefix = name + ".";
                return std::any_of(metadata.begin(), metadata.end(), [&prefix](const auto& item) {
                    return item.first.compare(0, prefix.size(), prefix) == 0;
                });
            };
            if (has_namespace(result.original_identifier)) result.metadata_namespace = result.original_identifier;
            else {
                for (const auto& name : descriptor->metadata_names) {
                    if (has_namespace(name)) { result.metadata_namespace = name; break; }
                }
            }
            if (result.original_identifier != descriptor->canonical_name) {
                result.warnings.emplace_back("Architecture identifier alias resolved to " + descriptor->canonical_name +
                    "; original identifier is preserved");
            }
        } else {
            result.canonical_identifier = *identifier;
            result.warnings.emplace_back("Unknown GGUF architecture identifier: " + result.original_identifier);
        }
    } else {
        result.errors.emplace_back("GGUF metadata general.architecture must be a string");
    }

    for (const auto& conflict : conflicts) {
        if (conflict.key == "general.architecture" && conflict.first_value != conflict.conflicting_value) {
            result.errors.emplace_back("Conflicting duplicate general.architecture values: '" + conflict.first_value +
                "' and '" + conflict.conflicting_value + "'");
        }
    }

    if (result.recognized) {
        for (const auto& [key, unused] : metadata) {
            (void)unused;
            const auto dot = key.find('.');
            if (dot == std::string::npos || !is_architecture_metadata_key(std::string_view(key).substr(dot + 1))) continue;
            const auto* namespaced_descriptor = registry_.find_identifier(std::string_view(key).substr(0, dot));
            if (!namespaced_descriptor || namespaced_descriptor->architecture == result.architecture) continue;
            result.errors.emplace_back("Conflicting architecture metadata namespace '" + key.substr(0, dot) +
                "' found alongside general.architecture='" + result.original_identifier + "'");
            break;
        }
    }

    return result;
}

} // namespace bhrama::architecture

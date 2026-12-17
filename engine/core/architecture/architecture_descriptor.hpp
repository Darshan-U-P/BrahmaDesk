#pragma once

#include "architecture_types.hpp"

#include <string>
#include <vector>

namespace bhrama::architecture {

struct ArchitectureDescriptor {
    ModelArchitecture architecture = ModelArchitecture::Unknown;
    std::string canonical_name;
    std::vector<std::string> metadata_names;
    ArchitectureFamily family = ArchitectureFamily::Unknown;
    AttentionType attention = AttentionType::Unknown;
    FeedForwardType feed_forward = FeedForwardType::Unknown;
    bool supports_moe = false;
    bool supports_mla = false;
    bool supports_sliding_window = false;
    bool supports_rope_scaling = false;
    bool supports_recurrent_state = false;
    bool supports_encoder = false;
    bool supports_decoder = false;
    bool supports_cross_attention = false;
    bool supports_multimodal = false;
    std::vector<std::string> required_metadata;
    std::vector<std::string> optional_metadata;
    std::vector<std::string> required_tensor_groups;
    std::vector<Operator> required_operators;
    bool uses_neox_rope = false;
    std::string chat_template;
    NativeSupportStatus native_status = NativeSupportStatus::Unsupported;
    std::vector<std::string> supported_variants;
    std::vector<std::string> known_limitations;
    std::vector<std::string> validation_evidence;
    std::vector<std::string> tested_checkpoints;
    std::string last_validation_version;
};

} // namespace bhrama::architecture

#include "architecture_validator.hpp"
#include "architecture_extension.hpp"

#include <algorithm>
#include <limits>
#include <unordered_map>

namespace bhrama::architecture {
namespace {

const MetadataValue* metadata_value(const MetadataMap& metadata, const std::string& key) {
    const auto it = metadata.find(key);
    return it == metadata.end() ? nullptr : &it->second;
}

bool positive_integer(const MetadataValue* value, int64_t& out) {
    if (!value) return false;
    if (const auto* integer = std::get_if<int64_t>(value)) out = *integer;
    else if (const auto* real = std::get_if<double>(value)) {
        if (*real < 0 || *real > static_cast<double>(std::numeric_limits<int64_t>::max())) return false;
        out = static_cast<int64_t>(*real);
    } else return false;
    return out > 0;
}

bool positive_number(const MetadataValue* value) {
    if (!value) return false;
    if (const auto* integer = std::get_if<int64_t>(value)) return *integer > 0;
    if (const auto* real = std::get_if<double>(value)) return *real > 0.0;
    return false;
}

void add_issue(ValidationResult& result, Severity severity, std::string field, std::string message,
               std::string expected = {}, std::string actual = {}) {
    result.issues.push_back({severity, std::move(field), std::move(message), std::move(expected), std::move(actual)});
    if (severity == Severity::Error) result.state = ValidationState::Invalid;
}

const TensorDescriptor* find_tensor(const std::unordered_map<std::string, const TensorDescriptor*>& tensors,
                                    const std::string& name) {
    const auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : it->second;
}

bool shape_is(const TensorDescriptor* tensor, uint64_t ne0, uint64_t ne1 = 1) {
    return tensor && tensor->dimensions.size() <= 2 && !tensor->dimensions.empty() &&
        tensor->dimensions[0] == ne0 && (tensor->dimensions.size() == 1 ? 1 : tensor->dimensions[1]) == ne1;
}

} // namespace

ValidationResult validate_metadata(const ArchitectureDetectionResult& detection, const MetadataMap& metadata,
                                   const ArchitectureRegistry& registry) {
    ValidationResult result;
    if (!detection.errors.empty()) {
        result.state = ValidationState::Invalid;
        for (const auto& error : detection.errors) add_issue(result, Severity::Error, "general.architecture", error);
    }
    if (!detection.recognized) {
        if (result.state != ValidationState::Invalid) result.state = ValidationState::NotImplemented;
        add_issue(result, Severity::Warning, "general.architecture", "No registered metadata schema exists for this identifier");
        return result;
    }

    const auto* descriptor = registry.find(detection.architecture);
    if (!descriptor) {
        result.state = ValidationState::Invalid;
        add_issue(result, Severity::Error, "general.architecture", "Resolved architecture has no descriptor");
        return result;
    }
    if (const auto* extension = registry.extension(detection.architecture))
        return extension->validate_metadata(metadata);

    const auto prefix = (detection.metadata_namespace.empty() ? descriptor->canonical_name : detection.metadata_namespace) + ".";
    std::unordered_map<std::string, int64_t> numeric;
    for (const auto& suffix : descriptor->required_metadata) {
        const auto key = prefix + suffix;
        int64_t value = 0;
        if (!positive_integer(metadata_value(metadata, key), value)) {
            add_issue(result, Severity::Error, key, metadata_value(metadata, key) ?
                "Metadata must be a positive integer" : "Required architecture metadata is missing", "positive integer");
        } else numeric.emplace(suffix, value);
    }
    for (const auto& suffix : descriptor->optional_metadata) {
        const auto key = prefix + suffix;
        if (const auto* raw = metadata_value(metadata, key)) {
            if (suffix.find("epsilon") != std::string::npos || suffix.find("freq_base") != std::string::npos) {
                if (!positive_number(raw)) add_issue(result, Severity::Error, key, "Metadata must be a positive number when present", "positive number");
                continue;
            }
            int64_t value = 0;
            if (!positive_integer(raw, value)) add_issue(result, Severity::Error, key, "Metadata must be a positive integer when present", "positive integer");
            else numeric.emplace(suffix, value);
        }
    }

    if (descriptor->native_status == NativeSupportStatus::NativeValidated ||
        descriptor->native_status == NativeSupportStatus::NativePartial) {
        const auto sliding = prefix + "attention.sliding_window";
        const auto scaling = prefix + "rope.scaling.type";
        if (!descriptor->supports_sliding_window && metadata_value(metadata, sliding)) {
            result.state = ValidationState::NotImplemented;
            add_issue(result, Severity::Warning, sliding, "Native execution does not implement this attention layout");
        }
        if (!descriptor->supports_rope_scaling && metadata_value(metadata, scaling)) {
            result.state = ValidationState::NotImplemented;
            add_issue(result, Severity::Warning, scaling, "Native execution does not implement scaled RoPE for this architecture");
        }
        const auto split = metadata_value(metadata, "split.count");
        int64_t split_count = 0;
        if (split && positive_integer(split, split_count) && split_count > 1) {
            result.state = ValidationState::NotImplemented;
            add_issue(result, Severity::Warning, "split.count", "Native loader accepts a single GGUF file only");
        }
    }

    const auto get = [&numeric](const char* key) -> int64_t {
        const auto it = numeric.find(key);
        return it == numeric.end() ? 0 : it->second;
    };
    const auto embd = get("embedding_length");
    const auto layers = get("block_count");
    const auto heads = get("attention.head_count");
    const auto kv_heads = get("attention.head_count_kv");
    if (heads && embd && embd % heads != 0 && !get("attention.key_length"))
        add_issue(result, Severity::Error, prefix + "attention.head_count", "Embedding length must divide evenly by attention heads when head dimension is not specified");
    if (kv_heads && heads && (kv_heads > heads || heads % kv_heads != 0))
        add_issue(result, Severity::Error, prefix + "attention.head_count_kv", "KV head count must divide attention head count", "positive divisor of attention.head_count");
    if (descriptor->supports_moe) {
        const auto experts = get("expert_count");
        const auto used = get("expert_used_count");
        if (experts && used && used > experts)
            add_issue(result, Severity::Error, prefix + "expert_used_count", "Active experts cannot exceed total experts", "<= expert_count");
    }
    if (descriptor->supports_mla) {
        const auto kv_rank = get("attention.kv_lora_rank");
        if (kv_rank == 0 && std::find(descriptor->required_metadata.begin(), descriptor->required_metadata.end(), "attention.kv_lora_rank") == descriptor->required_metadata.end())
            add_issue(result, Severity::Warning, prefix + "attention.kv_lora_rank", "Latent key/value rank was not present");
    }
    if (descriptor->supports_recurrent_state && !get("ssm.state_size"))
        add_issue(result, Severity::Warning, prefix + "ssm.state_size", "Recurrent state metadata is absent or not part of this architecture descriptor's required schema");
    if (layers && layers > 10000) add_issue(result, Severity::Error, prefix + "block_count", "Layer count is outside the supported metadata range", "1..10000");
    return result;
}

ValidationResult validate_tensors(const ArchitectureDetectionResult& detection, const MetadataMap& metadata,
                                  const std::vector<TensorDescriptor>& tensors,
                                  const ArchitectureRegistry& registry) {
    ValidationResult result;
    if (!detection.recognized) {
        result.state = ValidationState::NotImplemented;
        add_issue(result, Severity::Warning, "tensors", "Architecture is unknown; no layout assumptions were applied");
        return result;
    }
    const bool is_moe = detection.architecture == ModelArchitecture::Qwen2Moe ||
                        detection.architecture == ModelArchitecture::Qwen3Moe;
    if (detection.architecture != ModelArchitecture::Qwen2 &&
        detection.architecture != ModelArchitecture::Qwen3 &&
        !is_moe) {
        result.state = ValidationState::NotImplemented;
        add_issue(result, Severity::Warning, "tensors", "Tensor layout rules are not implemented for this architecture");
        return result;
    }

    const auto* descriptor = registry.find(detection.architecture);
    if (!descriptor) {
        result.state = ValidationState::Invalid;
        add_issue(result, Severity::Error, "tensors", "Resolved architecture has no descriptor");
        return result;
    }
    if (const auto* extension = registry.extension(detection.architecture))
        return extension->validate_tensors(metadata, tensors);
    std::unordered_map<std::string, const TensorDescriptor*> by_name;
    by_name.reserve(tensors.size());
    for (const auto& tensor : tensors) {
        if (!by_name.emplace(tensor.name, &tensor).second)
            add_issue(result, Severity::Error, tensor.name, "Duplicate tensor name");
    }

    const auto prefix = (detection.metadata_namespace.empty() ? descriptor->canonical_name : detection.metadata_namespace) + ".";
    auto read_positive = [&](const std::string& suffix, uint64_t fallback = 0) -> uint64_t {
        const auto* value = metadata_value(metadata, prefix + suffix);
        int64_t parsed = 0;
        return positive_integer(value, parsed) ? static_cast<uint64_t>(parsed) : fallback;
    };
    const uint64_t embd = read_positive("embedding_length");
    const uint64_t layers = read_positive("block_count");
    const uint64_t heads = read_positive("attention.head_count");
    const uint64_t kv_heads = read_positive("attention.head_count_kv", heads);
    const uint64_t head_dim = read_positive("attention.key_length", heads ? embd / heads : 0);
    const uint64_t ffn = read_positive("feed_forward_length");
    const uint64_t expert_count = is_moe ? read_positive("expert_count") : 0;
    const uint64_t expert_ffn = is_moe ? read_positive("expert_feed_forward_length", ffn) : ffn;
    if (!embd || !layers || !heads || !kv_heads || !head_dim || (!is_moe && !ffn) || (is_moe && (!expert_count || !expert_ffn))) {
        result.state = ValidationState::Invalid;
        add_issue(result, Severity::Error, "architecture metadata", "Cannot validate native Qwen tensor dimensions because required dimensions are missing or invalid");
        return result;
    }
    if (heads > std::numeric_limits<uint64_t>::max() / head_dim || kv_heads > std::numeric_limits<uint64_t>::max() / head_dim) {
        result.state = ValidationState::Invalid;
        add_issue(result, Severity::Error, "attention dimensions", "Head count multiplication overflows tensor dimensions");
        return result;
    }

    const auto* token_embd = find_tensor(by_name, "token_embd.weight");
    const auto* output_norm = find_tensor(by_name, "output_norm.weight");
    const auto* output = find_tensor(by_name, "output.weight");
    if (!token_embd) add_issue(result, Severity::Error, "token_embd.weight", "Required token embedding tensor is missing");
    else if (token_embd->dimensions.size() != 2 || token_embd->dimensions[0] != embd)
        add_issue(result, Severity::Error, "token_embd.weight", "Token embedding tensor dimensions do not match embedding_length", std::to_string(embd) + " x vocabulary");
    if (!output_norm) add_issue(result, Severity::Error, "output_norm.weight", "Required output normalization tensor is missing");
    else if (!shape_is(output_norm, embd)) add_issue(result, Severity::Error, "output_norm.weight", "Output norm dimensions do not match embedding_length", std::to_string(embd));
    if (output && (!token_embd || output->dimensions.size() != 2 || output->dimensions[0] != embd || output->dimensions[1] != token_embd->dimensions[1]))
        add_issue(result, Severity::Error, "output.weight", "Output projection dimensions do not match token embedding dimensions");

    const uint64_t q_dim = heads * head_dim;
    const uint64_t kv_dim = kv_heads * head_dim;
    for (uint64_t layer = 0; layer < layers; ++layer) {
        const auto p = "blk." + std::to_string(layer) + ".";
        const auto require = [&](const std::string& suffix, uint64_t ne0, uint64_t ne1 = 1) {
            const auto name = p + suffix;
            const auto* tensor = find_tensor(by_name, name);
            if (!tensor) add_issue(result, Severity::Error, name, "Required tensor is missing");
            else if (!shape_is(tensor, ne0, ne1))
                add_issue(result, Severity::Error, name, "Tensor shape does not match architecture dimensions",
                    std::to_string(ne0) + " x " + std::to_string(ne1));
        };
        require("attn_norm.weight", embd);
        require("attn_q.weight", embd, q_dim);
        require("attn_k.weight", embd, kv_dim);
        require("attn_v.weight", embd, kv_dim);
        require("attn_output.weight", q_dim, embd);
        require("ffn_norm.weight", embd);
        if (!is_moe) {
            require("ffn_gate.weight", embd, ffn);
            require("ffn_up.weight", embd, ffn);
            require("ffn_down.weight", ffn, embd);
        } else {
            require("ffn_gate_inp.weight", embd, expert_count);
            if (const auto* bias = find_tensor(by_name, p + "ffn_gate_inp.bias")) {
                if (!shape_is(bias, expert_count))
                    add_issue(result, Severity::Error, p + "ffn_gate_inp.bias", "Router bias dimensions do not match expert_count", std::to_string(expert_count));
            }
            const auto* gate_exps = find_tensor(by_name, p + "ffn_gate_exps.weight");
            const auto* up_exps = find_tensor(by_name, p + "ffn_up_exps.weight");
            const auto* down_exps = find_tensor(by_name, p + "ffn_down_exps.weight");
            if (gate_exps && up_exps && down_exps) {
                auto shape3 = [](const TensorDescriptor* t, uint64_t d0, uint64_t d1, uint64_t d2) {
                    return t && t->dimensions.size() == 3 && t->dimensions[0] == d0 && t->dimensions[1] == d1 && t->dimensions[2] == d2;
                };
                if (!shape3(gate_exps, embd, expert_ffn, expert_count))
                    add_issue(result, Severity::Error, p + "ffn_gate_exps.weight", "Expert gate tensor shape mismatch");
                if (!shape3(up_exps, embd, expert_ffn, expert_count))
                    add_issue(result, Severity::Error, p + "ffn_up_exps.weight", "Expert up tensor shape mismatch");
                if (!shape3(down_exps, expert_ffn, embd, expert_count))
                    add_issue(result, Severity::Error, p + "ffn_down_exps.weight", "Expert down tensor shape mismatch");
            } else {
                for (uint64_t e = 0; e < expert_count; ++e) {
                    const std::string es = "." + std::to_string(e) + ".weight";
                    require("ffn_gate" + es, embd, expert_ffn);
                    require("ffn_up" + es, embd, expert_ffn);
                    require("ffn_down" + es, expert_ffn, embd);
                }
            }
            if (const auto* gate_sh = find_tensor(by_name, p + "ffn_gate_shexp.weight")) {
                const uint64_t sh_ffn = read_positive("expert_shared_feed_forward_length",
                    gate_sh->dimensions.size() >= 2 ? gate_sh->dimensions[1] : 0);
                if (!sh_ffn) {
                    add_issue(result, Severity::Error, p + "ffn_gate_shexp.weight", "Shared expert feed_forward_length is missing or invalid");
                } else {
                    require("ffn_gate_shexp.weight", embd, sh_ffn);
                    require("ffn_up_shexp.weight", embd, sh_ffn);
                    require("ffn_down_shexp.weight", sh_ffn, embd);
                    if (const auto* sh_inp = find_tensor(by_name, p + "ffn_gate_inp_shexp.weight")) {
                        if (!shape_is(sh_inp, embd))
                            add_issue(result, Severity::Error, p + "ffn_gate_inp_shexp.weight", "Shared expert router gate dimensions do not match embedding_length");
                    }
                }
            }
        }
        for (const auto* optional : {"attn_q.bias", "attn_k.bias", "attn_v.bias"}) {
            if (const auto* tensor = find_tensor(by_name, p + optional)) {
                const uint64_t expected = optional[5] == 'q' ? q_dim : kv_dim;
                if (!shape_is(tensor, expected)) add_issue(result, Severity::Error, p + optional, "Optional attention bias has incompatible dimensions", std::to_string(expected));
            }
        }
        for (const auto* optional : {"attn_q_norm.weight", "attn_k_norm.weight"}) {
            if (const auto* tensor = find_tensor(by_name, p + optional))
                if (!shape_is(tensor, head_dim)) add_issue(result, Severity::Error, p + optional, "Optional Q/K norm has incompatible head dimension", std::to_string(head_dim));
        }
    }
    return result;
}

} // namespace bhrama::architecture

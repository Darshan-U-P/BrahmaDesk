#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../core/architecture/architecture_extension.hpp"
#include "../core/architecture/model_compatibility.hpp"

#include <cassert>
#include <iostream>
#include <memory>

using namespace bhrama::architecture;

static MetadataMap dense_metadata(const std::string& arch = "qwen2") {
    const std::string p = arch + ".";
    MetadataMap metadata;
    metadata.emplace("general.architecture", arch);
    metadata.emplace(p + "embedding_length", int64_t{16});
    metadata.emplace(p + "block_count", int64_t{1});
    metadata.emplace(p + "feed_forward_length", int64_t{32});
    metadata.emplace(p + "attention.head_count", int64_t{2});
    metadata.emplace(p + "attention.head_count_kv", int64_t{1});
    metadata.emplace(p + "attention.key_length", int64_t{8});
    metadata.emplace(p + "context_length", int64_t{64});
    metadata.emplace(p + "rope.freq_base", 10000.0);
    metadata.emplace(p + "attention.layer_norm_rms_epsilon", 1e-5);
    metadata.emplace("test.unknown_optional", int64_t{17});
    return metadata;
}

static std::vector<TensorDescriptor> dense_tensors() {
    std::vector<TensorDescriptor> tensors;
    const auto add = [&tensors](std::string name, std::vector<uint64_t> dims) {
        tensors.push_back({std::move(name), std::move(dims), 0});
    };
    add("token_embd.weight", {16, 32});
    add("output_norm.weight", {16});
    add("output.weight", {16, 32});
    add("blk.0.attn_norm.weight", {16});
    add("blk.0.attn_q.weight", {16, 16});
    add("blk.0.attn_k.weight", {16, 8});
    add("blk.0.attn_v.weight", {16, 8});
    add("blk.0.attn_output.weight", {16, 16});
    add("blk.0.ffn_norm.weight", {16});
    add("blk.0.ffn_gate.weight", {16, 32});
    add("blk.0.ffn_up.weight", {16, 32});
    add("blk.0.ffn_down.weight", {32, 16});
    return tensors;
}

class CustomArchitectureExtension final : public IArchitectureExtension {
public:
    CustomArchitectureExtension() {
        descriptor_.architecture = ModelArchitecture::Custom;
        descriptor_.canonical_name = "customx";
        descriptor_.metadata_names = {"customx"};
        descriptor_.family = ArchitectureFamily::DenseDecoder;
        descriptor_.native_status = NativeSupportStatus::Unsupported;
        descriptor_.validation_evidence = {"test extension"};
    }
    const ArchitectureDescriptor& descriptor() const noexcept override { return descriptor_; }
    ValidationResult validate_metadata(const MetadataMap&) const override {
        return {ValidationState::Valid, {}};
    }
    ValidationResult validate_tensors(const MetadataMap&, const std::vector<TensorDescriptor>&) const override {
        return {ValidationState::NotImplemented, {{Severity::Warning, "tensors", "extension has no tensor rules", {}, {}}}};
    }
private:
    ArchitectureDescriptor descriptor_;
};

int main() {
    const auto& registry = ArchitectureRegistry::instance();
    assert(registry.frozen());
    assert(registry.descriptors().size() >= 20);
    assert(ArchitectureRegistry::validate_descriptor_set(registry.descriptors()).empty());

    auto invalid_descriptors = registry.descriptors();
    invalid_descriptors.push_back(invalid_descriptors.front());
    assert(!ArchitectureRegistry::validate_descriptor_set(invalid_descriptors).empty());
    auto invalid_descriptor = ArchitectureDescriptor{};
    assert(!ArchitectureRegistry::validate_descriptor_set({invalid_descriptor}).empty());

    assert(ArchitectureRegistry::normalize_identifier("Qwen-3_MoE") == "qwen3moe");
    assert(registry.find_identifier("Qwen2.5")->architecture == ModelArchitecture::Qwen2);
    assert(registry.find_identifier("gpt_oss")->architecture == ModelArchitecture::GPTOSS);

    const std::vector<std::pair<std::string, ModelArchitecture>> expected = {
        {"qwen2", ModelArchitecture::Qwen2}, {"qwen2moe", ModelArchitecture::Qwen2Moe}, {"qwen3", ModelArchitecture::Qwen3},
        {"qwen3moe", ModelArchitecture::Qwen3Moe}, {"mixtral", ModelArchitecture::Mixtral},
        {"deepseek2", ModelArchitecture::DeepSeekV2}, {"deepseek3", ModelArchitecture::DeepSeekV3},
        {"gemma", ModelArchitecture::Gemma}, {"gemma2", ModelArchitecture::Gemma2},
        {"gemma3", ModelArchitecture::Gemma3}, {"gpt-oss", ModelArchitecture::GPTOSS},
        {"mamba", ModelArchitecture::Mamba}, {"rwkv6", ModelArchitecture::RWKV},
        {"bert", ModelArchitecture::Bert}, {"t5", ModelArchitecture::T5},
        {"llava", ModelArchitecture::Llava}, {"qwen2vl", ModelArchitecture::Qwen2VL},
        {"qwen3vl", ModelArchitecture::Qwen3VL}
    };
    for (const auto& [identifier, architecture] : expected) {
        MetadataMap metadata{{"general.architecture", identifier}};
        const auto detection = ArchitectureDetector().detect(metadata);
        assert(detection.recognized && detection.architecture == architecture);
        assert(detection.original_identifier == identifier);
    }

    MetadataMap unknown{{"general.architecture", "future_arch_v9"}};
    auto unknown_detection = ArchitectureDetector().detect(unknown);
    assert(!unknown_detection.recognized && unknown_detection.architecture == ModelArchitecture::Unknown);
    assert(!unknown_detection.warnings.empty() && unknown_detection.warnings.front().find("future_arch_v9") != std::string::npos);
    auto missing_detection = ArchitectureDetector().detect({});
    assert(!missing_detection.errors.empty());

    auto conflicting = dense_metadata();
    conflicting.emplace("qwen3.block_count", int64_t{4});
    const auto conflict_result = ArchitectureDetector().detect(conflicting);
    assert(!conflict_result.errors.empty());
    const std::vector<MetadataConflict> duplicate_arch{{"general.architecture", "qwen2", "gemma2"}};
    assert(!ArchitectureDetector().detect(dense_metadata(), duplicate_arch).errors.empty());

    auto metadata = dense_metadata();
    auto detection = ArchitectureDetector().detect(metadata);
    assert(validate_metadata(detection, metadata).state == ValidationState::Valid);
    metadata.erase("qwen2.feed_forward_length");
    assert(validate_metadata(detection, metadata).state == ValidationState::Invalid);
    metadata = dense_metadata();
    metadata.erase("qwen2.attention.key_length"); // Exercise implicit head width.
    metadata["qwen2.attention.head_count"] = int64_t{3};
    assert(validate_metadata(detection, metadata).state == ValidationState::Invalid);

    MetadataMap moe{{"general.architecture", std::string("qwen3moe")},
        {"qwen3moe.embedding_length", int64_t{16}}, {"qwen3moe.block_count", int64_t{2}},
        {"qwen3moe.attention.head_count", int64_t{2}}, {"qwen3moe.expert_count", int64_t{4}},
        {"qwen3moe.expert_used_count", int64_t{5}}};
    assert(validate_metadata(ArchitectureDetector().detect(moe), moe).state == ValidationState::Invalid);

    auto tensor_validation = validate_tensors(detection, dense_metadata(), dense_tensors());
    assert(tensor_validation.state == ValidationState::Valid);
    auto wrong_tensors = dense_tensors();
    wrong_tensors[4].dimensions = {15, 16};
    assert(validate_tensors(detection, dense_metadata(), wrong_tensors).state == ValidationState::Invalid);
    auto unknown_tensors = validate_tensors(ArchitectureDetector().detect(unknown), unknown, {});
    assert(unknown_tensors.state == ValidationState::NotImplemented);

    const auto& operators = OperatorRegistry::instance();
    assert(operators.status(Operator::QuantizedMatmul, ComputeBackend::CPU) == CapabilityStatus::Tested);
    assert(operators.status(Operator::SparseKvSelection, ComputeBackend::CPU) == CapabilityStatus::Experimental);
    assert(operators.status(Operator::Mla, ComputeBackend::CPU) == CapabilityStatus::Unavailable);
#ifdef BHRAMA_TEST_HAS_CUDA
    assert(operators.status(Operator::RmsNorm, ComputeBackend::CUDA) == CapabilityStatus::Tested);
#else
    assert(operators.status(Operator::RmsNorm, ComputeBackend::CUDA) == CapabilityStatus::Unavailable);
#endif

    auto qwen2_report = make_compatibility_report("qwen2.gguf", dense_metadata(), dense_tensors());
    assert(qwen2_report.native_status == NativeSupportStatus::NativeValidated);
    assert(qwen2_report.native_available);
    assert(qwen2_report.selected_route == ExecutionRoute::Native);
    choose_execution_route(qwen2_report, ExecutionMode::Native);
    assert(qwen2_report.selected_route == ExecutionRoute::Native);

    auto qwen3_metadata = dense_metadata("qwen3");
    auto qwen3_report = make_compatibility_report("qwen3.gguf", qwen3_metadata, dense_tensors());
    assert(qwen3_report.native_status == NativeSupportStatus::NativePartial);
    assert(!qwen3_report.native_available);
    assert(qwen3_report.selected_route == ExecutionRoute::None);
    choose_execution_route(qwen3_report, ExecutionMode::Native);
    assert(qwen3_report.selected_route == ExecutionRoute::None);
    assert(qwen3_report.route_reason.find("partial") != std::string::npos);

    auto mixtral_metadata = dense_metadata("mixtral");
    mixtral_metadata["mixtral.expert_count"] = int64_t{8};
    mixtral_metadata["mixtral.expert_used_count"] = int64_t{2};
    auto mixtral_report = make_compatibility_report("mixtral.gguf", mixtral_metadata, {});
    assert(mixtral_report.native_status == NativeSupportStatus::Unsupported);
    assert(mixtral_report.selected_route == ExecutionRoute::None);
    choose_execution_route(mixtral_report, ExecutionMode::Automatic);
    assert(mixtral_report.selected_route == ExecutionRoute::None);

    MetadataMap incomplete_mamba{{"general.architecture", std::string("mamba")}};
    auto mamba_report = make_compatibility_report("mamba.gguf", incomplete_mamba, {});
    assert(mamba_report.metadata_validation.state == ValidationState::Invalid);
    assert(mamba_report.selected_route == ExecutionRoute::None);

    auto unknown_report = make_compatibility_report("future.gguf", unknown, {});
    assert(unknown_report.selected_route == ExecutionRoute::None);
    choose_execution_route(unknown_report, ExecutionMode::Native);
    assert(unknown_report.selected_route == ExecutionRoute::None);

    for (auto rejected : {make_compatibility_report("invalid", metadata, dense_tensors()),
                          make_compatibility_report("invalid", dense_metadata(), wrong_tensors),
                          qwen3_report, mixtral_report, unknown_report}) {
        for (auto mode : {ExecutionMode::Automatic, ExecutionMode::Native}) {
            choose_execution_route(rejected, mode);
            assert(!rejected.native_available && rejected.selected_route == ExecutionRoute::None);
            assert(rejected.route_reason.find("delegation is disabled") != std::string::npos);
        }
    }

    ArchitectureRegistry extension_registry;
    std::string extension_error;
    auto custom_extension = std::make_shared<CustomArchitectureExtension>();
    assert(extension_registry.register_extension(custom_extension, extension_error));
    auto custom_detection = ArchitectureDetector(extension_registry).detect({{"general.architecture", std::string("customx")}});
    assert(custom_detection.recognized && custom_detection.architecture == ModelArchitecture::Custom);
    assert(validate_metadata(custom_detection, {}, extension_registry).state == ValidationState::Valid);
    extension_registry.freeze();
    assert(!extension_registry.register_extension(custom_extension, extension_error));

    const auto manifest = compatibility_manifest_json();
    assert(manifest.find("\"native_status\": \"NativeValidated\"") != std::string::npos);
    assert(manifest.find("\"provider_support\"") == std::string::npos);
    const auto text_report = render_compatibility_report(qwen2_report);
    assert(text_report.find("Native execution: AVAILABLE") != std::string::npos);

    std::cout << "[PASS] test_architecture_framework\n";
    return 0;
}

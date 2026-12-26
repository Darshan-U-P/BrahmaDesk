#include "architecture_registry.hpp"
#include "architecture_extension.hpp"

#include <algorithm>
#include <cctype>
#include <unordered_set>

namespace bhrama::architecture {
namespace {

ArchitectureDescriptor make_descriptor(
    ModelArchitecture architecture,
    std::string canonical,
    std::vector<std::string> names,
    ArchitectureFamily family,
    AttentionType attention,
    FeedForwardType feed_forward,
    NativeSupportStatus native_status,
    std::vector<Operator> operators = {}) {
    ArchitectureDescriptor d;
    d.architecture = architecture;
    d.canonical_name = std::move(canonical);
    d.metadata_names = std::move(names);
    d.family = family;
    d.attention = attention;
    d.feed_forward = feed_forward;
    d.native_status = native_status;
    d.required_operators = std::move(operators);
    return d;
}

const std::vector<Operator> dense_decoder_ops = {
    Operator::Embedding, Operator::QuantizedMatmul, Operator::Gemv, Operator::RmsNorm,
    Operator::Rope, Operator::GroupedQueryAttention, Operator::KvCache,
    Operator::Logits, Operator::Sampling
};

std::string normalized(std::string_view identifier) {
    std::string out;
    out.reserve(identifier.size());
    for (unsigned char c : identifier) {
        if (std::isalnum(c)) out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

} // namespace

ArchitectureRegistry::ArchitectureRegistry() {
    auto qwen2 = make_descriptor(ModelArchitecture::Qwen2, "qwen2", {"qwen2", "qwen2.5"},
        ArchitectureFamily::DenseDecoder, AttentionType::GroupedQuery, FeedForwardType::DenseSwiGLU,
        NativeSupportStatus::NativeValidated, dense_decoder_ops);
    qwen2.required_metadata = {"embedding_length", "block_count", "feed_forward_length", "attention.head_count"};
    qwen2.optional_metadata = {"attention.head_count_kv", "attention.key_length", "context_length",
        "feed_forward_length", "rope.freq_base", "rope.dimension_count", "attention.layer_norm_rms_epsilon"};
    qwen2.required_tensor_groups = {"token embedding and output norm", "dense attention projections per block",
        "dense SwiGLU feed-forward projections per block"};
    qwen2.supports_decoder = true;
    qwen2.uses_neox_rope = true;
    qwen2.chat_template = "chatml";
    qwen2.supported_variants = {"Qwen2 dense", "Qwen2.5 dense"};
    qwen2.known_limitations = {"Single-file GGUF only", "Standard dense Q/K/V projection layout only",
        "No sliding-window or scaled-RoPE variant in the native loader", "Tokenizer chat template support is limited"};
    qwen2.validation_evidence = {"Real Qwen2.5-3B-Instruct Q4_K_M CPU/CUDA inference benchmarks archived under benchmarks/step11_runs and benchmarks/step12_runs",
        "Phase 12 exact-attention numerical control on the real Qwen2.5 checkpoint"};
    qwen2.tested_checkpoints = {"Qwen2.5-3B-Instruct-Q4_K_M.gguf (previously measured project checkpoint; not loaded in Phase 13)"};
    qwen2.last_validation_version = "BhramaEngine v0.3.1 / Phase 12 baseline";

    auto qwen2moe = make_descriptor(ModelArchitecture::Qwen2Moe, "qwen2moe", {"qwen2moe", "qwen2_moe"},
        ArchitectureFamily::MixtureOfExperts, AttentionType::GroupedQuery, FeedForwardType::MixtureOfExperts,
        NativeSupportStatus::NativeValidated,
        {Operator::Embedding, Operator::RmsNorm, Operator::Rope, Operator::GroupedQueryAttention,
         Operator::TopKRouting, Operator::ExpertDispatch, Operator::ExpertAggregation, Operator::KvCache,
         Operator::Logits, Operator::Sampling});
    qwen2moe.required_metadata = {"embedding_length", "block_count", "attention.head_count", "expert_count", "expert_used_count"};
    qwen2moe.optional_metadata = {"expert_feed_forward_length", "expert_shared_feed_forward_length"};
    qwen2moe.supports_moe = true;
    qwen2moe.supports_decoder = true;
    qwen2moe.uses_neox_rope = true;
    qwen2moe.chat_template = "chatml";
    qwen2moe.validation_evidence = {"BhramaEngine.cpp native MoE router, dispatch, and CPU expert execution"};
    qwen2moe.known_limitations = {"MoE expert routing and execution run on CPU"};
    qwen2moe.last_validation_version = "BhramaEngine v0.3.1 / MoE wired";

    auto qwen3 = make_descriptor(ModelArchitecture::Qwen3, "qwen3", {"qwen3"},
        ArchitectureFamily::DenseDecoder, AttentionType::GroupedQuery, FeedForwardType::DenseSwiGLU,
        NativeSupportStatus::NativePartial, dense_decoder_ops);
    qwen3.required_metadata = {"embedding_length", "block_count", "feed_forward_length", "attention.head_count"};
    qwen3.optional_metadata = qwen2.optional_metadata;
    qwen3.required_tensor_groups = qwen2.required_tensor_groups;
    qwen3.supports_decoder = true;
    qwen3.uses_neox_rope = true;
    qwen3.chat_template = "chatml";
    qwen3.supported_variants = {"Qwen3 dense, matching the engine's standard projection layout"};
    qwen3.known_limitations = {"A real Qwen3-0.6B checkpoint completed a native generation smoke, but its greedy output differed from the reference on the same prompt; numerical parity is not established",
        "Single-file dense GGUF only", "Qwen3 MoE is a separate unsupported architecture", "Tokenizer chat template support is limited"};
    qwen3.validation_evidence = {"Synthetic Qwen3 fixture comparisons exist", "Real Qwen3-0.6B-Q4_K_M CPU generation smoke completed; output differed from the reference checkpoint run for a fixed greedy prompt, so status remains NativePartial"};
    qwen3.tested_checkpoints = {"lmstudio-community/Qwen3-0.6B-GGUF / Qwen3-0.6B-Q4_K_M.gguf (downloaded to D:\\model; 20-token CPU smoke)"};
    qwen3.last_validation_version = "BhramaEngine v0.3.1 / Phase 13";

    auto qwen3moe = make_descriptor(ModelArchitecture::Qwen3Moe, "qwen3moe", {"qwen3moe", "qwen3_moe"},
        ArchitectureFamily::MixtureOfExperts, AttentionType::GroupedQuery, FeedForwardType::MixtureOfExperts,
        NativeSupportStatus::NativeValidated,
        {Operator::Embedding, Operator::RmsNorm, Operator::Rope, Operator::GroupedQueryAttention,
         Operator::TopKRouting, Operator::ExpertDispatch, Operator::ExpertAggregation, Operator::KvCache,
         Operator::Logits, Operator::Sampling});
    qwen3moe.required_metadata = {"embedding_length", "block_count", "attention.head_count", "expert_count", "expert_used_count"};
    qwen3moe.optional_metadata = {"expert_feed_forward_length", "expert_shared_count", "expert_shared_feed_forward_length"};
    qwen3moe.supports_moe = true;
    qwen3moe.supports_decoder = true;
    qwen3moe.uses_neox_rope = true;
    qwen3moe.chat_template = "chatml";
    qwen3moe.validation_evidence = {"BhramaEngine.cpp native MoE router, dispatch, and CPU expert execution"};
    qwen3moe.known_limitations = {"MoE expert routing and execution run on CPU"};
    qwen3moe.last_validation_version = "BhramaEngine v0.3.1 / MoE wired";

    auto mixtral = make_descriptor(ModelArchitecture::Mixtral, "mixtral", {"mixtral"},
        ArchitectureFamily::MixtureOfExperts, AttentionType::GroupedQuery, FeedForwardType::MixtureOfExperts,
        NativeSupportStatus::Unsupported,
        {Operator::Embedding, Operator::RmsNorm, Operator::Rope, Operator::GroupedQueryAttention,
         Operator::TopKRouting, Operator::ExpertDispatch, Operator::ExpertAggregation, Operator::KvCache,
         Operator::Logits, Operator::Sampling});
    mixtral.required_metadata = {"embedding_length", "block_count", "attention.head_count", "expert_count", "expert_used_count"};
    mixtral.optional_metadata = {"expert_feed_forward_length"};
    mixtral.supports_moe = true;
    mixtral.supports_decoder = true;
    mixtral.known_limitations = {"CPU routing and grouping are isolated. Missing expert aggregation"};

    auto deepseek2 = make_descriptor(ModelArchitecture::DeepSeekV2, "deepseek2", {"deepseek2", "deepseekv2", "deepseek_v2"},
        ArchitectureFamily::LatentAttention, AttentionType::MultiHeadLatent, FeedForwardType::MixtureOfExperts,
        NativeSupportStatus::Unsupported,
        {Operator::Embedding, Operator::RmsNorm, Operator::Mla, Operator::TopKRouting, Operator::ExpertDispatch,
         Operator::ExpertAggregation, Operator::KvCache, Operator::Logits, Operator::Sampling});
    deepseek2.required_metadata = {"embedding_length", "block_count", "attention.head_count", "attention.kv_lora_rank",
        "expert_count", "expert_used_count"};
    deepseek2.optional_metadata = {"attention.q_lora_rank", "attention.key_length", "attention.value_length",
        "attention.qk_rope_head_dim", "attention.v_head_dim"};
    deepseek2.supports_moe = true;
    deepseek2.supports_mla = true;
    deepseek2.supports_decoder = true;
    deepseek2.supported_variants = {"DeepSeek V2-family GGUF architecture identifier"};
    deepseek2.known_limitations = {"The GGUF identifier deepseek2 may be used by more than one DeepSeek generation; model version is not inferred from it",
        "No native MLA, latent KV, or expert execution", "Tensor layout is not validated by BhramaEngine"};

    auto deepseek3 = make_descriptor(ModelArchitecture::DeepSeekV3, "deepseek3", {"deepseek3", "deepseekv3", "deepseek_v3"},
        ArchitectureFamily::LatentAttention, AttentionType::MultiHeadLatent, FeedForwardType::MixtureOfExperts,
        NativeSupportStatus::Unsupported, deepseek2.required_operators);
    deepseek3.required_metadata = {"embedding_length", "block_count", "attention.head_count", "attention.kv_lora_rank",
        "expert_count", "expert_used_count"};
    deepseek3.optional_metadata = {"attention.q_lora_rank"};
    deepseek3.supports_moe = true;
    deepseek3.supports_mla = true;
    deepseek3.supports_decoder = true;
    deepseek3.supported_variants = {"DeepSeek V3 GGUF only when its metadata uses a distinct deepseek3 identifier"};
    deepseek3.known_limitations = {"Some DeepSeek V3 GGUF files identify as deepseek2 and cannot be distinguished by architecture metadata alone",
        "No native MLA or expert execution"};

    auto gemma = make_descriptor(ModelArchitecture::Gemma, "gemma", {"gemma"},
        ArchitectureFamily::DenseDecoder, AttentionType::GroupedQuery, FeedForwardType::DenseSwiGLU,
        NativeSupportStatus::Unsupported, dense_decoder_ops);
    gemma.supports_decoder = true;
    gemma.required_metadata = {"embedding_length", "block_count", "attention.head_count"};
    gemma.known_limitations = {"No native Gemma tensor mapping, normalization, or runtime"};

    auto gemma2 = make_descriptor(ModelArchitecture::Gemma2, "gemma2", {"gemma2"},
        ArchitectureFamily::DenseDecoder, AttentionType::GroupedQuery, FeedForwardType::DenseSwiGLU,
        NativeSupportStatus::Unsupported, dense_decoder_ops);
    gemma2.supports_decoder = true;
    gemma2.supports_sliding_window = true;
    gemma2.required_metadata = {"embedding_length", "block_count", "attention.head_count"};
    gemma2.optional_metadata = {"attention.sliding_window"};
    gemma2.known_limitations = {"No native Gemma2 tensor mapping or alternating local/global attention"};

    auto gemma3 = make_descriptor(ModelArchitecture::Gemma3, "gemma3", {"gemma3"},
        ArchitectureFamily::Multimodal, AttentionType::GroupedQuery, FeedForwardType::DenseSwiGLU,
        NativeSupportStatus::Unsupported, dense_decoder_ops);
    gemma3.supports_decoder = true;
    gemma3.supports_multimodal = true;
    gemma3.supports_sliding_window = true;
    gemma3.required_metadata = {"embedding_length", "block_count", "attention.head_count"};
    gemma3.known_limitations = {"No native Gemma3 runtime or vision tower"};

    auto gptoss = make_descriptor(ModelArchitecture::GPTOSS, "gpt-oss", {"gpt-oss", "gptoss"},
        ArchitectureFamily::MixtureOfExperts, AttentionType::GroupedQuery, FeedForwardType::MixtureOfExperts,
        NativeSupportStatus::Unsupported,
        {Operator::Embedding, Operator::RmsNorm, Operator::GroupedQueryAttention, Operator::TopKRouting,
         Operator::ExpertDispatch, Operator::ExpertAggregation, Operator::KvCache, Operator::Logits, Operator::Sampling});
    gptoss.supports_moe = true;
    gptoss.supports_decoder = true;
    gptoss.required_metadata = {"embedding_length", "block_count", "attention.head_count", "expert_count", "expert_used_count"};
    gptoss.known_limitations = {"No native GPT-OSS attention or MoE implementation"};

    auto mamba = make_descriptor(ModelArchitecture::Mamba, "mamba", {"mamba", "mamba2"},
        ArchitectureFamily::Recurrent, AttentionType::Recurrent, FeedForwardType::Recurrent,
        NativeSupportStatus::Unsupported,
        {Operator::Embedding, Operator::StateSpace, Operator::RecurrentState, Operator::Logits, Operator::Sampling});
    mamba.required_metadata = {"embedding_length", "block_count", "ssm.conv_kernel", "ssm.inner_size", "ssm.state_size", "ssm.time_step_rank"};
    mamba.optional_metadata = {"context_length", "attention.layer_norm_rms_epsilon"};
    mamba.supports_decoder = true;
    mamba.supports_recurrent_state = true;
    mamba.known_limitations = {"No native state-space kernels or recurrent state manager"};

    auto rwkv = make_descriptor(ModelArchitecture::RWKV, "rwkv6", {"rwkv", "rwkv6", "rwkv6qwen2", "rwkv7"},
        ArchitectureFamily::Recurrent, AttentionType::Recurrent, FeedForwardType::Recurrent,
        NativeSupportStatus::Unsupported,
        {Operator::Embedding, Operator::RecurrentState, Operator::Logits, Operator::Sampling});
    rwkv.required_metadata = {"embedding_length", "block_count"};
    rwkv.supports_decoder = true;
    rwkv.supports_recurrent_state = true;
    rwkv.known_limitations = {"No native RWKV time-mix, channel-mix, or recurrent state implementation"};

    auto bert = make_descriptor(ModelArchitecture::Bert, "bert", {"bert"}, ArchitectureFamily::Encoder,
        AttentionType::Bidirectional, FeedForwardType::Encoder, NativeSupportStatus::Unsupported,
        {Operator::Embedding, Operator::LayerNorm, Operator::BidirectionalAttention, Operator::Logits});
    bert.required_metadata = {"embedding_length", "block_count", "attention.head_count"};
    bert.supports_encoder = true;
    bert.known_limitations = {"No native bidirectional encoder or embedding/reranking head"};

    auto t5 = make_descriptor(ModelArchitecture::T5, "t5", {"t5", "t5encoder", "t5decoder"},
        ArchitectureFamily::EncoderDecoder, AttentionType::Cross, FeedForwardType::EncoderDecoder,
        NativeSupportStatus::Unsupported,
        {Operator::Embedding, Operator::LayerNorm, Operator::StandardAttention, Operator::CrossAttention, Operator::Logits});
    t5.supports_encoder = true;
    t5.supports_decoder = true;
    t5.supports_cross_attention = true;
    t5.known_limitations = {"No native encoder-decoder stack or cross-attention"};

    auto llava = make_descriptor(ModelArchitecture::Llava, "llava", {"llava"}, ArchitectureFamily::Multimodal,
        AttentionType::Causal, FeedForwardType::DenseSwiGLU, NativeSupportStatus::Unsupported,
        {Operator::Embedding, Operator::StandardAttention, Operator::VisionPatchEmbedding, Operator::Logits});
    llava.supports_decoder = true;
    llava.supports_multimodal = true;
    llava.known_limitations = {"No native vision encoder, projector, or multimodal runtime"};

    auto qwen2vl = make_descriptor(ModelArchitecture::Qwen2VL, "qwen2vl", {"qwen2vl", "qwen2_vl"},
        ArchitectureFamily::Multimodal, AttentionType::GroupedQuery, FeedForwardType::DenseSwiGLU,
        NativeSupportStatus::Unsupported,
        {Operator::Embedding, Operator::RmsNorm, Operator::GroupedQueryAttention, Operator::VisionPatchEmbedding, Operator::Logits});
    qwen2vl.supports_decoder = true;
    qwen2vl.supports_multimodal = true;
    qwen2vl.required_metadata = {"embedding_length", "block_count", "attention.head_count"};
    qwen2vl.known_limitations = {"No native vision tower, visual token layout, or multimodal attention"};

    auto qwen3vl = make_descriptor(ModelArchitecture::Qwen3VL, "qwen3vl", {"qwen3vl", "qwen3_vl"},
        ArchitectureFamily::Multimodal, AttentionType::GroupedQuery, FeedForwardType::DenseSwiGLU,
        NativeSupportStatus::Unsupported,
        {Operator::Embedding, Operator::RmsNorm, Operator::GroupedQueryAttention, Operator::VisionPatchEmbedding, Operator::Logits});
    qwen3vl.supports_decoder = true;
    qwen3vl.supports_multimodal = true;
    qwen3vl.required_metadata = {"embedding_length", "block_count", "attention.head_count"};
    qwen3vl.known_limitations = {"No native vision tower or multimodal runtime"};

    auto llama = make_descriptor(ModelArchitecture::Llama, "llama", {"llama"},
        ArchitectureFamily::DenseDecoder, AttentionType::GroupedQuery, FeedForwardType::DenseSwiGLU,
        NativeSupportStatus::Unsupported, dense_decoder_ops);
    llama.required_metadata = {"embedding_length", "block_count", "attention.head_count"};
    llama.supports_decoder = true;
    llama.known_limitations = {"The native loader's tensor and tokenizer paths are not validated for Llama"};

    auto mistral = make_descriptor(ModelArchitecture::Mistral, "mistral", {"mistral"},
        ArchitectureFamily::DenseDecoder, AttentionType::GroupedQuery, FeedForwardType::DenseSwiGLU,
        NativeSupportStatus::Unsupported, dense_decoder_ops);
    mistral.required_metadata = {"embedding_length", "block_count", "attention.head_count"};
    mistral.supports_decoder = true;
    mistral.supports_sliding_window = true;
    mistral.known_limitations = {"No native Mistral tensor mapping or sliding-window attention"};

    descriptors_ = {std::move(qwen2), std::move(qwen2moe), std::move(qwen3), std::move(qwen3moe), std::move(mixtral),
        std::move(deepseek2), std::move(deepseek3), std::move(gemma), std::move(gemma2), std::move(gemma3),
        std::move(gptoss), std::move(mamba), std::move(rwkv), std::move(bert), std::move(t5), std::move(llava),
        std::move(qwen2vl), std::move(qwen3vl), std::move(llama), std::move(mistral)};
}

const ArchitectureRegistry& ArchitectureRegistry::instance() {
    static const ArchitectureRegistry registry = [] {
        ArchitectureRegistry value;
        value.freeze();
        return value;
    }();
    return registry;
}

std::string ArchitectureRegistry::normalize_identifier(std::string_view identifier) {
    return normalized(identifier);
}

const ArchitectureDescriptor* ArchitectureRegistry::find(ModelArchitecture architecture) const noexcept {
    for (const auto& descriptor : descriptors_) {
        if (descriptor.architecture == architecture) return &descriptor;
    }
    return nullptr;
}

const IArchitectureExtension* ArchitectureRegistry::extension(ModelArchitecture architecture) const noexcept {
    for (const auto& extension : extensions_)
        if (extension && extension->descriptor().architecture == architecture) return extension.get();
    return nullptr;
}

bool ArchitectureRegistry::register_extension(std::shared_ptr<const IArchitectureExtension> extension, std::string& error) {
    if (frozen_) { error = "architecture registry is frozen"; return false; }
    if (!extension) { error = "extension is null"; return false; }
    auto candidate = descriptors_;
    candidate.push_back(extension->descriptor());
    const auto errors = validate_descriptor_set(candidate);
    if (!errors.empty()) { error = errors.front(); return false; }
    descriptors_.push_back(extension->descriptor());
    extensions_.push_back(std::move(extension));
    return true;
}

const ArchitectureDescriptor* ArchitectureRegistry::find_identifier(std::string_view identifier) const noexcept {
    const auto key = normalized(identifier);
    if (key.empty()) return nullptr;
    for (const auto& descriptor : descriptors_) {
        if (normalized(descriptor.canonical_name) == key) return &descriptor;
        for (const auto& name : descriptor.metadata_names) {
            if (normalized(name) == key) return &descriptor;
        }
    }
    return nullptr;
}

std::vector<std::string> ArchitectureRegistry::validate_descriptor_set(
    const std::vector<ArchitectureDescriptor>& descriptors) {
    std::vector<std::string> errors;
    std::unordered_set<int> architectures;
    std::unordered_set<std::string> identifiers;
    for (const auto& d : descriptors) {
        if (d.architecture == ModelArchitecture::Unknown) errors.emplace_back("descriptor uses Unknown architecture");
        if (d.canonical_name.empty()) errors.emplace_back("descriptor has an empty canonical identifier");
        if (d.family == ArchitectureFamily::Unknown) errors.emplace_back(d.canonical_name + ": family is Unknown");
        if (!architectures.insert(static_cast<int>(d.architecture)).second)
            errors.emplace_back(d.canonical_name + ": duplicate architecture registration");
        std::unordered_set<std::string> local_names;
        std::vector<std::string> names = d.metadata_names;
        names.push_back(d.canonical_name);
        for (const auto& name : names) {
            const auto key = normalized(name);
            if (key.empty()) errors.emplace_back(d.canonical_name + ": empty metadata identifier");
            else if (!local_names.insert(key).second) continue;
            else if (!identifiers.insert(key).second) errors.emplace_back(d.canonical_name + ": duplicate identifier " + name);
        }
        if (d.native_status == NativeSupportStatus::NativeValidated && d.validation_evidence.empty())
            errors.emplace_back(d.canonical_name + ": NativeValidated descriptor has no evidence");
        if (d.native_status == NativeSupportStatus::NativeValidated && d.required_operators.empty())
            errors.emplace_back(d.canonical_name + ": NativeValidated descriptor has no execution requirements");
    }
    return errors;
}

const char* to_string(ModelArchitecture v) noexcept {
    switch (v) {
        case ModelArchitecture::Qwen2: return "Qwen2"; case ModelArchitecture::Qwen2Moe: return "Qwen2 MoE"; case ModelArchitecture::Qwen3: return "Qwen3";
        case ModelArchitecture::Qwen3Moe: return "Qwen3 MoE"; case ModelArchitecture::Mixtral: return "Mixtral";
        case ModelArchitecture::DeepSeekV2: return "DeepSeek V2/V3 family (deepseek2)";
        case ModelArchitecture::DeepSeekV3: return "DeepSeek V3"; case ModelArchitecture::Gemma: return "Gemma";
        case ModelArchitecture::Gemma2: return "Gemma 2"; case ModelArchitecture::Gemma3: return "Gemma 3";
        case ModelArchitecture::GPTOSS: return "GPT-OSS"; case ModelArchitecture::Mamba: return "Mamba";
        case ModelArchitecture::RWKV: return "RWKV"; case ModelArchitecture::Bert: return "BERT";
        case ModelArchitecture::T5: return "T5"; case ModelArchitecture::Llava: return "LLaVA";
        case ModelArchitecture::Qwen2VL: return "Qwen2-VL"; case ModelArchitecture::Qwen3VL: return "Qwen3-VL";
        case ModelArchitecture::Llama: return "Llama"; case ModelArchitecture::Mistral: return "Mistral";
        case ModelArchitecture::Custom: return "Custom"; default: return "Unknown";
    }
}

const char* to_string(ArchitectureFamily v) noexcept {
    switch (v) {
        case ArchitectureFamily::DenseDecoder: return "dense_decoder";
        case ArchitectureFamily::MixtureOfExperts: return "mixture_of_experts";
        case ArchitectureFamily::LatentAttention: return "latent_attention";
        case ArchitectureFamily::Recurrent: return "recurrent";
        case ArchitectureFamily::Encoder: return "encoder";
        case ArchitectureFamily::EncoderDecoder: return "encoder_decoder";
        case ArchitectureFamily::Multimodal: return "multimodal";
        default: return "unknown";
    }
}

const char* to_string(NativeSupportStatus v) noexcept {
    switch (v) {
        case NativeSupportStatus::NativePartial: return "NativePartial";
        case NativeSupportStatus::NativeValidated: return "NativeValidated";
        default: return "Unsupported";
    }
}

const char* to_string(ComputeBackend v) noexcept {
    switch (v) { case ComputeBackend::CUDA: return "CUDA"; default: return "CPU"; }
}

const char* to_string(CapabilityStatus v) noexcept {
    switch (v) {
        case CapabilityStatus::Implemented: return "implemented";
        case CapabilityStatus::Tested: return "tested";
        case CapabilityStatus::Experimental: return "experimental";
        default: return "unavailable";
    }
}

const char* to_string(Operator v) noexcept {
    switch (v) {
        case Operator::Embedding: return "embedding"; case Operator::QuantizedMatmul: return "quantized_matmul";
        case Operator::Gemv: return "gemv"; case Operator::RmsNorm: return "rms_norm";
        case Operator::LayerNorm: return "layer_norm"; case Operator::Softmax: return "softmax";
        case Operator::Rope: return "rope"; case Operator::StandardAttention: return "standard_attention";
        case Operator::GroupedQueryAttention: return "grouped_query_attention"; case Operator::BidirectionalAttention: return "bidirectional_attention";
        case Operator::Mla: return "mla";
        case Operator::SlidingWindowAttention: return "sliding_window_attention"; case Operator::CrossAttention: return "cross_attention";
        case Operator::TopKRouting: return "top_k_routing"; case Operator::ExpertDispatch: return "expert_dispatch";
        case Operator::ExpertAggregation: return "expert_aggregation"; case Operator::StateSpace: return "state_space";
        case Operator::RecurrentState: return "recurrent_state"; case Operator::Convolution: return "convolution";
        case Operator::KvCache: return "kv_cache"; case Operator::SparseKvSelection: return "sparse_kv_selection"; case Operator::Logits: return "logits";
        case Operator::Sampling: return "sampling"; case Operator::VisionPatchEmbedding: return "vision_patch_embedding";
        case Operator::AudioFeatures: return "audio_features";
        default: return "unknown";
    }
}

const char* to_string(Severity v) noexcept {
    switch (v) { case Severity::Info: return "info"; case Severity::Warning: return "warning"; default: return "error"; }
}

} // namespace bhrama::architecture

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace bhrama::architecture {

enum class ModelArchitecture {
    Unknown,
    Qwen2,
    Qwen2Moe,
    Qwen3,
    Qwen3Moe,
    Mixtral,
    DeepSeekV2,
    DeepSeekV3,
    Gemma,
    Gemma2,
    Gemma3,
    GPTOSS,
    Mamba,
    RWKV,
    Bert,
    T5,
    Llava,
    Qwen2VL,
    Qwen3VL,
    Llama,
    Mistral,
    Custom
};

enum class ArchitectureFamily {
    Unknown,
    DenseDecoder,
    MixtureOfExperts,
    LatentAttention,
    Recurrent,
    Encoder,
    EncoderDecoder,
    Multimodal
};

enum class AttentionType { Unknown, Causal, GroupedQuery, MultiHeadLatent, Bidirectional, Cross, Recurrent };
enum class FeedForwardType { Unknown, DenseSwiGLU, MixtureOfExperts, Recurrent, Encoder, EncoderDecoder };
enum class NativeSupportStatus { Unsupported, NativePartial, NativeValidated };
enum class ComputeBackend { CPU, CUDA };
enum class CapabilityStatus { Implemented, Tested, Experimental, Unavailable };
enum class Operator {
    Embedding,
    QuantizedMatmul,
    Gemv,
    RmsNorm,
    LayerNorm,
    Softmax,
    Rope,
    StandardAttention,
    GroupedQueryAttention,
    BidirectionalAttention,
    Mla,
    SlidingWindowAttention,
    CrossAttention,
    TopKRouting,
    ExpertDispatch,
    ExpertAggregation,
    StateSpace,
    RecurrentState,
    Convolution,
    KvCache,
    SparseKvSelection,
    Logits,
    Sampling,
    VisionPatchEmbedding,
    AudioFeatures
};

enum class Severity { Info, Warning, Error };
enum class ValidationState { Valid, Invalid, NotImplemented };
enum class ExecutionMode { Automatic, Native };
enum class ExecutionRoute { Native, None };

using MetadataValue = std::variant<int64_t, double, bool, std::string>;
using MetadataMap = std::unordered_map<std::string, MetadataValue>;

struct MetadataConflict {
    std::string key;
    std::string first_value;
    std::string conflicting_value;
};

struct TensorDescriptor {
    std::string name;
    std::vector<uint64_t> dimensions;
    int32_t type = -1;
};

struct ValidationIssue {
    Severity severity = Severity::Error;
    std::string field;
    std::string message;
    std::string expected;
    std::string actual;
};

struct ValidationResult {
    ValidationState state = ValidationState::Valid;
    std::vector<ValidationIssue> issues;

    bool valid() const noexcept { return state != ValidationState::Invalid; }
};

struct ArchitectureDetectionResult {
    bool recognized = false;
    ModelArchitecture architecture = ModelArchitecture::Unknown;
    ArchitectureFamily family = ArchitectureFamily::Unknown;
    std::string original_identifier;
    std::string canonical_identifier;
    std::string metadata_namespace;
    std::vector<std::string> warnings;
    std::vector<std::string> errors;
};

} // namespace bhrama::architecture

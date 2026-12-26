#include "operator_registry.hpp"

namespace bhrama::architecture {

OperatorRegistry::OperatorRegistry() {
    const auto add = [this](Operator op, ComputeBackend backend, CapabilityStatus status,
                            const char* implementation, const char* evidence) {
        capabilities_.push_back({op, backend, status, implementation, evidence});
    };

    add(Operator::Embedding, ComputeBackend::CPU, CapabilityStatus::Implemented, "GGUF tokenizer and host embedding lookup", "BhramaEngine.cpp native dense path");
    add(Operator::Embedding, ComputeBackend::CUDA, CapabilityStatus::Unavailable, "", "Native path gathers token embeddings on the host");
    add(Operator::QuantizedMatmul, ComputeBackend::CPU, CapabilityStatus::Tested, "AVX2/FMA and scalar GGML row kernels", "tests/compat_quant.py");
    add(Operator::QuantizedMatmul, ComputeBackend::CUDA, CapabilityStatus::Implemented, "CUDA quantized projections", "BhramaEngine_cuda.cu");
    add(Operator::Gemv, ComputeBackend::CPU, CapabilityStatus::Implemented, "AVX2/FMA and scalar GEMV", "BhramaEngine.cpp");
    add(Operator::Gemv, ComputeBackend::CUDA, CapabilityStatus::Implemented, "CUDA projection kernels", "BhramaEngine_cuda.cu");
    add(Operator::RmsNorm, ComputeBackend::CPU, CapabilityStatus::Implemented, "Native RMS normalization", "BhramaEngine.cpp");
    add(Operator::RmsNorm, ComputeBackend::CUDA, CapabilityStatus::Tested, "CUDA RMS normalization", "tests/test_cuda_execution.cpp");
    add(Operator::LayerNorm, ComputeBackend::CPU, CapabilityStatus::Unavailable, "", "No native LayerNorm operator registered");
    add(Operator::LayerNorm, ComputeBackend::CUDA, CapabilityStatus::Unavailable, "", "No native LayerNorm operator registered");
    add(Operator::Softmax, ComputeBackend::CPU, CapabilityStatus::Implemented, "Native attention and sampling softmax", "BhramaEngine.cpp");
    add(Operator::Softmax, ComputeBackend::CUDA, CapabilityStatus::Tested, "CUDA attention softmax", "tests/test_cuda_attention.cpp");
    add(Operator::Rope, ComputeBackend::CPU, CapabilityStatus::Implemented, "Native RoPE", "BhramaEngine.cpp");
    add(Operator::Rope, ComputeBackend::CUDA, CapabilityStatus::Tested, "CUDA RoPE", "tests/test_cuda_execution.cpp");
    add(Operator::StandardAttention, ComputeBackend::CPU, CapabilityStatus::Implemented, "Exact causal attention", "BhramaEngine.cpp");
    add(Operator::StandardAttention, ComputeBackend::CUDA, CapabilityStatus::Tested, "Exact CUDA causal attention", "tests/test_cuda_attention.cpp");
    add(Operator::GroupedQueryAttention, ComputeBackend::CPU, CapabilityStatus::Implemented, "Dense GQA through KV-head layout", "BhramaEngine.cpp");
    add(Operator::GroupedQueryAttention, ComputeBackend::CUDA, CapabilityStatus::Implemented, "CUDA attention and KV cache path", "BhramaEngine_cuda.cu");
    add(Operator::KvCache, ComputeBackend::CPU, CapabilityStatus::Implemented, "Native dense KV cache and FlashKV storage", "core/kv_cache and storage/bhrama_flash_kv");
    add(Operator::KvCache, ComputeBackend::CUDA, CapabilityStatus::Tested, "CUDA KV transfer and attention cache", "tests/test_cuda_kv_transfer.cpp; tests/test_cuda_attention.cpp");
    add(Operator::Logits, ComputeBackend::CPU, CapabilityStatus::Implemented, "Native output projection", "BhramaEngine.cpp");
    add(Operator::Logits, ComputeBackend::CUDA, CapabilityStatus::Implemented, "CUDA output projection", "BhramaEngine_cuda.cu");
    add(Operator::Sampling, ComputeBackend::CPU, CapabilityStatus::Implemented, "Native sampler", "BhramaEngine.cpp");
    add(Operator::Sampling, ComputeBackend::CUDA, CapabilityStatus::Unavailable, "", "Sampling currently runs on the host");

    add(Operator::TopKRouting, ComputeBackend::CPU, CapabilityStatus::Implemented, "Native MoE top-K router", "core/moe/moe_router.cpp; BhramaEngine.cpp");
    add(Operator::TopKRouting, ComputeBackend::CUDA, CapabilityStatus::Unavailable, "", "MoE routing currently runs on CPU");
    add(Operator::ExpertDispatch, ComputeBackend::CPU, CapabilityStatus::Implemented, "Native MoE dispatch planner", "core/moe/moe_dispatcher.cpp; BhramaEngine.cpp");
    add(Operator::ExpertDispatch, ComputeBackend::CUDA, CapabilityStatus::Unavailable, "", "MoE dispatch currently runs on CPU");
    add(Operator::ExpertAggregation, ComputeBackend::CPU, CapabilityStatus::Implemented, "Native MoE weighted expert aggregation", "BhramaEngine.cpp");
    add(Operator::ExpertAggregation, ComputeBackend::CUDA, CapabilityStatus::Unavailable, "", "MoE aggregation currently runs on CPU");

    for (Operator op : {Operator::Mla, Operator::SlidingWindowAttention, Operator::CrossAttention, Operator::BidirectionalAttention,
             Operator::StateSpace, Operator::RecurrentState, Operator::Convolution,
             Operator::VisionPatchEmbedding, Operator::AudioFeatures}) {
        add(op, ComputeBackend::CPU, CapabilityStatus::Unavailable, "", "No corresponding native architecture operator");
        add(op, ComputeBackend::CUDA, CapabilityStatus::Unavailable, "", "No corresponding native architecture operator");
    }
    add(Operator::SparseKvSelection, ComputeBackend::CPU, CapabilityStatus::Experimental,
        "FlashKV sparse block selection", "Phase 12 benchmark and quality reports; feature is opt-in and quality-sensitive");
    add(Operator::SparseKvSelection, ComputeBackend::CUDA, CapabilityStatus::Experimental,
        "Sparse CUDA attention selection", "tests/test_cuda_attention.cpp and benchmarks/step12_sparse_kv_report.md");

}

const OperatorRegistry& OperatorRegistry::instance() {
    static const OperatorRegistry registry;
    return registry;
}

CapabilityStatus OperatorRegistry::status(Operator operation, ComputeBackend backend) const noexcept {
#ifndef BHRAMA_ARCH_HAS_CUDA
    if (backend == ComputeBackend::CUDA) return CapabilityStatus::Unavailable;
#endif
    for (const auto& capability : capabilities_) {
        if (capability.operation == operation && capability.backend == backend) return capability.status;
    }
    return CapabilityStatus::Unavailable;
}

} // namespace bhrama::architecture

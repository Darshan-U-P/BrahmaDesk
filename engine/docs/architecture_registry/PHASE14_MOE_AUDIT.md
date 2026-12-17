# Phase 14 Step 1 — MoE Architecture Audit

> Historical audit of the pre-migration runtime. See [native-only routing](NATIVE_ONLY_AUDIT.md) for the current policy.

**Date:** 2026-12-17  
**Scope:** source and artifact inspection only. No production code, compatibility status, model file, or benchmark baseline was changed. No native MoE inference was run; the repository has no native MoE path to measure.

## Findings at a glance

The current native runtime is a dense decoder implementation. Its runtime state and layer mapping encode one dense FFN per transformer layer. It has no router, expert dispatch, per-expert tensor view, grouped expert executor, or expert-weight cache. The CPU has quantized row dot products and a persistent row-parallel pool. CUDA has custom quantized GEMV and a multi-row path that reuses one weight matrix for several rows. Neither backend currently exposes a general grouped, per-expert quantized GEMM interface.

Phase 13 recognition of `qwen3moe`, Mixtral, DeepSeek, and GPT-OSS does not imply native execution. The compatibility registry reports these architectures as provider-only. The first implementation dependency is therefore both the MoE block and a safe runtime construction seam that does not route these files into the dense `LayerWeights` assumptions.

## Existing execution path

### Transformer and model configuration

`ModelConfig`, `LayerWeights`, `KVCache`, `ForwardScratch`, `PersistentThreadPool`, and `TransformerEngine` are defined in [BhramaEngine.cpp](../../BhramaEngine.cpp). `ModelConfig` has dense dimensions (`n_embd`, attention heads, layer count, and one `n_ff`) and no expert-specific configuration. `LayerWeights` stores one `w_gate`, one `w_up`, and one `w_down`, alongside Q/K/V/O and norms. It has no router or expert tensor collection.

`TransformerEngine::load` parses and validates architecture metadata, then resolves the existing dense tensor names `blk.{layer}.ffn_gate.weight`, `ffn_up.weight`, and `ffn_down.weight`. It requires these tensors in every layer and validates them against one dense intermediate dimension. `forward_into` computes the ordinary dense gated FFN, approximately `down(SiLU(gate(x)) * up(x))`. This path cannot represent top-K expert dispatch by changing only the metadata prefix.

### GGUF parser and tensor mapping

The existing `GGUFFile` parses GGUF metadata and tensor descriptors once. On Windows it maps the file into the process address space; tensor descriptors hold names, dimensions, type, offsets, row sizes, and pointers into that mapped content. Architecture detection views reuse these parsed structures. The Phase 14 implementation should extend this parser's descriptors rather than add a second parser or load every tensor into an intermediate float model.

The native loader currently looks up dense Qwen-style names directly. The Phase 13 tensor validator knows the current dense layout; provider-only architectures are intentionally reported as `NotImplemented` for native tensor-layout validation. Upstream GGUF converters use distinct expert tensor names and can pack expert axes into higher-rank tensors. Those names, dimensions, quantization blocks, and any shared-expert tensors must be inspected from a selected real checkpoint and pinned in architecture-specific fixtures before they become native requirements. A name pattern from one converter is not a universal MoE tensor contract.

### CPU compute

The scalar/dequantization and vector-dot code is in `BhramaEngine.cpp`; the shared quantization layout helpers include [core/extra_quant.hpp](../../core/extra_quant.hpp). `vec_dot_row` has scalar behavior and AVX2/FMA-specialized paths for several supported formats. `TransformerEngine::matmul` interprets a tensor as rows and calls `PersistentThreadPool::parallel_for` across output rows. This is a GEMV-style operation for one input vector. Existing prompt batching reuses the dense path, but there is no CPU expert-group GEMM or routing-specific batching API.

An initial CPU MoE path can be correct by grouping selected token rows by expert and invoking existing quantized row kernels for that expert. It should reuse preallocated input, gate, up, down, and output scratch. A production path must avoid allocating per token or calling nested `parallel_for` for each tiny expert group; the useful parallel unit is a measured group of rows and output rows, not one dispatch job per selected expert by default.

### CUDA compute and residency

[BhramaEngine_cuda.cu](../../BhramaEngine_cuda.cu) implements custom quantized `kernel_gemv`, activation and normalization kernels, `matmul_vec`, and `matmul_vec_device`. `matmul_vec` copies one input vector to the GPU and output back to the host. The device-input path supports multiple rows with the same weight tensor; the tuned multi-row quant path is selective (notably Q4_K and Q6_K). This is not yet a grouped expert operator that accepts a routing index list and expert-strided weights.

CUDA workspace allocation uses explicit activation slots and a byte budget. The loader reserves fixed headroom and optional attention/KV budget, then uploads dense layer weights in layer order until the remaining weight budget is exhausted. Each dense layer is all-or-nothing for its required projection set. This budget model assumes a few matrices per layer; it would undercount a MoE layer if it were reused unchanged for all experts. Host tensor data remains file-backed/mapped for CPU fallback.

The adjacent `CUDATransferEngine` already provides bounded device/pinned-host allocation, asynchronous copies, CUDA events, active-reference protection, and transfer counters. It lives in the FlashKV backend namespace and its optional memory-tier accounting is KV-block keyed. It may be reusable as a lower-level copy primitive after ownership is decoupled; it is not an expert cache or a reason to couple expert metadata to FlashKV.

The future CUDA route needs (a) validated expert tensor strides and byte spans, (b) grouped rows per selected expert, (c) a weight-residency plan that accounts for routed experts, (d) event-aware pinning during asynchronous copies and kernels, and (e) exact CPU fallback if device workspace or an expert residency request fails. GPU compilation alone is not evidence that all experts fit in VRAM.

### KV storage and BhramaFlashKV

The transformer depends on an `IKVCacheStorage` interface. `FlashKVCacheStorage` stores per-layer key/value blocks across RAM, VRAM, and SSD, with block lookup, asynchronous I/O, prefetch, selection, and eviction. Its pinning and transfer lifetimes protect KV blocks while attention kernels are in flight. It does not represent model weights, expert identities, quantized tensor blocks, or expert execution. Expert residency needs a separate manager; reusing FlashKV's KV block manager would mix unrelated allocation and lifetime rules.

MoE changes must not alter the attention KV layout or selection policy. DeepSeek MLA is a separate attention and latent-cache implementation; the proposed MoE core must not imply MLA support.

### Architecture registry, reports, and provider dispatch

The registry and compatibility planner live in [core/architecture](../../core/architecture/architecture_registry.hpp). The report distinguishes native status, validation, operators, and route. `qwen3moe`, Mixtral, DeepSeek V2/V3, and GPT-OSS currently remain `ProviderOnly`; Step 1 makes no status changes. Provider execution is a process handoff via the former `backends/compat/run.py`, with GGUF generation routed to llama.cpp by default and other runtime choices delegated to their external adapters.

`IArchitectureExtension` currently describes metadata/tensor validation and requirements but does not construct a runtime. `TransformerEngine` remains monolithic. A small static runtime-factory seam is an implementation dependency for native MoE; it should keep the current Qwen2 route untouched and must reject explicit-native MoE requests until the architecture is validated. Automatic mode should continue choosing a provider until all native gates pass.

## Architecture differences relevant to this runtime

| Family | Router and selected weights | Experts/shared branch | Other requirements and scope |
|---|---|---|---|
| Qwen3 MoE | Linear router; softmax over all experts; top-K; selected-score renormalization is configuration-controlled. | Routed gated-SwiGLU experts; no shared expert in the documented Qwen3-MoE block. Some configurations can designate dense MLP layers. | First target. Preserve `num_experts`, `num_experts_per_tok`, `norm_topk_prob`, layer sparsity settings, activation, and exact expert tensor layout. See [Transformers Qwen3-MoE implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py) and [model configuration](https://huggingface.co/docs/transformers/model_doc/qwen3_moe). |
| Mixtral | Linear router; softmax over all experts; top-K (the released 8x7B selects two); selected scores are renormalized. | Routed experts, combined as the selected weighted sum; no shared expert in the documented block. | Second target after its tensor map and Mistral attention/RoPE requirements are verified. See [Mixtral paper](https://arxiv.org/abs/2401.04088) and [Transformers implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/mixtral/modeling_mixtral.py). |
| DeepSeek V2/V3 | Not a generic softmax top-K adapter. V3 reference code uses sigmoid router scores, score-correction bias for selection, group-limited candidate selection, optional selected-score normalization, and routed scaling. V2 has its own device-limited routing semantics. | Fine-grained routed experts and a separate shared-expert branch. | MLA and latent KV are independent from MoE and remain out of scope here. Defer runtime support until a versioned GGUF layout and router semantics are validated. See [DeepSeek-V2 report](https://arxiv.org/abs/2405.04434), [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437), and [V3 reference implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/deepseek_v3/modeling_deepseek_v3.py). |
| GPT-OSS | Biased linear router; select top four logits and apply softmax over only those selected logits in the reference implementation. | Routed gated-SwiGLU experts; published 20B/120B models have 32/128 experts and select four. | Alternating dense and locally banded attention, grouped multi-query attention, RoPE, tokenizer/template, and quantization constraints are separate requirements. Not a Phase 14 MoE target. See [OpenAI architecture notes](https://openai.com/index/introducing-gpt-oss/) and [reference router](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt_oss/modeling_gpt_oss.py). |

These are documented reference behaviors, not claims that BhramaEngine supports any listed architecture. The exact Qwen3-MoE/Mixtral GGUF checkpoint variant and tensor layout remain an explicit inventory gate.

## Existing tests and benchmark evidence

The CMake test set contains core storage/cache tests, selection and prefetch tests, architecture framework tests, and CUDA transfer/attention/execution tests when CUDA is enabled. The last Phase 13 validation record reports 10/10 CPU CTest cases and 13/13 CUDA CTest cases; they were not rerun for this documentation-only audit. There are no MoE router, expert dispatch, expert tensor layout, expert cache, or MoE end-to-end tests in the repository.

Archived dense-model evidence useful as a future before/after baseline:

- [Matched CPU/CUDA pipeline report](../../benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/report.md) and [raw five-run CSV](../../benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/results.csv): Qwen2.5-3B Q4_K_M, context 512, 64 generated tokens, 5 repetitions per mode. Means are 5.608 tok/s (CPU 8 threads), 23.293 tok/s (CUDA auto-offload), and 5.583 tok/s (CPU 12 threads). The GPU comparison had FlashKV disabled and used CPU attention fallback to match the CPU modes.
- [Step 11 prefill report](../../benchmarks/step11_prefill_report.md) and [raw summary CSV](../../benchmarks/step11_runs/summary.csv): progressive prompt extensions through 8,192 context. At the 8K point the 64-row batch extension took 167.62 s versus 961.56 s for its historical reference, and five replay streams matched the stored reference. Extension timing was one sample per length and not a set of independent cold prompts.
- [Step 12 sparse attention report](../../benchmarks/step12_sparse_kv_report.md), [performance CSV](../../benchmarks/step12_runs/performance.csv), and [quality CSV](../../benchmarks/step12_runs/quality.csv): exact attention remains the control. At 8K, experimental sparse modes were faster but each changed the 12-token forced output; measured peak whole-device VRAM was 2,854 MiB for all these modes. This evidence is about attention selection, not MoE.

These records are one Qwen2.5 checkpoint and specific workloads. They cannot predict MoE throughput, expert-cache hit rate, or expert-weight VRAM behavior. No MoE performance or memory claim should be made until a real native MoE checkpoint is run with a provider comparison under matched settings.

## Principal risks and decisions for Step 2

1. **Qwen3 dense foundation:** Phase 13 left dense Qwen3 at `NativePartial` because a real checkpoint differed from llama.cpp for a fixed greedy prompt. The Qwen3-MoE attention path therefore needs a parity gate before end-to-end native promotion, even if isolated MoE blocks pass.
2. **Tensor schema ambiguity:** Architecture names and provider acceptance do not fix expert tensor ranks, packed projections, quantization support, dense-layer placement, or shared-expert representation. Inspect a real GGUF manifest before binding pointers.
3. **VRAM accounting:** A sequential prefix-of-layers policy does not model expert demand. Loading all experts can exceed VRAM; unbounded per-token expert copies can erase sparsity's compute benefit.
4. **Batch fragmentation:** Tiny routed expert groups may turn the current GEMV into many low-occupancy calls. Prefill grouping and decode kernels have different efficient shapes.
5. **Router correctness:** A softmax/top-K normalization mismatch changes every layer's output. Different model generations use different scoring, tie, and scaling rules.
6. **Runtime seam:** The Phase 13 extension interface lacks runtime construction. Integration must be isolated enough that the existing Qwen2 dense path and provider process handoff remain stable.
7. **Scope creep:** DeepSeek's MLA, GPT-OSS sparse attention, tokenizer/chat format, and multimodal behavior cannot be covered by a shared expert kernel.

See [PHASE14_MOE_DESIGN.md](PHASE14_MOE_DESIGN.md) for the proposed subsystem and gated milestones, and [PHASE14_MOE_TEST_PLAN.md](PHASE14_MOE_TEST_PLAN.md) for the test and benchmark acceptance plan.

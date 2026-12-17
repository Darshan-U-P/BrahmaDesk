# Phase 14 — Native MoE Runtime Plan

## Goal and limits

Add native execution for a narrowly defined first set of dense decoder plus Mixture-of-Experts (MoE) GGUF models. Reuse the Phase 13 architecture registry, GGUF parser, tensor descriptors, runtime, CPU/CUDA backends, and KV cache. Start with one real checkpoint and one architecture family; promote each architecture independently only after numerical validation.

Initial targets should be Qwen3 MoE and Mixtral, subject to the actual GGUF tensor naming, metadata, quantization, and model size available for validation. Do not include DeepSeek V2/V3 in this phase: their MLA and latent KV path belongs to the later MLA phase. Do not treat shared MoE primitives as proof that every MoE architecture is compatible.

## 1. Research and format inventory

Before implementation, record the official GGUF architecture identifiers, required metadata, expert counts, experts-per-token, shared-expert fields, activation, normalization, RoPE, and tensor naming/layout for each selected variant. Confirm each field against the GGUF specification, upstream model conversion code, and at least one real GGUF metadata/tensor inventory. Keep checkpoint files in `D:\model` when downloaded.

Build a variant matrix that calls out differences such as routed versus shared experts, gate-score normalization, expert weight packing, and dense layers mixed into MoE blocks. Unknown variants remain provider-only. Add descriptor metadata and architecture-specific tensor validators only for rules evidenced by inspected formats.

## 2. Runtime and configuration design

Add MoE configuration to the architecture-specific model configuration, not the general token loop: total experts, selected experts, expert intermediate width, router tensor, expert tensor mapping, and any documented shared-expert fields. Reject inconsistent metadata, missing routers, incomplete expert sets, incompatible dimensions, unsupported activation or quantization, and out-of-range expert IDs before inference.

Keep a shared MoE execution interface with architecture adapters responsible for tensor naming, routing semantics, and block composition. The adapter should expose a validated block description to CPU/CUDA MoE kernels. It must not add a second GGUF parser or change the provider process interface. Extend the static architecture extension seam only where it is necessary for runtime construction; avoid a parallel runtime hierarchy.

## 3. Token execution semantics

For each MoE layer:

1. Compute router logits with the existing projection kernels.
2. Apply the model-specific selection rule, including any top-k normalization or scaling.
3. Group token rows by selected expert for batched execution, while preserving the original token order.
4. Run only the selected experts' gate/up/down projections with existing quantized matrix operators.
5. Multiply expert outputs by their routing weights and accumulate into the token output.
6. Restore token order and continue the residual path exactly as the model specifies.

First support single-token decode and small prompt prefill with a simple correctness-first dispatch. Add grouped multi-token expert execution only after the reference path is correct. Expert dispatch must handle tokens selecting the same expert, experts receiving no tokens, ties, and stable output placement. Avoid per-token heap allocation; size reusable scratch buffers from validated dimensions and prefill batch bounds.

## 4. CPU and CUDA implementation sequence

Implement a scalar/reference CPU path for routing, expert selection, weighted combination, and dispatch. Reuse existing quantized projection kernels for expert weights; do not duplicate quantization readers. Add AVX2/FMA and multi-threaded paths only when the isolated measurements show a benefit and numerical tests pass.

Add CUDA routing and expert execution after CPU parity. Prefer grouped expert GEMM for prompt batches and measured batched GEMV or small GEMM for decode. Keep routing, dispatch, and expert outputs on-device where the selected model placement permits. Integrate with the persistent CUDA execution pipeline and existing KV cache without changing FlashKV storage behavior. Provide an exact CPU fallback for unsupported layer placement or operators; report this mixed route explicitly.

Use bounded expert residency if a checkpoint cannot fit. Define an explicit policy for resident experts, on-demand copies, synchronization, and eviction, with counters for bytes moved and transfer/wait time. Do not silently introduce expert swapping into the first correctness implementation.

## 5. Correctness and compatibility gates

Create deterministic fixtures for router logits, selected expert IDs, normalized weights, dispatched rows, weighted sums, and end-to-end block outputs. Compare the native results to an authoritative reference implementation using identical weights, input tokens, quantization, and routing semantics. Test selected-expert count one and greater than one, shared experts if applicable, empty experts, multiple tokens per expert, and supported quantization types.

For each real checkpoint, compare prompt logits and greedy token IDs against llama.cpp or the model's reference implementation. Record maximum and RMS logit error, token agreement, prompt settings, checkpoint hash, quantization, backend, and hardware. Test CPU and CUDA separately. Exercise malformed tensor names, shapes, truncated expert sets, incorrect expert count, unsupported quantization, and allocation-limit failures.

Only mark an architecture `NativeValidated` after real-checkpoint CPU validation, and mark CUDA validated independently when GPU tests are run on usable hardware. Otherwise retain `NativePartial` and keep automatic routing on the provider. Explicit native mode must fail with the specific missing capability. Existing provider routing remains unchanged.

## 6. Performance and memory evaluation

Benchmark router, dispatch, selected expert projections, aggregation, and full model separately. Compare one-token decode and prompt prefill across expert counts and selected-expert counts. Report tokens/s, prompt throughput, peak host/GPU memory, CPU utilization, launch/synchronization time, expert residency, and transfer volume when measured. Warm up and repeat each case; keep cache state, prompt length, generation length, quantization, and power conditions fixed against the provider baseline.

Do not claim memory-bandwidth or cache-counter results unless the hardware exposes valid counters. Preserve the pre-MoE dense baseline and existing frozen Steps 11/12 benchmark data. Make no default thread-count, expert-cache, or routing-policy change without an end-to-end measured win and correctness evidence.

## 7. Suggested delivery stages

1. **Inventory:** select checkpoints and finish architecture-specific metadata/tensor specifications.
2. **Reference semantics:** implement CPU router, selection, dispatch, and aggregation tests without enabling production routing.
3. **CPU runtime:** enable one checkpoint behind explicit native selection; pass real-checkpoint numerical comparison.
4. **CUDA runtime:** add kernels and placement policy; validate on an available GPU and compare independently.
5. **Optimization:** batch expert work, reduce scratch/synchronization, and consider expert residency using measured bottlenecks.
6. **Promotion:** update descriptors, generated compatibility manifest, CLI report, docs, and route tests for only the validated variants.

## Exit criteria

- At least one real MoE GGUF has descriptor-driven metadata and tensor validation.
- CPU native execution matches reference routing and passes real-checkpoint numerical comparison.
- CUDA status reflects actual device validation rather than compile-time availability alone.
- Provider fallback and explicit-native behavior are covered by tests.
- Performance and memory results include reproducible settings and raw data.
- Unsupported variants remain provider-only with a concrete compatibility reason.

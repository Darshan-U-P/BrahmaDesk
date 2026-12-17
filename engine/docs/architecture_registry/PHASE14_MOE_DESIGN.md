# Phase 14 — Native MoE Runtime Design

## Status and scope

This is the Step 1 implementation specification. It proposes APIs and testable milestones; it does not implement or enable native MoE. Phase 13 compatibility statuses remain unchanged. Qwen3 MoE is the first target, Mixtral the second. DeepSeek V2/V3 may later reuse routing/dispatch primitives, but their MLA attention and latent KV state remain a separate phase. GPT-OSS is not an initial runtime target.

## Design principles

1. Keep one architecture policy per routing and tensor-layout contract. Share execution mechanics only after the architecture adapter supplies exact semantics.
2. Preserve the existing dense Qwen2/Qwen3 `LayerWeights` and forward path. MoE layer data belongs in a separate typed structure.
3. Start with a readable CPU reference executor and deterministic tests; optimize only the measured hot operations.
4. Never assume that all experts fit in VRAM. Decide residency from measured model and device budgets; retain mapped host tensors and exact CPU fallback.
5. Keep FlashKV responsible for KV blocks. Expert weight residency has separate identities, reuse patterns, pinning, and eviction rules.
6. Mark an architecture `NativePartial` only when an executable native path exists. Promote to `NativeValidated` only after real-checkpoint CPU validation; validate CUDA independently.

## Proposed execution flow

```mermaid
flowchart LR
    A[GGUF metadata and tensor descriptors] --> B[Architecture adapter]
    B --> C[Validated MoE configuration and tensor views]
    C --> D[Router policy]
    D --> E[Top-K expert assignments]
    E --> F[Stable expert grouping]
    F --> G[CPU or CUDA grouped expert executor]
    G --> H[Weighted scatter-add]
    H --> I[Optional shared-expert branch]
    I --> J[Residual path in model runtime]
    K[Expert memory manager] --> G
    L[Existing attention and KV path] --> J
```

The route planner may choose native only after the adapter validates the model's metadata, tensor layout, routing policy, required CPU/CUDA operators, and runtime construction. No tokenizer/provider result is native evidence.

## Common routing and expert math

For one hidden row `x ∈ R^D`, a model-specific router computes logits, commonly `z = W_r x + b_r`. A policy then determines candidate scores, expert IDs `I = (i_1 … i_K)`, and weights `w = (w_1 … w_K)`. The expert MLP is typically a gated FFN:

`f_e(x) = W_down[e] ( SiLU(W_gate[e] x) ⊙ (W_up[e] x) )`

The routed output is `y_routed = Σ(j=1..K) w_j f_{i_j}(x)`. If the architecture defines a shared branch, compute it separately and combine it exactly as specified by that architecture. The runtime must not silently normalize, rescale, or add a shared branch.

Router score arithmetic should use FP32 unless a checkpoint's reference implementation specifies otherwise. Selection ties are resolved deterministically by expert index. Inference has no training-time capacity dropping: every selected token/expert assignment must be executed or fail explicitly. Router auxiliary losses are training-only unless an inference checkpoint specifically encodes a correction term used during selection.

### Architecture policy contracts

| Adapter | Required policy behavior | MoE-specific boundary |
|---|---|---|
| **Qwen3 MoE (first)** | `z = W_r x`; `p = softmax(z)` across all experts; select top `K`; use selected probabilities, optionally divide by their sum when `norm_topk_prob` is set. Preserve any configured route scale only if the selected checkpoint/reference requires it. | No shared expert in the documented Qwen3-MoE block. Preserve `decoder_sparse_step`/dense MLP layer exceptions, expert count, experts per token, MoE intermediate width, activation, and config-driven normalization. Reference: [Transformers Qwen3-MoE code](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py), [configuration](https://huggingface.co/docs/transformers/model_doc/qwen3_moe). |
| **Mixtral (second)** | `p = softmax(W_r x)`; select configured top K (released Mixtral 8x7B uses K=2); renormalize the selected scores by their selected sum. | Mistral-family attention/RoPE and FFN tensor map must validate separately. No shared expert in the documented block. Reference: [paper](https://arxiv.org/abs/2401.04088), [Transformers implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/mixtral/modeling_mixtral.py). |
| **DeepSeek V2/V3 (later)** | Do not use the Qwen3/Mixtral softmax policy. V3 reference uses FP32 router logits, sigmoid scores, a correction bias for choosing groups/experts, group-limited candidate selection, optional selected-score normalization, and a routed scaling factor. V2 has its own device-limited routing behavior. | Shared-expert branch and expert granularity differ. DeepSeek MoE support does not include MLA; MLA and latent KV state are separate runtime requirements. Reference: [V2 report](https://arxiv.org/abs/2405.04434), [V3 report](https://arxiv.org/abs/2412.19437), [V3 reference implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/deepseek_v3/modeling_deepseek_v3.py). |
| **GPT-OSS (later/out of Phase 14 target)** | Biased affine router; choose top 4 router logits and softmax only those selected logits for the published models. | 32/128 experts, expert-specific SwiGLU, alternating dense/local attention, and tokenizer/chat format add separate compatibility work. Reference: [OpenAI architecture notes](https://openai.com/index/introducing-gpt-oss/), [model router](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt_oss/modeling_gpt_oss.py). |

The selected Qwen3-MoE and Mixtral GGUF checkpoint variants remain to be pinned in Step 2. Tensor names and rank/stride mappings below are adapter-owned data, not assumptions in the common executor. Upstream GGUF naming can be used as an inventory hint through [llama.cpp tensor mapping](https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/tensor_mapping.py); confirm every mapping against the chosen files.

## Proposed modules and interfaces

`core/moe/` should be a focused library with no dependency on GGUF file parsing. The model loader converts its existing descriptors into validated views.

| Component | Responsibility | Proposed contract |
|---|---|---|
| `moe_configuration.hpp` | Immutable runtime settings from validated metadata | `MoeConfig`: architecture policy ID, total experts `E`, active experts `K`, hidden width `D`, MoE intermediate width `F`, per-layer dense/MoE marker, router scoring/selection/normalization/scale, group settings, shared branch, supported quant type, and tensor layout ID. No guessed defaults for required fields. |
| `moe_router.hpp/.cpp` | Reference router math and architecture policy | `IMoeRouterPolicy::route(router_view, hidden_rows, config, scratch) -> MoeTopKBatch`. `MoeTopKBatch` has `T*K` IDs and weights plus optional diagnostics; it does not retain all `T*E` scores after selection. Provide exact policy implementations for Qwen3 first, Mixtral second. |
| `moe_tensor_map.hpp` | Adapter-generated non-owning views | `MoeLayerTensors`: router, gate/up/down expert views, optional router bias/correction, optional shared branch, shape/stride/type/range for every tensor. Tensor data lifetime remains owned by `GGUFFile`. |
| `moe_dispatcher.hpp/.cpp` | Stable mapping from token/expert assignments to grouped rows | `MoeDispatchPlan`: expert offsets/counts, gathered token indices, route-slot indices, and inverse positions. Every one of the `T*K` assignments appears exactly once; no capacity drops. |
| `moe_expert.hpp` | Expert projection and activation contract | `IExpertProjection::compute(expert_view, rows, config, scratch, output)`. Uses existing quantized row kernels first; grouped CPU/CUDA implementations can be selected behind the same interface. |
| `moe_aggregator.hpp/.cpp` | Weighted restore to source token rows | `y[token] += route_weight * expert_output[route_slot]`; stable accumulation order defined by route slot; optional shared output added by architecture adapter. |
| `moe_executor.hpp` | Orchestration, reusable buffers, backend dispatch | `MoeExecutor::run(layer_tensors, config, input_rows, backend, scratch, output_rows)`. It calls policy, dispatcher, expert projection, and aggregator; it does not own parser, KV cache, tokenizer, or model routing. |
| `moe_memory_manager.hpp/.cpp` | Expert tensor residency and safe reuse | `pin(layer, expert, backend) -> ExpertLease`, `prefetch`, `unpin_after(event)`, `evict_unpinned`, and budget/statistics APIs. An expert lease prevents eviction while a kernel or transfer still references its allocation. |
| Architecture adapters | Metadata keys, tensor mapping, sparse-layer map, and routing policy | `Qwen3MoeAdapter`, then `MixtralAdapter`. Bridge from the Phase 13 registry to `MoeConfig`/`MoeLayerTensors`; reject unknown layout variants. |

The existing `IArchitectureExtension` handles descriptors and validation but lacks runtime construction. Before M3, add the smallest static runtime factory seam compatible with current ownership, or a typed MoE executor hook in `TransformerEngine`; do not make the generic loader contain Qwen3/Mixtral branches. Preserve C++20 and compile the core MoE files without CUDA.

## CPU execution design

1. Compute router scores in FP32. For prefill, process a bounded row tile rather than allocating an unbounded `T*E` matrix when only `T*K` results survive.
2. Generate stable expert assignment groups by counting `T*K` pairs, prefix-summing expert counts, and scattering `(token, route_slot)` pairs.
3. Execute one expert at a time initially. Gather its token rows into reusable contiguous scratch; run gate/up with current quantized GEMV row-dot infrastructure, apply the configured activation and multiply, run down projection, and store results by route slot.
4. Aggregate selected outputs in stable route-slot order. Add a shared branch only when the adapter declares and validates one.
5. Use the current persistent thread pool for sufficiently large output-row work. Small groups can stay on the caller thread to avoid pool dispatch overhead. The benchmark in M2 determines the threshold.

This reference path is intentionally not a claim of high throughput. It supplies a correct checkpoint for vectorized grouping and GPU kernels.

## CUDA execution and memory design

### Grouped expert work

Keep hidden rows, router scores/indices, gathered rows, gate/up/down intermediates, and weighted accumulation on-device when the layer is fully placed. For each expert with assigned rows, execute its projections across those rows. The existing `matmul_vec_device` can process several rows against the same weight but does not take a list of expert-specific matrices; a general grouped expert kernel or loop of offset expert GEMV calls is needed. The first correct CUDA version may loop expert groups; a fused/batched path follows only after profiler evidence.

The quantized expert view must carry explicit byte strides for expert and row axes. Kernel address math must use GGUF block size and row bytes; it cannot assume that each expert is a separately allocated 2D tensor. Begin with only quant types already validated for the chosen checkpoint. Unsupported types fail the native route before forward execution.

### Scratch bounds

For a tile of `T` tokens, `E` experts, hidden width `D`, expert width `F`, and top K, budget these buffers explicitly:

- router output: either streamed per row `O(E)` scratch, or a bounded tile `O(T*E)` if measured and capped;
- route IDs/weights and token mapping: `O(T*K)`;
- input/output rows: `O(T*D)`;
- gathered intermediate scratch: `O(R_max*F)` for one projection or `O(2*R_max*F)` if gate and up values must coexist, where `R_max` is the largest expert group in the current tile;
- resident expert weights: sum of the selected expert tensor byte sizes admitted by a separate VRAM budget.

The planner computes `expert_budget = available_vram - existing_dense_weights - activations - output/norm buffers - KV/attention reservations - fragmentation/safety reserve`. Existing `alloc_activations` and layer-prefix upload estimates do not include expert weights; do not silently reuse those estimates.

### Expert residency

`CUDATransferEngine` already offers bounded device and pinned-host blocks, asynchronous H2D/D2H, transfer events, and active-reference protection. It is a candidate low-level transport, not a complete expert cache. Its current owner and optional accounting hooks are KV-oriented; an expert manager should own expert keys, residency state, priority, hit/miss counters, and eviction. Reuse lower-level copy primitives only if lifetimes and budgets can be made independent of FlashKV.

Use an explicit resident set (initially static or layer-local) and pin an expert through the final kernel completion event. Evict only unpinned entries. Cache misses may copy a complete expert or an architecture-validated quantized slice; never issue unsynchronized allocation/free inside a live expert kernel. Host mapped weights remain the exact fallback source. The first validated CPU release can precede this CUDA cache. FlashKV configuration, cache files, KV block IDs, and selection policy remain untouched.

## Milestone roadmap

Every milestone must compile as a CPU-only build; CUDA files/targets remain guarded. M0–M6 are independently reviewable, and the route status stays provider-only until its own promotion gate passes.

### M0 — Pin the checkpoint and MoE tensor contract

- **Files:** add `docs/architecture_registry/PHASE14_MOE_CHECKPOINT_INVENTORY.md`; add `tests/fixtures/moe/qwen3_moe/` metadata and tensor-name/shape manifests. Later add a Mixtral fixture in its own directory. Do not check in model weights.
- **Interfaces/math:** define a written `Qwen3MoeTensorLayout` table: router fields, expert count/K, MoE width, sparse/dense layer map, expert axis order, gate/up/down mapping, quant block rows, and whether weights are fused or separate. No runtime API change yet.
- **CPU/CUDA:** none; this milestone is research and parsing fixtures only.
- **Memory:** record file size, total expert bytes, one expert's byte span, mapped host footprint, and GPU-resident subsets from actual checkpoint metadata; do not infer from active parameter count.
- **Correctness tests:** compare fixture extraction against the same GGUF tensor inventory tool/provider; assert every layer's expert tensor set is complete and ranges do not overlap incorrectly.
- **Benchmarks:** none; capture model ID/hash and hardware feasibility only.
- **Dependencies:** existing GGUF parser/descriptor, registry detector, external model references. Keep any downloaded model under the previously authorized `D:\model` directory.

### M1 — Configuration and CPU router reference

- **Files:** create `core/moe/moe_configuration.hpp`, `moe_router.hpp/.cpp`, `moe_policy.hpp`; add `tests/test_moe_router.cpp`; add a CPU-only `bhrama_moe` library/test target in `CMakeLists.txt`.
- **Interfaces:** immutable `MoeConfig`, `MoeRouterPolicy`, `MoeTopKBatch`, and caller-owned `MoeScratch`. Add Qwen3 policy first; no public native model route.
- **Math:** FP32 affine router; documented softmax, deterministic top-K, and `norm_topk_prob` behavior. Test stable softmax with max subtraction; preserve selected ID ordering and tie rule. Do not use Mixtral/DeepSeek/GPT-OSS behavior as Qwen3 defaults.
- **CPU:** scalar reference implementation; no thread pool required for small router vectors. Add AVX/vectorized router scoring only after timing.
- **CUDA:** none; add only after CPU semantics are pinned.
- **Memory:** router scratch `O(E)` per streamed row or capped `O(T*E)` for a prompt tile; retained outputs `O(T*K)`.
- **Correctness tests:** logits, probabilities, top-K IDs, normalized/non-normalized selected weights, ties, K=1, K=E, large logits, NaN/Inf rejection, and invalid config. Exact selected IDs must match the architecture reference for identical inputs.
- **Benchmarks:** router-only latency across E, T, and K; compare allocation-free versus per-row scratch; record cycles/time and working set.
- **Dependencies:** C++20, Phase 13 registry types only if they add value; do not couple routing math to `TransformerEngine`.

### M2 — Tensor views, stable dispatch, CPU expert block

- **Files:** create `moe_tensor_map.hpp`, `moe_dispatcher.hpp/.cpp`, `moe_expert.hpp`, `moe_aggregator.hpp/.cpp`, `moe_executor_cpu.hpp/.cpp`; add `tests/test_moe_dispatch.cpp`, `test_moe_expert_cpu.cpp`, and synthetic tensor fixtures. Extend descriptor validation in `core/architecture/architecture_validator.*` only for evidenced Qwen3-MoE rules.
- **Interfaces:** non-owning `MoeLayerTensors`; `MoeDispatchPlan` with expert offsets/counts, token IDs, and route-slot IDs; `MoeExecutor::run_cpu` with reusable caller scratch.
- **Math:** `SiLU(gate(x))*up(x)`, down projection, route-weight multiply, scatter-add to source tokens. Add a common shared branch only as an adapter-declared separate result.
- **CPU:** process expert groups one by one and use existing quantized row-dot/GEMV kernels. Preserve all selected assignments, including empty experts and multiple routes from one token.
- **CUDA:** none.
- **Memory:** input/output `O(T*D)`, assignment arrays `O(T*K)`, intermediate `O(R_max*F)` or the measured gate/up scratch bound; no weight copies.
- **Correctness tests:** each selected pair executes exactly once; output placement is order independent; zero-hit experts; single/multiple token groups; packed and separate expert tensors; correct row/block pointer math for supported quant types; compare to a scalar dense-per-expert reference.
- **Benchmarks:** CPU router vs dispatch vs gate/up/down/aggregate timings. Sweep T, E, K, F, thread count, and group skew; report allocations and peak scratch.
- **Dependencies:** current `GGUFTensorInfo`, `vec_dot_row`, `TransformerEngine::matmul` semantics, and the M0 layout inventory.

### M3 — Qwen3-MoE CPU runtime adapter

- **Files:** create `core/moe/qwen3_moe_adapter.hpp/.cpp` and `moe_runtime_factory.hpp`; extend `architecture_extension.hpp`/registry with a minimal static runtime hook; add the runtime-owned MoE layer structure and a narrow loader integration in `BhramaEngine.cpp`. Add `tests/test_qwen3_moe_adapter.cpp` and a provider/native route integration test. Keep Phase 13 `ProviderOnly` status until end-to-end gates pass.
- **Interfaces:** adapter converts parsed metadata/tensors into `MoeConfig`/`MoeLayerTensors`, validates sparse-vs-dense layers, and constructs the CPU executor. `TransformerEngine` selects a typed runtime once at load, not through per-token architecture string branches.
- **Math:** integrate attention residual → post-attention norm → Qwen3 dense-or-MoE MLP per layer → residual. Dense MLP-only layers retain existing dense operations.
- **CPU:** use M2 reference executor with current embedding/tokenizer/KV/attention path. Do not modify Qwen2's dense layer pointers or FFN path.
- **CUDA:** off until CPU full-checkpoint parity gate passes.
- **Memory:** all expert tensors remain mapped host-backed; use bounded scratch; log total mapped file bytes and peak process working set without materializing an F32 copy.
- **Correctness tests:** metadata and shape rejection; Qwen3 expert IDs/weights compared with reference; per-layer block logits; full prompt logits; greedy streams; existing Qwen2 regression test and Qwen3 dense explicit-route behavior unchanged.
- **Benchmarks:** provider vs native CPU, matched checkpoint hash, tokenizer/chat template, prompt, context, generation cap, temperature, thread count, warm/cold file cache, and five or more randomized/interleaved runs. Separate loading, router, expert MLP, attention, and decode time.
- **Dependencies:** M0–M2, Phase 13 planner, existing Qwen3 dense attention path. If the dense attention/logit mismatch remains, stop at block-level testing and do not promote or claim end-to-end native Qwen3 MoE.

### M4 — Expert residency manager and placement budget

- **Files:** create `core/moe/moe_memory_manager.hpp/.cpp`, `moe_expert_cache.hpp/.cpp`, and `tests/test_moe_memory_manager.cpp`; adapt the low-level async transfer interface only if code review proves it can serve non-KV allocations without sharing FlashKV accounting.
- **Interfaces:** expert key `(model identity, layer, expert, projection)`; resident/pending/evicting states; `ExpertLease`; pin through CUDA event completion; explicit host-map, pinned staging, and device allocation stats. Cache owns expert residency metadata.
- **Math:** no model math; size full expert tensors from validated GGUF rank, strides, row bytes, and quant block layout with overflow-safe arithmetic.
- **CPU:** host map is canonical fallback; do not allocate duplicate host expert copies unless measured page behavior warrants it.
- **CUDA:** add allocation handles and async upload interface; no dispatch path uses it until lifetime tests pass.
- **Memory:** budget against free VRAM after model dense weights, activations, KV/attention reservations, and headroom; test exact admission/eviction at boundaries. Bounded staging and in-flight transfer budgets are separate counters.
- **Correctness tests:** pinned expert cannot evict; event completion releases a pin; cancellation/failure returns to valid state; no double-free; repeated requests deduplicate; accounting returns to zero at unload; OOM selects CPU or clean failure.
- **Benchmarks:** allocation/upload latency, resident hit rate, cache miss wait, transferred bytes, and peak VRAM under controlled expert traces. No throughput win is claimed without end-to-end decode.
- **Dependencies:** `CUDATransferEngine` safe allocation/async-copy lifecycle, CUDA runtime, M0 byte spans. It must not alter `FlashKVCacheStorage` behavior.

### M5 — Grouped CUDA expert execution

- **Files:** create `backends/cuda/moe_kernels.cuh/.cu`, `core/moe/moe_executor_cuda.hpp/.cpp`; extend CUDA activation workspace planning and optional CMake targets. Add `tests/test_moe_cuda.cpp` guarded by the current CUDA build option.
- **Interfaces:** grouped quantized projection takes input rows, expert offsets/counts, expert weight base/strides, quant type, and output rows. Start with one group/one resident expert call using existing quant GEMV semantics; add fused grouped kernels behind the same API after correctness.
- **Math:** CUDA router score reduction, deterministic top-K, expert row gathering, quantized gate/up, configured activation, down projection, route-weighted accumulation. Preserve architecture-specific normalization outside a generic kernel unless a parameterized policy is proven identical.
- **CPU:** exact fallback for unsupported quant types, nonresident experts, partial placement, or allocation failures; never lose route assignments on fallback.
- **CUDA:** first support the checkpoint quant formats and tensor strides inventoried at M0. Keep hidden-state and expert outputs on-device; no H2D/D2H copy per expert projection. Add event ownership for expert cache leases.
- **Memory:** measured upper bound for router tile, token/expert mapping, gathered rows, intermediate values, output accumulation, resident experts, and pinned stage. Fail planning before model forward if the exact budget cannot fit.
- **Correctness tests:** CPU vs CUDA router IDs/weights; per-expert projections; mixed expert-group sizes; empty group; tie; unsupported type; noncontiguous expert stride; cancellation; CUDA event lifetime; CPU/CUDA block output within the quant-specific tolerance.
- **Benchmarks:** isolated router, dispatch, grouped GEMV/GEMM, aggregation, H2D miss/hit, full layer, decode at T=1, and prefill tiles. Compare one kernel per expert against fused/grouped launch; collect actual CUDA events, wall time, transfers, utilization, and peak device memory.
- **Dependencies:** M0–M4, existing quant device readers and workspace, CUDA-enabled build. CPU-only CMake must still build and test M1–M4.

### M6 — Qwen3-MoE checkpoint validation and promotion decision

- **Files:** add `tests/compat_qwen3_moe.py` or C++ integration fixture, raw run outputs under `benchmarks/moe/qwen3_moe/`, update registry descriptor/manifest and compatibility docs only if gates pass.
- **Interfaces:** use public CLI and registry report; no test-only bypass of native route planner.
- **Math:** compare router IDs and route weights at every checked layer, layer outputs, final logits, and greedy output against the selected reference. Record numerical dtype/quantization and any known fused op differences.
- **CPU/CUDA:** report independent results; `NativeValidated` is not shared across backends if one backend is untested. Provider route remains available and explicit native remains refused until promotion.
- **Memory:** exercise model load, maximum supported context, repeated generation, unload/reload, expert-cache pressure, and clean OOM fallback; record process RAM, mapped bytes, VRAM, pinned RAM, resident experts, bytes transferred, and evictions.
- **Correctness tests:** real checkpoint with short and long prompts, multiple expert activations, dense MLP exceptions, deterministic greedy generation, tokenizer/chat template, cancellation, server request concurrency or explicit single-request restriction, unload/teardown.
- **Benchmarks:** matched CPU and CUDA/provider methodology; separate TTFT/prefill/decode and warm/cold cases; interleave mode order; five-plus measured runs; archive per-run raw data, command lines, hashes, logs, and telemetry. No provider/native comparison unless context, token IDs, cache state, generation length, and sampling are identical.
- **Dependencies:** all prior milestones, Qwen3 dense numeric gate, real model in `D:\model`, available validated CUDA hardware for CUDA promotion.

### M7 — Mixtral adapter (after Qwen3 gate)

- **Files:** create `core/moe/mixtral_adapter.hpp/.cpp`, Mixtral GGUF fixture/tests, compatibility descriptor tests, and separate benchmark directory. Reuse common executor/cache only where the M0 inventory confirms compatible expert tensor views.
- **Interfaces/math:** encode Mixtral's softmax-over-all → top-K → selected-weight renormalization policy and its own tensor naming/projection layout; K comes from validated config, not a hardcoded 2.
- **CPU:** reuse grouped expert executor after Mixtral-specific FFN and attention mapping validates.
- **CUDA:** same grouped backend only if row strides, types, and activation match; otherwise add a targeted adapter/kernel capability without changing Qwen3 policy.
- **Memory:** recompute total expert residency from the exact checkpoint; do not infer that the Qwen3 cache budget works for Mixtral.
- **Correctness tests:** router weight and exact selected ID comparison, Mixtral tensor map, full layer and real-model CPU parity, CUDA parity independently.
- **Benchmarks:** same M6 methodology; add per-layer expert hit/miss skew, expert group occupancy, and host/GPU residency results.
- **Dependencies:** M0–M6; validated dense Mistral-family attention/runtime path.

DeepSeek V2/V3 should be an additional adapter milestone only after a separate MLA phase supplies attention and latent-cache execution. GPT-OSS should be planned after its router, attention, and tokenizer/format prerequisites have separate designs.

## Promotion and backout rules

- Do not edit Phase 13 statuses during M0–M5. Do not expose a test-only native route.
- If metadata or tensor layout is unknown, fail native validation and keep provider routing.
- If expert-cache allocation/copy fails, use the exact CPU path where supported; otherwise fail with the missing capability and preserve model unload safety.
- If an optimization changes router IDs, route weights beyond the agreed tolerance, final logits, or greedy output, keep it disabled and compare against the reference.
- Keep the dense Qwen2/Qwen3 execution structures intact; the new runtime selection is made once at load time.

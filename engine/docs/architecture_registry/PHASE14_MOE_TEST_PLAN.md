# Phase 14 — MoE Runtime Test and Benchmark Plan

## Current Step 1 boundary

Step 1 is an audit/design-only change. No production implementation or native MoE test is expected in this step. The repository currently has no MoE router, tensor layout, expert executor, expert memory manager, or MoE benchmark. The existing dense-model measurements listed here are controls for future comparisons, not MoE results.

## Test layers and promotion gates

| Gate | Tests | Pass condition | Blocks |
|---|---|---|---|
| **G0: checkpoint schema** | Parse the exact selected GGUF using BhramaEngine's parser and an independent GGUF inspector/provider; save file hash, metadata, names, ranks, dims, quant types, row bytes, and layer assignments. | Every expected dense/MoE layer and tensor is accounted for; offsets fit the file; expert count/K/dimensions agree across metadata and tensors. Unknown layout is a clean validation failure. | Any router or tensor binding against a guessed shape. |
| **G1: router reference** | C++ unit tests for architecture-specific scores, IDs, weights, normalization, scaling, ties, invalid values, and config. | For identical FP32 inputs/reference weights, exact expert IDs and ordering match the architecture implementation; selected weights match within the agreed FP32 tolerance. | Dispatch/expert execution. |
| **G2: dispatch and CPU block** | C++ tests for assignment grouping, expert projection, activation, weighted aggregation, shared branch, zero-hit experts, quant type, and CPU thread settings. | Each of T*K assignments runs once; outputs restore to original token rows; block values match a scalar/reference calculation under the quant-specific tolerance. | Qwen3 runtime integration. |
| **G3: Qwen3 CPU runtime** | Real checkpoint metadata/tensor load, prompt logits, per-layer MoE outputs, final logits, greedy continuation, provider comparison, Qwen2 and Qwen3-dense route regressions. | No false native acceptance; deterministic native outputs match the chosen reference at the agreed model-level gate. Qwen2 dense regression remains unchanged. | CUDA MoE and status promotion. |
| **G4: expert cache** | Admission, allocation failure, pinned lease, active-copy lifetime, cancellation, event completion, eviction, teardown/reload, and counter tests. | No active allocation is evicted/freed; byte counters return to zero after unload; OOM selects exact fallback or reports a clean error. | CUDA MoE dispatch. |
| **G5: CUDA block and model** | Per-op CPU/CUDA parity, grouped experts, quantized offsets/strides, async cache lifetime, mixed placement, fallback, full checkpoint and context sweep. | Correct expert IDs/weights and block outputs; no races/use-after-free; full GPU result passes separate model-level reference gate. | CUDA `NativeValidated` claims. |
| **G6: Mixtral adapter** | Mixtral-specific router, tensor mapping, expert FFN, dense attention path, real-checkpoint CPU and CUDA comparisons. | Mixtral-specific normalization and tensor names pass independently; no reliance on Qwen3 defaults. | Mixtral status promotion. |

## Router unit tests

### Shared invariants

- Validate `E > 0`, `1 <= K <= E`, finite router inputs, valid dimensions, and finite scales before forward execution.
- Test one and multiple tokens; `K=1`, `K=E`, and model-specific K; equal scores with deterministic expert-index tie order; very large/small logits; NaN/Inf; zero normalization denominator; and non-contiguous input rows.
- Compare intermediate FP32 router logits, all candidate scores where applicable, selected IDs, selected weights, and post-normalization weights against the architecture reference. Do not compare only final generated text.
- Confirm that selected weights sum to one only when the model policy normalizes them. Qwen3's configuration can leave selected probabilities unnormalized; the common executor must preserve that behavior.

### Architecture cases

| Adapter | Required golden cases |
|---|---|
| Qwen3 MoE | Softmax over all E; top-K; `norm_topk_prob` false and true; configured sparse and dense MLP layers; K from config. |
| Mixtral | Softmax over all E; top-K; selected-weight renormalization; configurable K; verify no accidental Qwen3 normalization toggle changes semantics. |
| DeepSeek V2/V3 later | Sigmoid or version-specific score calculation; correction bias; group filtering; selected normalization and route scaling; shared branch. Not a Phase 14 pass/fail target. |
| GPT-OSS later | Router bias; top-K from raw logits; softmax over selected logits only; K=4 for documented released configs. Not a Phase 14 pass/fail target. |

## Tensor map and dispatcher tests

- Verify router and expert tensors are present at every expected layer and shape. Validate file bounds, rank, expert-axis stride, row bytes, block alignment, and supported quant types before constructing views.
- Use fake small tensors with distinguishable expert weights so an incorrect expert offset produces an unmistakable mismatch.
- Test separate gate/up/down tensors and any fused representation only when the selected checkpoint actually uses it.
- Check dense lead-in/MLP-only layers and any sparse-layer cadence against metadata/configuration.
- Verify the dispatcher creates exactly T*K pairs; offsets are monotonic; counts sum to T*K; each pair appears once; and inverse placement returns every result to the correct `(token, route_slot)`.
- Cover empty experts, every token choosing the same expert, every token choosing different experts, multiple experts for one token, stable ordering, and maximum supported index/count values.
- Inject truncated, misaligned, incomplete, wrong-rank, wrong-dimension, and unsupported-type descriptors. Expected result is a validation error before device allocation or inference.

## Expert-block numerical tests

Use a small scalar implementation as the independent math reference:

1. `g = W_gate[e] * x`, `u = W_up[e] * x`.
2. `h = SiLU(g) ⊙ u` with the architecture's exact activation.
3. `o = W_down[e] * h`.
4. `y[token] += route_weight * o` in deterministic route order.
5. Add an architecture-defined shared branch separately, only where present.

Compare router output, each projection, activation, weighted expert output, aggregate, and complete MoE block. Test scalar and AVX2/FMA CPU dispatch with every quant format the selected checkpoint needs. Select tolerances from the existing per-format scalar/provider comparison and write them into the test fixture; do not invent a single tolerance across all formats. Check greedy-token identity and final-logit error in addition to per-element output error.

## CPU/CUDA and memory tests

### CPU

- Build with CUDA disabled, run the entire CTest suite, and confirm MoE tests compile without CUDA headers or symbols.
- Compare single-thread scalar reference with AVX2/FMA and multi-thread paths for the same inputs. Include very small expert groups where scheduling overhead can dominate.
- Record heap allocation counts or instrument scratch capacity during repeated decode: steady-state decode should not allocate per token or per expert call.

### CUDA

- CUDA tests are compiled only when the project enables CUDA. At runtime, skip GPU-only tests if no compatible device is available and report them as **skipped**, not passed.
- Test device addresses for expert stride/offset correctness; each supported quant type; batch size one and multiple rows; uneven expert groups; no-token experts; CUDA event completion; copy cancellation; allocation failure; and explicit CPU fallback.
- Verify expert `ExpertLease` lifetime through the last kernel event. Eviction must wait or decline while any transfer/kernel references the tensor.
- Compare CPU and CUDA router IDs (exact), selected weights (numeric tolerance), MoE block outputs, final logits, and greedy outputs. Report the quant format and intermediate dtype.

### Memory

- Capture planned and actual allocated bytes for dense model layers, experts, activations, KV/attention, pinned staging, and safety headroom separately.
- Sweep resident expert budget from zero to the full-model expert footprint. Verify cache hits/misses, evictions, bytes transferred, pending bytes, pinned bytes, and peak VRAM never exceed the stated cap beyond allocator/device bookkeeping tolerance.
- Run repeated load/generate/unload, cancellation, failed-copy, and shutdown cycles; ensure no stale cache entry can point into a released GGUF mapping.
- Test at the longest intended context and prompt-batch tile. MoE tests do not establish 8K+ attention memory behavior unless that exact context is exercised.

## Route and backward-compatibility tests

- Before native validation, automatic mode for Qwen3 MoE and Mixtral remains provider-only; explicit native returns an actionable error and never launches a provider.
- After the architecture is promoted, automatic mode selects native only when metadata, tensor layout, backend operators, and required weights pass the report.
- Unsupported expert tensor type, insufficient VRAM, or unknown router configuration must select the exact CPU route where supported or fail safely. It must not silently route all experts as one dense FFN.
- Existing Qwen2 dense native inference, Qwen3 dense compatibility status, CPU-only builds, CUDA-enabled builds, FlashKV, prefill, exact attention, and provider routes run through their existing regression suites.
- Confirm the CLI/log compatibility report names the selected native/provider route and backend. Provider output must never be labeled native.

## Benchmark protocol

### Isolated kernels

Measure router, dispatch, expert gate/up, activation, down, aggregation, cache hit, expert H2D miss, and full MoE block independently from model loading. Use warmup, repeated samples, fixed tensor/checkpoint hashes, fixed quantization, identical routing assignments, and a fixed input tile. Report mean, median, standard deviation, p50/p95 where sample count permits, allocations, and bytes moved.

Sweep:

- `T`: 1 decode row and prompt tiles supported by the runtime;
- `E`, `K`, and `F`: exact values from selected checkpoints plus small synthetic boundary cases;
- expert assignment skew: uniform, all tokens to one expert, and sparse long-tail;
- CPU threads and GPU batch rows;
- expert cache: all resident, warm cache, cold miss, and constrained budget.

Do not infer memory bandwidth or cache misses without hardware counters. Do not mix transfer event time, queue wait, kernel time, and wall time into a single summed latency when intervals overlap.

### End-to-end comparison

Compare BhramaEngine native CPU, BhramaEngine native CUDA, and a reference provider using the same model file hash, quantization, tokenizer/template, actual input token IDs, prompt length, context cap, generated token count, temperature/sampling, prefix-cache state, and device placement constraints. Use matched warm/cold cache conditions; interleave run order; record GPU power/clock/temperature and other GPU load where observable. Run at least five measured repetitions per configuration after warmup and archive each raw record.

Capture separately:

- model load and tensor mapping;
- first-token latency and prompt-extension latency;
- prompt tokens/s;
- decode tokens/s;
- router/dispatch/projection/aggregation/kernel and synchronization time;
- process CPU utilization and active worker counts;
- process RAM, mapped model bytes, peak VRAM, pinned RAM, expert residency, H2D/D2H bytes, cache hit/miss, eviction, and fallback counts.

Do not compare the old Qwen2.5-3B dense baseline with an MoE model as an optimization speedup. Report model architecture/size/quantization and use a provider run of the exact same MoE checkpoint as the primary reference.

## Current baseline evidence and limitations

The last Phase 13 recorded CTest results are 10/10 CPU and 13/13 CUDA. This Step 1 audit did not rerun them. Dense benchmark assets include `benchmarks/cuda_persistent_pipeline`, `benchmarks/step11_runs`, and `benchmarks/step12_runs`. They inform plotting and regression methodology, but none contains native MoE measurements. The README's Step 14 charts are explicitly labeled as dense or sparse-attention baseline evidence. No MoE throughput, quality, model-memory, or expert-cache claim is made in this step.

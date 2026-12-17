# Phase 14 Step 2 — MoE Configuration and CPU Router

**Status:** completed as an isolated CPU reference subsystem. The starting branch already contained the `core/moe/` routing scaffold and CMake/test targets, despite the Step 1 audit's earlier “no router” finding. This pass audited that implementation, corrected batch-wide normalization to normalize each token independently, strengthened its tests, and recorded the current limits here. It does not add expert dispatch, expert matrix multiplication, CUDA routing, GGUF expert tensor mapping, or model inference support. Qwen3 MoE and Mixtral remain provider-only in the compatibility registry.

## Scope and build integration

The routing library lives under `core/moe/` and is built as `bhrama_moe`, with no CUDA dependency. `test_moe_router` links this library. The existing `TransformerEngine`, dense Qwen2/Qwen3 feed-forward path, CUDA execution path, FlashKV, model weights, and tokenizer behavior are untouched. The runtime executable does not link or call the new router in this milestone.

Inputs and router weights use contiguous row-major FP32 spans. This deliberately reuses C++20 `std::span` rather than introducing another tensor framework:

- hidden states: `[token_count, hidden_size]`;
- router weights: `[num_experts, hidden_size]`;
- optional generic router bias: `[num_experts]`;
- logits and scores: `[token_count, num_experts]`.

The row-major weight convention matches a linear layer whose output rows correspond to experts. The Qwen3 and Mixtral adapters reject router bias because their referenced router layers are bias-free. Generic score projection accepts optional bias for reuse by future policy work; this is not GPT-OSS support.

## Configuration and APIs

`MoEConfig` in `core/moe/moe_types.hpp` contains expert count, experts per token, input hidden dimension, scoring method, selected-score normalization, a positive finite routing scale, top-K selection policy, `ModelArchitecture`, architecture options, and optional shared-expert metadata. `validate_moe_config` rejects zero or inconsistent dimensions, unsupported enum values, invalid scale, index overflow, invalid architecture/options combinations, and invalid shared-expert fields.

The target policy checks add architecture-specific constraints:

- `Qwen3MoeRouter::route` requires Qwen3 MoE, full-expert softmax, `norm_topk_prob`-consistent normalization, no router bias, no shared branch, and scale 1.0.
- `MixtralRouter::route` requires Mixtral, full-expert softmax, selected-score renormalization, no router bias, no shared branch, and scale 1.0.

Both adapters call the common CPU route implementation. `route_moe` is also exposed as a configuration-driven primitive for deterministic tests and future internal reuse; using its generic score/scaling options does not implement any architecture beyond the two explicit adapters.

Core functions:

```cpp
bool validate_moe_config(const MoEConfig&, std::string& error);

bool calculate_router_scores(
    const MoEConfig&,
    std::span<const float> hidden_states,
    std::size_t token_count,
    std::span<const float> router_weights,
    std::span<const float> router_bias,
    RouterScores& output,
    std::string& error);

bool route_moe(
    const MoEConfig&,
    std::span<const float> hidden_states,
    std::size_t token_count,
    std::span<const float> router_weights,
    std::span<const float> router_bias,
    RoutingResult& output,
    RoutingScratch& scratch,
    std::string& error);
```

`RoutingResult` retains raw logits, transformed scores, selected expert IDs, selected pre-normalization scores, final route weights, and `token_offsets`. Expert IDs and weights are flattened in token-major route-slot order; token `t` owns slots `[token_offsets[t], token_offsets[t+1])`. This is ready for a later dispatcher without depending on an architecture-specific tensor type.

## Mathematics and numeric behavior

For each token row `x` and expert `e`, the CPU reference computes the FP32 linear projection

`z[e] = bias[e] + Σ(d=0..hidden_size-1) x[d] * router_weights[e,d]`.

The implementation uses FP32 accumulation and rejects any non-finite projected logit. Supported generic score transforms are:

- **Softmax:** subtract the largest logit before exponentiation, then divide by the FP32 row sum;
- **Sigmoid:** use positive/negative branches to avoid overflow at large finite magnitudes.

For each score row, top-K uses `std::partial_sort`, with complexity `O(E log K)` plus one `O(E)` candidate-index scratch buffer. Results are sorted by descending score. Exact ties prefer the lower expert index. The input score row is read-only. The caller can retain `RoutingResult` and `RoutingScratch` across calls so vector capacities are reused after warmup; there are no per-token heap allocations in the selection loop.

For each token independently, with that token's selected scores `s_j`, final weights are:

- `None`: `w_j = routing_scale * s_j`;
- `SelectedSum`: `w_j = routing_scale * s_j / Σ(s)`.

A selected-sum denominator must be positive and finite. Empty token batches produce empty route arrays and a single zero token offset. Non-finite input effects are rejected when they produce non-finite logits or scores. Inputs and weights are never modified.

## Architecture-specific behavior

### Qwen3 MoE

The reference router computes a bias-free linear projection, softmaxes across **all** experts in FP32, selects top-K probabilities, and conditionally divides selected values by their selected sum when `norm_topk_prob` is enabled. It has no additional routing-scale multiply in the referenced implementation, so this adapter requires scale 1.0. The optional normalization is copied into `Qwen3MoeRoutingOptions` and checked against the common config instead of being silently repaired.

Reference: [Transformers Qwen3-MoE router](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py#L1943-L1975) and [Qwen3-MoE configuration](https://huggingface.co/docs/transformers/model_doc/qwen3_moe).

### Mixtral

The reference router computes a bias-free linear projection, softmaxes across all experts, selects top-K probabilities, and always divides selected values by their selected sum. K is supplied by the validated config, not fixed to the popular 8-expert/2-route checkpoint. The adapter requires this selected-sum policy and scale 1.0.

Reference: [Transformers Mixtral router](https://github.com/huggingface/transformers/blob/main/src/transformers/models/mixtral/modeling_mixtral.py#L1644-L1671).

At equal scores, this implementation's documented lower-index-first rule makes results deterministic. Upstream `torch.topk` does not promise this tie ordering, so exact index parity is required for non-tied scores; ties follow BhramaEngine's explicit deterministic policy.

DeepSeek V2/V3 and GPT-OSS have no adapter here. The generic sigmoid/bias primitives do not implement DeepSeek correction-bias/group-limited routing or GPT-OSS top-K-on-logits followed by selected-only softmax. Shared expert fields are configuration metadata only: no shared branch is computed.

## Numerical validation

`tests/test_moe_router.cpp` uses deterministic synthetic FP32 arrays and hand-calculated references. One projection fixture uses input `[1, 2]` and router rows `[1,0]`, `[0,1]`, `[-1,1]`; it checks logits `[1,2,1]`, softmax `[0.2119416, 0.5761169, 0.2119416]`, and deterministic top-2 IDs `[1,0]`. With Qwen3 normalization disabled, those selected weights remain `[0.5761169, 0.2119416]`; enabled Qwen3 and Mixtral normalize them to approximately `[0.7310586, 0.2689414]`.

The C++ tests use absolute tolerance `1e-5` for these small FP32 examples and exact comparisons for IDs. They assert per-token normalization for a two-token batch. The tests also exercise projection, optional generic bias, softmax, sigmoid extremes, top-K boundaries and ties, score preservation, normalization/scaling, empty batches, invalid configs, malformed spans, and non-finite projected results.

These hand-calculated tests are the numerical reference for this step. No live Transformers/PyTorch comparison was run, so this report does not claim external implementation parity or complete model correctness.

## Build and test results

Release validation on Windows/MSVC 19.44 and CUDA Toolkit 12.8:

- CPU-only Release build: passed.
- CPU-only CTest: **11/11 passed**.
- CUDA-enabled Release build: passed.
- CUDA-enabled CTest: **14/14 passed**. The existing CUDA execution, attention, and KV transfer tests ran and passed; this does not test MoE on CUDA. The CUDA-enabled suite compiles the same CPU MoE target without adding CUDA symbols or code paths.

The router tests exposed a batch-wide normalization error in the CPU reference. The implementation was corrected to normalize each token's selected scores independently, then the full Release build and both complete CTest suites were rerun successfully. The MoE tests now check normalized sums for each row in a two-token batch.

The builds also emitted MSVC deprecation warnings for existing `getenv` calls in the engine/provider launch paths and CUDA test link warnings about `LIBCMT`; all targets linked successfully. No warnings were reported from the new MoE source files.

## Limitations and next step

- Only FP32 router inputs/weights are accepted; no GGUF tensor view, quantized router, or conversion path exists.
- No expert tensor mapping, dispatch/grouping, expert MLP, aggregation execution, shared expert execution, cache/residency, or model loading integration exists.
- No CUDA router kernel is implemented. No GPU acceleration or MoE throughput claim is made.
- Router output retention is designed for validation and upcoming dispatcher development; a production decode path may later need a switch to omit full score matrices after correctness is established.
- Provider-only compatibility statuses remain unchanged. Native Qwen3 MoE and Mixtral inference are not supported by this work.

**Next milestone:** Phase 14 Step 3 — Expert Dispatcher.

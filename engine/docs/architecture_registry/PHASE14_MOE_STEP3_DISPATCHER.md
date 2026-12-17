# Phase 14 Step 3 — Native MoE Expert Dispatcher

**Status:** stable CPU assignment grouping is implemented. The dispatcher consumes the existing `RoutingResult` and creates a reusable expert-major plan. It does not run expert matrices, alter route weights, connect to `TransformerEngine`, or enable native MoE model inference. Qwen3 MoE and Mixtral remain provider-only.

## Purpose and public API

Files:

- `core/moe/moe_dispatch_plan.hpp`
- `core/moe/moe_dispatcher.hpp/.cpp`
- `tests/test_moe_dispatcher.cpp`

Public types and calls:

```cpp
struct MoeDispatchPlan {
    std::vector<std::size_t> expert_offsets;
    std::vector<std::uint32_t> token_indices;
    std::vector<std::uint32_t> route_slots;
};

struct DispatchScratch {
    std::vector<std::size_t> expert_counts;
    std::vector<std::size_t> expert_cursors;
};

bool build_dispatch_plan(
    const RoutingResult& routing,
    MoeDispatchPlan& output,
    DispatchScratch& scratch,
    std::string& error);

bool validate_dispatch_plan(
    const RoutingResult& routing,
    const MoeDispatchPlan& plan,
    std::string& error);
```

The plan is architecture-independent. `expert_offsets` has `expert_count + 1` entries. Expert `e` owns positions `[expert_offsets[e], expert_offsets[e + 1])`. `token_indices` and `route_slots` each have exactly `token_count * experts_per_token` entries. At plan position `i`, the token and original token-major route slot identify the source assignment. The route's weight and score remain in `RoutingResult` and are looked up through `route_slots` when a later executor needs them.

## Input layout and validation

The dispatcher expects the Step 2 fixed-top-K contract:

- `expert_indices`, `selected_scores`, and `routing_weights` contain exactly `T*K` elements;
- `token_offsets` contains `T+1` elements, with `token_offsets[t] == t*K` and final offset `T*K`;
- all expert IDs are less than `expert_count`;
- every selected score and routing weight is finite;
- `expert_count > 0` and `1 <= experts_per_token <= expert_count`.

Before it allocates output, the dispatcher checks multiplication and offset sizes for `size_t` overflow, then checks that token and route-slot indices fit `uint32_t`. It reports malformed input through `error`; invalid routing arrays are never interpreted as partial assignments. A failed build clears all output vectors so a previous plan cannot appear current. The input `RoutingResult` is const and remains unchanged.

For zero tokens, valid routing has empty assignment arrays and one token offset equal to zero. The output contains `expert_count + 1` zero expert offsets and empty assignment arrays. Experts receiving no assignments have equal adjacent offsets.

## Count, prefix-sum, scatter algorithm

1. **Count:** traverse each token-major route slot and increment that expert's count, checking count overflow.
2. **Prefix sum:** write exclusive expert offsets from the counts; the final offset must equal `T*K`.
3. **Scatter:** initialize per-expert cursors from the offsets and traverse tokens then route slots in ascending order. Write the token index and original route-slot index at that expert's next cursor.

Because source routes are traversed in ascending token/slot order and cursors advance monotonically, entries inside each expert group are stable. No score sorting, route weight copies, nested vectors, per-assignment allocations, or parallel scheduling are involved.

Time is `O(E + T*K)`. The plan occupies `O(E + T*K)`; reusable scratch occupies `O(E)`. Vector capacities in caller-owned scratch are retained for subsequent builds. The validator uses `O(E)` temporary cursors and one stable source traversal to verify the entire mapping: every slot is placed exactly once, under its source expert and token, in deterministic order.

## Correctness invariants

- Expert offsets begin at zero, are monotonic, and end at `T*K`.
- Each source assignment is represented exactly once.
- Each entry's expert is derived from its source route slot.
- Each entry preserves both its source token and its original route-slot index.
- Within an expert group, route slots preserve source traversal order.
- Empty groups have equal adjacent offsets.
- Route IDs, selected scores, and weights are never modified or copied into the plan.
- The dispatcher has no Qwen3, Mixtral, DeepSeek, or GPT-OSS branches.

## Tests

`tests/test_moe_dispatcher.cpp` covers the required hand-calculated 3-token/4-expert grouping and exact offsets/tokens/route slots; empty expert groups; zero tokens; one expert; imbalanced routing; invalid expert IDs; malformed lengths and token offsets; non-finite scores/weights; checked overflow and index conversion; repeated-build determinism; scratch capacity reuse; source immutability; and assignment conservation.

The public plan validator is tested against dropped/duplicated route slots, wrong source tokens, non-monotonic offsets, and wrong array lengths. The generated plan is also checked by reconstructing every token/expert assignment and proving each input route slot occurs once.

Windows Release validation with MSVC 19.44 and CUDA Toolkit 12.8:

- CPU-only Release build: passed.
- CPU-only CTest: **12/12 passed**, including router and dispatcher tests.
- CUDA-enabled Release build: passed.
- CUDA-enabled CTest: **15/15 passed**, including existing CUDA execution, attention, and KV transfer tests. The MoE dispatcher remains CPU-only; this is build compatibility evidence, not GPU MoE validation.
- No dispatch-only benchmark was added, so no performance benchmark result is claimed.

## Known limitations and Step 4 handoff

- This plan only groups assignment indices. It does not gather hidden rows, project expert weights, apply activation, multiply route weights, or aggregate outputs.
- No GGUF expert tensor mapping, expert memory manager, CUDA dispatcher, or model runtime integration is added.
- No dispatch-only performance benchmark is added in this step; complexity and scratch behavior are unit-tested, not benchmark claims.
- The `uint32_t` token and route-slot representation imposes a checked upper bound. Larger batches fail explicitly rather than truncate indices.
- `DispatchScratch` is caller-owned and must not be shared by concurrent builds without external synchronization.

**Next milestone:** Phase 14 Step 4 — CPU Expert Executor. It will consume this stable plan with validated expert tensor views and implement expert projections, activation, route-weighted aggregation, and numerical comparison against a scalar reference.

# 29  Implementation status

## A   Implemented in the working tree

| Capability | Implementation and evidence |
|---|---|
| Native dense validation | Qwen2 descriptor, validated metadata, tensors and operators. model_compatibility.cpp gates the main runtime |
| CPU inference | Packed rows, scalar and SIMD arithmetic, persistent worker pool and greedy or stochastic sampling in the main engine |
| CUDA execution | Resident layers, device activations, quantized projections and device attention. Separate CPU-only build |
| Host weight streaming | WeightStream double-buffered asynchronous file reads. Fixed dense cache, LRU for experts and hybrid FFN |
| Tiered KV | Mutable block metadata, contiguous and FlashKV storage, RAM, SSD, VRAM, eviction, restore and pinned asynchronous KV copies |
| Predictive KV | schedule and finish_prediction plus queue and event handling. Existing records confirm predictive SSD reads under pressure |
| CLI and local HTTP | Main generation, inspector, JSON and SSE. Windows socket server for the loaded model |

## B   Implemented with limitations

| Capability | Current limit |
|---|---|
| Dynamic GPU residency | Preview FFN projections use an LRU. The standard dense layer prefix remains fixed after loading |
| Weight lookahead | Predicts same-layer expert reuse and overlaps deterministic tile reads. Misses can waste I/O. No broad real MoE throughput validation |
| Hybrid experts | Grouped and numbered projection bindings, CPU routing and GPU FFN in the preview. CPU grouped executor is distinct. Single-file and architecture restrictions apply |
| MTP and sparse attention | Independent heads or history lookup verify serially. Sparse selection can change answers. They are separate experiments |
| Preview models | Small or generated cases for additional families. Image understanding requires a matching projector. Registry and HTTP parity remain incomplete |

Evidence: Status reflects source presence, not certification for all checkpoints. See core/native and the main registry.

# 30  Missing capabilities and priorities

## C   No complete implementation identified

- General prediction of which dense matrices can be omitted without changing the model. Next-tile reads still deliver the dense scan.

- A general pinned weight staging pool with independent asynchronous H2D streams, per-slot events and guaranteed overlap under load. KV already has separate pinned transfer machinery.

- A budget controller that globally optimizes hot weights, activations, KV, file-cache pressure and prefetch capacity using measured device pressure.

- Parallel verification of multiple speculative tokens with a documented committed KV boundary, rollback and trained model-specific MTP modules.

- Universal multi-architecture HTTP routing, general Qwen3-Next hybrid attention, continuous multi-user decode batching and durable cross-process KV sharing.

- Built-in image diffusion in the engine. The preview vision encoder is an image-to-embedding component.


## Recommended implementation order

| Priority | Action | Exit criterion |
|---|---|---|
| P0 | Fix lifecycle and input boundaries | Reload, early failure, disconnect and shutdown cases complete without stale pointers or stranded workers |
| P1 | Isolate residency effects | Equal-length cache sweeps with actual device and disk counters, fixed prompts and recorded clocks |
| P2 | Prototype weight overlap | Timeline confirms overlap and reuse fences. Numerical parity and safe handling of partial transfers |
| P3 | Improve expert scheduling | Real checkpoint traces, measured hit rate, smaller wasted payloads and lower tail latency than demand reads |
| P4 | Explore batched speculation | Greedy equivalence including EOS and mismatch tests. Net speedup after draft and verification costs |

These are engineering recommendations. They do not describe behavior already available in the audited build.


Evidence: Evidence basis / core/native/hybrid.hpp and multi_token.hpp / core/weights / backends/cuda / CMakeLists.txt


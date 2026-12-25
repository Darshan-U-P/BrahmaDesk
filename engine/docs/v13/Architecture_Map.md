# 1.3 execution dependencies

The existing working tree includes untracked native sources and modifications to FlashKV and FlashWeight. A Git revision alone cannot identify the baseline. The saved binaries in build/v13 and the benchmark manifests identify the controls.

| Entry | Model family or function | Execution chain |
|---|---|---|
| Dense CLI and Windows HTTP | Validated Qwen2 and Qwen3 dense layouts | GGUFFile → architecture detector, validator and operator registry → TransformerEngine → prefix reuse → prefill → forward_into → CPU pool or CUDA resident prefix and CPU tail → callback or SSE |
| Preview CLI | Qwen3 MoE and Mixtral, including numbered llama experts | Weights → Decoder → attention → feed → router → dispatch plan → Hybrid when streaming, otherwise StreamedExperts or direct packed expert projections |
| Preview CLI | Llama and Mistral dense | Decoder → standard attention → gated MLP, optionally Hybrid |
| Preview CLI | Phi, Gemma 2/3 | Fused or separate projections, model-specific RoPE, normalization and window logic in decoder.hpp and branches.hpp |
| Preview CLI | DeepSeek2 and GPT-OSS | MLA or attention sinks and custom gating in branches.hpp, outside the streamed SwiGLU path |
| Preview CLI | Mamba and SmolVLM subset | Recurrent step or vision projector and llama decoder |

Recognition is separate from execution eligibility. This map describes code paths, without certifying every checkpoint. The HTTP server does not call the preview CLI.

## Shared resources

GGUFFile opens a Windows mapping or a portable byte buffer. Tensor descriptors borrow it. Tokenizer reads metadata and selects BPE or score-based encoding. CPU projections use static row ranges, a caller slice and persistent workers. Quantized dot products fall back to row dequantization for extra types. The dense CUDA path keeps activations and a bounded batch workspace. Its quantized kernel assigns one warp per row, with eight-token tiles for K quants.

Hybrid owns the file reader, two staging slots, optional pinned pool, host projection cache, expert history and CUDA queue. A reader worker handles one pending tile. The compute owner observes completed transfers through events. The forecast worker must finish before demand uses its state. FlashKV uses KVBlockManager, MemoryTierManager, eviction, asynchronous SSD I/O, prediction and optional CUDA attention. StreamBudget accounts for host and device leases in the preview CLI.

## Measurement boundaries

The original comparison measured Bhrama through first selection and llama through prefill synchronization. The updated harness records both timestamps independently. The native CLI reports mapping, metadata, inclusive setup, tokenization, KV setup, prompt, first selection, subsequent intervals and request time. Lazy weight reads remain part of the operation that needs them. Dense metrics count actual sampled tokens and exclude the final cache-only forward from decode intervals. Cold startup, process lifetime and steady-state inference answer different questions.

# SSD weight streaming and selected expert loading

## Native execution

On 64-bit Windows, the GGUF mapping provides metadata, norms, embedding rows and the existing GPU-resident layer prefix. The new reader opens the same local GGUF for explicit range reads. It bypasses whole-file RAM prefetch. For remaining dense projections, including the vocabulary output, a persistent I/O thread reads the next group of complete rows while the current group runs through the existing CPU row kernels or CUDA GEMV. The two slots alternate. A read error or failed CUDA tile operation stops inference. CPU and CUDA builds retain the original path when streaming options are absent.

- `--weight-stream-mb N` allocates N MiB total for two host buffers. Choose 1 to 2048. Each row must fit in half the budget.
- `--weight-cache-mb N` optionally retains whole packed projections that fit, in encounter order. This avoids replacing them on every repeated dense scan. Default zero. This budget is additional to the staging buffers.
- `--weight-stream-cuda` reserves one additional half-budget device tile before choosing permanent GPU layers. CUDA must be available. This flag also works when no complete layer fits. Projection results return to host before the device slot is reused. Host reads can overlap compute. This implementation uses synchronous GPU transfers.
- FlashKV independently manages attention state. Its directory is separate from the read-only weight source. No second copy of the model is created.

Budgets cover payload buffers only. Account separately for metadata, embeddings, cached norms, thread scratch, activations, KV, CUDA workspaces, permanently offloaded layers and Windows file caching. CPU and GPU work can slow down sharply on long prompts because hybrid inference scans weights for each token. Use short prompts first. Streaming does not extend context length or bypass compatibility checks. The non-Windows GGUF loader still uses a full-file vector.

## Expert loading

The standalone `bhrama::moe::StreamedExperts` library binds separate `blk.L.ffn_{gate,up,down}_exps.weight` GGUF tensors in [input, output, expert] dimension order. It validates the dispatch plan, all three tensor extents, types, alignment of quantized rows and non-overlap before reading. Only experts with assigned tokens issue projection reads. Grouped tokens reuse each tile. An optional file-local LRU cache retains packed expert projections within a byte limit. CPU SwiGLU results are aggregated in original route order. The library uses one caller per instance.

The unit test builds a mixed Q8_0/FP32 GGUF. Two tokens share two selected experts out of three. Cold reads total 12,544 bytes. Six warm projection hits avoid rereading any selected weights when the cache fits. A smaller budget forces evictions. Tests cover invalid dimensions, truncation, row bounds, callback failure recovery and comparison with an independent reference within 1e-5 absolute error.

Qwen2.5-72B is dense. It cannot test MoE routing. Whole-model MoE integration, expert GPU execution, architecture-specific shared or fused expert layouts and real MoE checkpoint parity remain open. Architecture status is unchanged.

## Validation method

`benchmarks/weight_stream.py` runs the native binary on Windows and records a temporary logit trace beside the model, checks finiteness, and reports peak process working set and commit via GetProcessMemoryInfo. NVIDIA memory samples cover the whole device and can miss short peaks. Reader byte counts are logical payload bytes and include Windows cache hits. They do not measure physical disk traffic. Generation computes one further forward pass after sampling the last token. Wall time includes startup, prompt and that extra pass.

On Qwen2.5-0.5B-Instruct-Q4_K_M with prompt "The capital of France is", four greedy tokens were " Paris. It was". CPU streaming and hybrid streaming with one resident GPU layer both reproduced the corresponding unstreamed logit traces byte for byte. Switching the remaining GEMVs to CUDA tiles preserved the text. The maximum absolute logit difference from the one-layer hybrid baseline was 5.484e-5 with a 2 MiB staging budget and 64 MiB weight cache.

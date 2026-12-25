# BhramaEngine vs llama.cpp — Architecture Comparison

## Execution paths

| Area | BhramaEngine | llama.cpp |
|---|---|---|
| Weight loading | GGUF metadata and bounded projection reads through WeightStream in the tested hybrid path. | GGUF loader assigns tensors to backend buffers, with CPU mapping available. |
| CPU execution | Native C++ decoder and quantized CPU kernels with a persistent worker pool. | GGML CPU backend and native-optimized kernels. |
| CUDA execution | Quantized projection kernels and a weight copy pipeline, with FlashKV attention when enabled. | GGML CUDA backend executes operations assigned by its scheduler. |
| GPU residency | Budgeted projection cache with admission, eviction and tiled fallback. | Tensor placement at load time, including explicit CPU expert overrides in this experiment. |
| MoE | Native router selects experts and the hybrid path loads selected projections. | Qwen3 MoE graph uses build_moe_ffn and expert tensors. |
| SSD | WeightStream reads logical file ranges as needed. OS caching affects physical traffic. | This experiment uses mapped CPU weights. It does not configure a comparable predictive weight-streaming cache. |
| KV cache | FlashKV block storage with exact selection and optional prediction. | Backend KV buffers managed by llama context. |
| Allocation | Explicit weight, staging and KV budgets with separate device allocations. | GGML model, compute and KV buffers managed by backend allocation. |
| Synchronization | Worker events, copy pipeline fences and result dependencies. | Backend scheduler and explicit synchronization in the harness at token boundaries. |
| Scheduling | Single-token native forward passes, including prompt processing. | Prompt batching followed by single-token decode in the harness. |

## Source references

BhramaEngine paths include core/native/decoder.hpp, core/native/hybrid.hpp, core/weights/weight_stream.hpp and storage/bhrama_flash_kv/flash_kv.hpp. The native CLI and configuration are in core/native/cli.hpp. The upstream paths at the pinned commit include src/models/qwen3moe.cpp, src/llama-model.cpp, src/llama-context.cpp and ggml/src/ggml-cuda. The harnesses are in benchmarks/llamacpp_comparison.

## Practical observations and verification

1. The checkpoint exceeds GPU memory. Check the logged model buffers and device-wide VRAM before increasing offload.
2. Expert selection changes which weights are needed. Compare expert hit rates across diverse prompts.
3. A small host cache can miss repeatedly. Increase it in a separate controlled run and compare read bytes.
4. A larger GPU cache leaves less room for KV. Test both at the intended context length.
5. Logical reads can be served by Windows memory. Compare device counters before claiming SSD traffic.
6. The same file can have different cache states. Alternate engine order and record warm-up runs.
7. Bhrama's GPU cache can evict projections. Track evictions alongside token latency.
8. Fixed placement avoids repeated weight uploads for resident tensors. Compare load time and steady-state decode separately.
9. CPU-mapped weights use working set and file cache. Examine private bytes and system memory together.
10. Pinned staging helps transfers but consumes nonpageable memory. Measure transfer time and pinned allocations.
11. More parallel I/O can compete with compute. Compare queue wait and CPU utilization under realistic load.
12. The copy pipeline can overlap work only when dependencies permit. Inspect overlap and weight-gap counters.
13. Averages can hide stalls. Compare token P95 and per-read P95.
14. Prompt batching changes prefill behavior. Compare prefill and decode independently.
15. Different tokenization changes the amount of work. Inspect actual input counts and output IDs.
16. Greedy decoding can diverge after small numerical differences. Inspect first divergence and decoded text.
17. Temperature changes can affect GPU clocks. Record power and temperature with each run.
18. A desktop can consume VRAM during the run. Check device-wide telemetry and repeat under normal desktop use.
19. Separate processes include loading costs. Use wall time for startup experience and decode time for steady-state speed.
20. Exact KV memory grows with context. Repeat at longer contexts before extrapolating this short test.
21. Instrumentation has a cost. Compare a future minimally instrumented run before attributing the entire gap to kernels.
22. Ten pairs give limited confidence. Repeat with additional prompts and sessions before generalizing.

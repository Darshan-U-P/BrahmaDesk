# FlashWeight and FlashKV • 1.3 candidate

Windows uses one buffered ReadFile per normal tile with a bounded worker and reusable staging. The portable stream path remains. The first Windows handle sharing policy blocked the existing truncation test. Allowing shared writes restored that test. A truncated read must still fail. CPU cache admission can bypass churn. Direct mapped access is reported separately from streamed delivery. Device residency uses indexed hits and a bounded scan of 32 old entries for compatible reusable storage. This reduces search time but can reject a profitable admission.

## Full Qwen3 MoE case, 3072 MiB

| Measurement | Historical median | Candidate sample |
|---|---:|---:|
| Logical delivery, GiB | 63.185 | 78.208 |
| Weight uploads, GiB | 61.921 | 76.921 |
| Device-wide disk reads, GiB | 0.744 | 0.117 |
| GPU projection hit rate | 68.6% | 61.3% |
| GPU evictions | 66,050 | 59,931 |
| Buffered read P95, ms | 1.023 | 0.361 |
| Expert service P95, ms | 6.316 | 1.511 |
| Copy event sum, s | 41.740 | 9.077 |
| Projection event sum, s | 36.473 | 6.917 |

Candidate file read median 0.224 ms, queue wait P95 0.026 ms, weight dependency gap 8.563 s. Device events can overlap or include queue delays. Their sum does not measure concurrent execution or exclusively idle GPU time. Disk counters include unrelated processes. OS caching, hashing and Windows memory pressure affect physical traffic. Repeated logical offsets cannot establish repeated physical NVMe reads.

The increase in transfers is a regression. The next controlled test should vary victim search and prompt ordering independently at fixed capacity. Keep reuse and score-based admission separate in that experiment.

FlashKV retains causal exact attention. The CPU branch shares a key/value lookup across heads where score scratch fits the bounded path. The fallback avoids unbounded score storage. The 256-token experiment does not establish long-context SSD spilling or stable 8K VRAM. Storage, eviction, prediction and CUDA transfer tests cover separate components.
## Five-input FlashWeight replay

The [1.2 command](../../benchmarks/v13/fw12.jsonl) and [new replay](../../benchmarks/v13/fw13.jsonl) used the same prompt, six output tokens, six threads, 8 MiB staging, 512 MiB host and 2 GiB GPU with no FlashKV. The original reproduced full-mode decode was 0.504 tok/s. After one warm-up per policy, the median of three measured full-mode replays was 2.449 tok/s and residency mode 2.428 tok/s. Generated text matched the control throughout. The median GPU dependency gap fell from the single control's 2196 ms to 647 ms. The new full mode recorded 4,123 hits, 7,397 misses and 3,893 evictions, compared with 4,853 hits, 6,667 misses and 4,406 evictions. Fewer evictions did not guarantee fewer uploads. This replay includes the CPU placement fix and predates the final Q5_0 optimization.

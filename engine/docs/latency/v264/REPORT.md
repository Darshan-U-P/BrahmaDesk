# BhramaEngine 2.6.4 desktop latency study

These results describe the opt-in implementation measured before the subsequent MoE placement fixes. They are not performance claims for an installed release. See [desktop pairs](desktop.csv), [individual changes and 32-token checks](controls.csv) and [renderer timings](renderer.csv).

## What changed

The largest measured cost was the CPU-side weight reader and staging work across projections. It took 72.971 s of 125.479 s of prefill in the reference. Reading the same rows from the owned GGUF mapping eliminated nearly all of this explicit path, at the expense of a larger resident working set. Demand paging still costs time inside dot products. Physical SSD traffic was not measured.

The second change groups row work across selected CPU experts. Two thread pool submissions replace three per selected expert. Routing, per-row dot products, activation and weighted reduction order stay unchanged. The last change skips vocabulary logits for intermediate prompt positions and the unused forward pass after the output limit. It retains prompt KV and the final prompt logits. GPU routing and attention remain exact.

| Cumulative change, first five requests | Median TTFT (s) | Median decode (tok/s) |
|---|---:|---:|
| 2.6.3 reference | 9.781 | 2.264 |
| Mapped rows | 4.103 | 4.886 |
| Also group CPU experts | 3.681 | 6.153 |
| Also trim unused computations | 3.280 | 6.297 |

Each stage matched 40 reference token IDs. The incremental runs have limited repetitions. Keep BHRAMA_DESKTOP_LATENCY unset by default. Modes mapped, grouped and full are cumulative and only activate the engine changes on MoE weight streaming without explicit CUDA tiles or an additional projection cache. Full also reuses the native loopback HTTP client in the updated backend. Explicit host cache and CUDA tile configurations keep their previous execution path.

## Matched requests

Windows, i7-11800H, 32 GB RAM, 4 GB RTX 3050 Ti Laptop GPU, Qwen3-30B-A3B-Q4_K_M.gguf (18,556,685,824 bytes). Both sides used the packaged v1.0.14 backend and /api/chat/stream, an isolated data directory per process, 15 CPU threads, 20/48 layers on GPU, 2,048 context, CPU + RAM + SSD + GPU, 32 MiB staging, FlashKV with prefetch on and automatic prefill. The reference was instrumented 2.6.3. An unmodified release pilot returned the same text for the first three prompts. Its first response took 20.61 s to start.

The first 12 pairs comprised ten distinct requests plus two exact repeats in fixed order with eight greedy tokens each and reasoning budget off. Ten non-repeats all started faster. Prompts were 42–85 tokens after formatting. Each side processed 256 uncached input tokens in total. All 96 generated token IDs matched. Both 1,734-token attempts timed out at 118 s before the first output and are excluded. Background build activity overlapped the timeout attempts. **A full 2,048-token input has not been validated on this path.** A later combined source-backend run was interrupted after three cases and excluded. No clock or power lock was used. The Windows file cache was not flushed.

| Completed pairs, median ± sample SD | 2.6.3 | 2.6.4 full |
|---|---:|---:|
| Request to first SSE text (s) | 9.887 ± 8.265 | 3.298 ± 2.410 |
| Request to completion (s) | 13.548 ± 8.300 | 4.425 ± 2.480 |
| Uncached prefill (tok/s, 10 requests) | 2.102 ± 0.157 | 6.916 ± 0.461 |
| Engine decode (tok/s) | 2.100 ± 0.197 | 6.383 ± 0.875 |
| Median client interval (ms) | 468.75 ± 50.45 | 156.85 ± 18.77 |
| Per-request p95 interval (ms) | 582.99 ± 60.82 | 178.08 ± 23.27 |
| Engine CPU % | 12.79 ± 0.71 | 23.81 ± 2.02 |
| System CPU % | 25.98 ± 6.02 | 37.90 ± 3.05 |
| Device GPU % | 17.13 ± 3.01 | 31.10 ± 5.64 |

Decode uses seven intervals from first to last generated token. Nearest-rank p95 equals the maximum with seven intervals. Pooling all 84 client intervals gives 612.22 → 194.29 ms p95. Peak sampled engine RSS was 6.45 → 14.85 GiB, system RAM used 20.94 → 28.49 GiB and device-wide VRAM 3.687 → 3.671 GiB. CPU samples normalized to 16 logical processors and device NVML measurements were collected approximately every 250 ms. Peak GPU temperature was 79 → 80 °C in completed pairs. The candidate timeout reached 88 °C and 29.57 GiB system RAM. No process-specific VRAM attribution.

Backend launch to ready increased from 21.51 to 27.15 s in a single pair. GGUF load took 20.22 → 29.43 ms and engine initialization 203.74 → 238.12 ms. First prompt after readiness took 20.12 → 8.11 s to first text, then 9.78 → 3.21 s median warm. The exact repeats with the original backend were slightly slower to start (458 → 492 and 496 → 534 ms). An independent code prompt with 32 outputs took 43.67 → 12.61 s total and its repeat 16.86 → 4.50 s. All 64 IDs matched. The historic 5.823 tok/s CLI run used a different execution path and repeated input.

## Time attribution

| Host wall time across completed pairs | Reference prefill | Full prefill | Reference decode | Full decode |
|---|---:|---:|---:|---:|
| CPU expert work | 51.498 s (41.0%) | 9.071 s (23.9%) | 18.852 s | 2.932 s |
| Projections, normalization, attention and KV | 34.515 s (27.5%) | 11.153 s (29.4%) | 13.739 s | 4.050 s |
| Vocabulary output | 18.021 s (14.4%) | 0.200 s (0.5%) | 6.689 s | 0.888 s |
| GPU expert path | 15.235 s (12.1%) | 12.275 s (32.3%) | 5.009 s | 3.301 s |
| Routing | 6.145 s (4.9%) | 5.250 s (13.8%) | 2.426 s | 1.758 s |

Reader/staging time and cache waits overlap the rows above. CPU staging in decode fell from 26.905 s to 0.002 s. Synchronous GPU expert lookup/upload spans took 14.619 → 11.562 s in prefill and 4.790 → 3.072 s in decode. These include host blocking. Tokenization was 0.159 → 0.174 ms median. Sampling totaled 4.6 → 5.8 ms. The engine tail after the final sampled token fell from 505 to 0.39 ms median.

Expert hits/misses/evictions were 44,072/12,248/11,361 → 42,456/11,944/11,057. The hit rate stayed near 78% and no accepted expert prefetches were recorded. Logical expert H2D totaled 32.84 → 32.03 GiB with host copy-call time of 10.12 → 8.53 s. Tracked CUDA launches fell from 211,200 to 204,000. These are partial application counters. They do not measure overlap or physical bus utilization. KV lookups fell from 55,200 to 52,704. Attention wall time across phases fell from 9.02 to 4.49 s. No separate KV-only timing or independent evidence for a new eviction policy.

## Desktop and correctness checks

Playwright drove three new chats per side in a disposable Electron copy with instrumented backends. Click to first rendered text was 29.661 → 9.725 s for the greeting, 518 → 24 ms for the exact repeat and 10.387 → 3.384 s for a different question. Median request setup was 556 → 5.65 ms with local client reuse. First chunk to DOM took 1.6–5.7 ms. Each turn produced eight distinct renders, with 24/24 IDs matched. No renderer rewrite was warranted. File hashing took 25.01 → 23.30 s at launch. A cancelled 598-token prefill was followed by a fresh zero-prefix request in the same process with 8/8 matching tokens. Recovery through the next first token took 6.09 s including prefill.

The regression fixture compares sampled logits byte for byte and generated IDs using packed Q8_0 experts. Original test results were 23/23 CPU and 28/28 CUDA, plus 97 backend passes and three optional MiniLM skips. Loader rejection, quantization and HTTP checks also passed.

The scripts in [benchmarks/latency](../../../benchmarks/latency) use synthetic prompts and fresh directories. Run desktop.py with --profile, --exe and --mode off or full in separate runs. Use --cases hello,repeat,code,chat,question,medium,repeat_medium,math,sql,story,list,function to avoid the known timeout. Use analyze.py with a directory of matched traces and a new output directory. Generated token IDs are sensitive. Keep profiling disabled for ordinary chats.

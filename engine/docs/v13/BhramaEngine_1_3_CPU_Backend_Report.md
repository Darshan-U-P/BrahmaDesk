# CPU backend • 1.3 candidate

The [baseline](BhramaEngine_1_3_Profiling_Report.md) isolated unpacking and repeat weight visits. The hot path now decodes Q5_K scales per group and unpacks Q5_K and Q6_K codes with runtime-guarded AVX2 on Windows. Scalar decoding remains available. CPU and OS capability checks cover SIMD state. AVX-512 detection does not enable an AVX-512 kernel. Production MSVC code no longer depends on a global AVX2 target. The comparison harness targets this AVX2 machine. Portable compiler dispatch and older physical CPUs need separate validation.

The one-vector path uses ordered reduction for these decoded rows. Batch processing reuses expanded rows across prompt columns. The Qwen3 MoE attention output path transposes up to eight activations so a weight feeds adjacent independent accumulators. The last tile writes valid columns only. Router scoring takes a direct view for F32. Other router weights decode into contiguous storage. Static row ranges, caller participation and the existing generation barrier remain. The pool still runs fewer than 64 rows inline. No new machine-wide thread default or affinity policy was established.

## Median elapsed milliseconds, six CPU threads

| Real weight slice | Batch | Control | Candidate |
|---|---:|---:|---:|
| Q5_K attention output | 1 | 6.855 | 0.898 |
| Q5_K attention output | 8 | 6.642 | 0.468 |
| Q6_K attention V | 1 | 0.134 | 0.036 |
| Q6_K expert down | 1 | 0.091 | 0.032 |
| Q6_K expert down | 8 | 0.347 | 0.223 |

[Control](../../benchmarks/v13/isolated_base.csv) and [candidate](../../benchmarks/v13/isolated_gpu_tile.csv) use deterministic sine inputs and at most 1,024 rows, with negative repetitions excluded. CPU times include pool dispatch. A slice does not include router, file reads or KV attention. The raw sweeps include 1, 2, 4, 6 and 8 threads. See [application measurements](BhramaEngine_1_3_Benchmark_Report.md) for whole requests. Process thread CPU seconds include support threads. They cannot establish worker-only occupancy, cache misses or DRAM bandwidth.
## Q5_0 gate follow-up

The small Qwen2.5 Q4_K_M checkpoint uses a Q5_0 gate matrix. In the intermediate implementation, the SIMD flag still reached generic element decoding for this specific tensor, including repeated half-scale conversion. The dedicated AVX2 path now loads the FP16 scale once per 32 codes, extracts four groups of eight codes from 16 low bytes and four high-bit bytes, and subtracts 16 wherever the high bit is zero. The scalar decoder and original reduction order remain. Unaligned random rows with positive and negative scales are checked against the element reference.

Median milliseconds per gate GEMV for 4,864 rows × 896 columns. Each configuration warms up twice and times ten groups of twenty calls. Medians use the midpoint of the two middle samples. The CLI's built-in summary uses the upper middle sample. [Before](../../benchmarks/v13/dispatch.jsonl) · [After](../../benchmarks/v13/dispatch_q5.jsonl)

| Threads | Before | After | Concurrent tasks observed | Caller wait over 200 calls, ms |
|---|---:|---:|---:|---:|
| 1 forced scalar | 27.373 | 29.256 | inline | 0 |
| 1 SIMD enabled | 28.246 | 4.798 | inline | 0 |
| 2 | 14.903 | 2.664 | 2 | 11.2 |
| 4 | 8.482 | 1.365 | 4 | 11.4 |
| 6 | 5.762 | 0.929 | 6 | 16.0 |
| 8 | 5.716 | 0.749 | 8 | 18.3 |

The reference comparison reported zero maximum absolute error. At six threads all five helpers executed 200 tasks each with no invalid partitions. Helper work spanned 166–171 ms. Process CPU time averaged 5.58 cores including the caller. Caller wait fell from 94.8 to 16.0 ms, while its share remained material. The scheduler itself did not change. The scalar difference illustrates frequency and scheduling variability. The faster SIMD result does not extend to an untested ISA.

The [strict CPU control](../../benchmarks/v13/strict.jsonl) and [first optimized run](../../benchmarks/v13/final_dense.jsonl) used three timed generations each with no FlashKV GPU transfers. Median decode increased from 2.49 to 13.39 tok/s. This comparison isolates the CPU code change more closely than the original mixed-attention controls.

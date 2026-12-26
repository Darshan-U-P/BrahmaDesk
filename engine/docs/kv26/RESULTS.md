# BhramaEngine V2.6 Validation Results

For the native Qwen3 MoE decode comparison, per-layer timings and opt-in flags, see [V2.6.3 decode profiling and optimization](V2.6.3_DECODE_PROFILING_REPORT.md).

For the 2K-only native MoE optimizations, the 120-second benchmark limit and full-model comparisons, see [V2.6.2 2K profiling](V2.6.2_2K_REPORT.md).

**Status:** source and tests are implemented. Full-model 2K and 4K runs completed. The requested 8K full-model run was cancelled at the user's direction after 1 h 55 min without completing prefill; 8K acceptance is not met. Final build and CTest results are listed below.

> This page records the earlier V2.6 validation. For the newer V2.6.1 2K profiling and tuning comparison, see [V2.6.1 2K Full-Model Profiling Report](V2.6.1_2K_PROFILING_REPORT.md). A separate V2.6.1 4K attempt was stopped before completion and is not a benchmark result.

## Test machine

- Intel Core i7-11800H, 32 GiB RAM, Windows 11
- NVIDIA RTX 3050 Ti Laptop GPU, 4 GiB reported VRAM
- NVIDIA driver 621.01, CUDA 12.8
- Samsung NVMe system drive
- `D:\model\Qwen3-30B-A3B-Q4_K_M.gguf` (18,556,685,824 bytes)

## Changes under validation

- Read verified KV block payloads directly into the caller's pinned staging slot, removing the explicit payload vector and second copy.
- Allow independent SSD reads to overlap under a shared storage lock. Writes, deletes, reinitialization and shutdown retain exclusive access.
- Queue the host-to-device transfer from read completion on the dedicated CUDA stream, with a separate event per block and demand-side event waits.
- Add an opt-in adaptive read limit using recent queue/read samples, memory/upload pressure and measured prediction lead time. The default remains unchanged.
- Add logical SSD read timing/bytes and concurrent-read counters, plus benchmark token IDs, interval latency and process/system telemetry.

The exact KV demand path remains authoritative. The prediction path only supplies an immutable read-ahead replica; a miss or failed read falls back to exact demand. No attention math, weights, tokenizer or CUDA default changed.

## Full-model Qwen3 measurements

The 2K row below is a completed full-model pilot. It preceded the shared-reader change and had enough VRAM for its KV data, so it does **not** validate SSD KV prefetch.

| Context | Mode | Prefill tok/s | TTFT | Decode tok/s | Median token interval | P95 token interval | Peak process RAM | Peak VRAM | KV / expert / prefetch notes |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2,048 | Pipeline pilot | 2.423 | 845.27 s | 1.519 | 645.69 ms | 733.58 ms | 1.23 GiB | 0.85 GiB | 405.8 MiB KV in VRAM; no KV SSD reads, evictions or uploads; no prediction rate available |
| 4,096 | Adaptive, 512 MiB KV VRAM budget | 1.839 | 2,226.82 s | 0.248 | 3,932.45 ms | 4,556.80 ms | 1.37 GiB | 0.97 GiB | 11 output tokens; KV RAM 259 MiB, KV VRAM 512 MiB, KV SSD 0; expert GPU weight-cache hit ratio 33.35%; KV prefetch late/unused 0/0 |
| 8,192 | Adaptive, 512 MiB KV VRAM budget | Cancelled at 6,909 s | — | — | — | — | 1.38 GiB | 1.10 GiB | Prefill incomplete; 0 generated tokens, no throughput or KV counters; partial system-wide drive read delta 2.20 GB |
| 16,384 | — | Not run | — | — | — | — | — | — | Not attempted pending measured 8K runtime and memory use |

Both full-model runs generated and retained the requested 11 token IDs. At 4K, the 2,226.82-second prefill and 40.32-second decode phase are measured wall times; decode tok/s uses 10 inter-token intervals divided by decode time. The 4K run's recorded Windows `PhysicalDrive0` read delta was 1.25 GB, while weight-stream logical requested bytes were about 2.999 TB. These counters have different meanings: the process/model counters are not physical NVMe traffic, and the drive counter includes system activity and cache effects. Neither number is attributed solely to KV. Despite the 512 MiB KV VRAM cap, this run reported 0 KV SSD bytes and 0 evictions, so it does not establish SSD-backed KV behavior at 4K.

The 4K phase counters reported 1,275.64 s in grouped expert execution and 927.17 s in attention; these are engine phase counters and may overlap. The harness used a deterministic repeated token-ID pattern to guarantee the requested context length, not a natural prompt. The p95 token interval is the maximum of 10 measured intervals (nearest-rank p95), so it is a small-sample tail estimate. The full-model measurement is one exploratory run, not a 10-run distribution.

The 8K run was terminated at 6,908.71 s after the user asked to skip the remaining work. Its partial resource samples peaked at 1.376 GiB process working set and 1.099 GiB reported VRAM. Windows `PhysicalDrive0` increased by 2.20 GB across the machine, and the process read counter reached 4.77 TB; these are system-level and process-level counters, not KV-specific physical I/O. Since the engine did not finish prefill, no 8K decode throughput, TTFT, KV occupancy, expert hit rate or prefetch metrics are claimed.

## 8K synthetic KV working-set sweep

This is an isolated six-layer storage/attention test, not a full-model result. It uses 10 measured iterations after a warm-up per configuration and asserts exact output equality across modes. For 10 observations, the reported p95 uses the nearest-rank maximum.

| Mode / read limit | Median ms | Mean ms | Std. dev. ms | P95 ms | Mean evictions |
| --- | ---: | ---: | ---: | ---: | ---: |
| FlashKV baseline, limit 32 | 741.8 | 748.5 | 19.8 | 789.3 | 390.0 |
| Phase 5 lookahead, limit 32 | 722.9 | 723.4 | 22.5 | 773.3 | 390.0 |
| V2.6 pipeline, limit 8 | 692.6 | 682.3 | 33.9 | 722.8 | 353.2 |
| V2.6 pipeline, limit 16 | 605.9 | 613.9 | 32.6 | 677.8 | 316.4 |
| V2.6 pipeline, limit 24 | 546.4 | 541.2 | 59.4 | 608.8 | 286.0 |
| V2.6 pipeline, limit 32 | 458.0 | 464.1 | 31.0 | 519.4 | 262.0 |
| V2.6 pipeline, limit 48 | 497.6 | 512.8 | 68.0 | 636.4 | 262.0 |
| Adaptive, max 32 | 578.0 | 578.5 | 29.5 | 628.1 | 282.0 |

The fixed 32-read pipeline had the lowest median in this synthetic sweep. The adaptive mode did not beat it consistently. Fixed pipeline 32 reported 0 late blocks, 0 unused uploads and 0 transfer failures; measured file-read p95 was 1.27 ms, queue p95 8.50 ms, and average RAM-to-VRAM event time 0.22 ms. Shared-lock storage measurements show simultaneous reads and materially lower read service time than the prior serialized-read sweep. These results are sensitive to OS file caching and are not a full-model throughput claim.

## Test status

- CUDA build and CTest: **24/24 passed**.
- CPU-only build and CTest: **20/20 passed**.
- SSD concurrent-read assertion: passed (`peak_concurrent_reads >= 2`).
- Pipeline synthetic stress includes missing SSD files, fallback correctness, cache invalidation/reset, repeated initialization, budget checks and exact output equality.
- Synthetic pipeline benchmark output is exactly equal across tested modes; full-model token IDs were recorded for 2K and 4K, but no baseline token-parity comparison was run.
- MSVC builds succeeded with linker `LNK4098` runtime-library conflict warnings and CPU build `C4267` size-conversion warnings in existing native code.

## Remaining acceptance gaps

- Full-model 8K generation was cancelled before prefill completed; therefore 8K generation and long-context stability are not validated.
- Ten full-model iterations were not run: the completed 4K pass took 37 min 48 s, while the 8K pass had not completed prefill after 1 h 55 min. Full-model measurements are single-run exploratory results.
- 16K is not claimed supported by this validation.
- Windows counters do not provide per-model physical NVMe attribution, and hardware cache-miss/bandwidth counters were unavailable.
- Multi-request model inference, cancellation during a full-model request, and long-session unload/reload need separate stress runs; current tests cover storage cancellation/failure/reset paths, not all of those end-to-end scenarios.

## Raw data

- `benchmarks/kv26/concurrency_raw.log` — complete randomized synthetic sweep and pipeline counters.
- `benchmarks/kv26/concurrency.csv` — clean timed rows from that sweep.
- `benchmarks/kv26/full_2048_pipeline_pilot.json` — full 2K process and resource samples.
- `benchmarks/kv26/full_4096_adaptive.json` — completed 4K full-model telemetry and token trace.
- `benchmarks/kv26/full_8192_adaptive.json` — partial 8K resource samples and cancellation status; no completed inference result.
- `benchmarks/kv26/full_8192_cancelled_console.log` — progress log for the cancelled 8K attempt.

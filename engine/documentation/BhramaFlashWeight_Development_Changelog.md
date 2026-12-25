# BhramaFlashWeight development changelog

## 1.0

## Starting point

Branch codex/native-models, HEAD 51f2bf5eab6d0ee7c6ba035a77150b3b3b053924. The starting tree contained uncommitted changes to the engine, build definitions, FlashKV, native model code, tests, documentation and benchmark archives. Local pre-edit snapshots are under build/fw1. Neither the existing adaptive KV suite nor the archived comparisons were replaced.

## Development sequence

1. Inspected the GGUF mapping, packed row representation, weight reader and cache, model teardown, standard and hybrid projection consumers, CUDA default-stream GEMV, the KV event/transfer manager and existing integration fixtures. The original path already overlapped the next file read with the current tile callback.
2. Instrumented the original worker and upload path. Captured a serialized diagnostic run in [flashweight_baseline.txt](../benchmarks/flashweight_baseline.txt) and recorded the baseline report before implementing the alternate policies. The cyclic LRU trace motivated testing selective cache admission.
3. Added the bounded two-slot CUDA host pool, event ring and nonblocking copy stream. Reused the worker and original GPU mathematical kernels. Added fallback for allocation and setup failures and retained the original synchronous switch.
4. Added deterministic projection lookahead, rolling latency estimates, explicit request identity and deadlines. Added single-request replacement, outstanding-read reconciliation, duplicate suppression and demand ownership. Preserved existing route-history prediction, with cooperative skipping of unstarted projections after an actual expert route arrives.
5. Added dense GPU admission with separate host spill caching and bounded scratch bypass. Expert workloads keep recency replacement. Added combined host and device reservation checks for the hybrid CLI. Added a separate standard dense integration for staging and uploads only.
6. Added synthetic correctness, pressure and failure tests, the seven-policy paired driver, validation and reports. The paired runs use one benchmark binary throughout. A subsequent ownership guard for competing external reader callers, stricter explicit shared host reservations, expert-only demand signalling and standard CLI integration were validated separately from that timing run. No comparison mixes binaries.

## File inventory

| File | Change |
|---|---|
| BhramaEngine.cpp | Standard streamed CUDA options, staging and copy integration, owner cleanup on release and reload. |
| CMakeLists.txt | CUDA runtime header visibility for C++ consumers and a CPU/CUDA test target. |
| core/weights/weight_stream.hpp | Optional external staging, owner arbitration, read-ahead reconciliation, bounded repeat tracking, timing and occupancy. |
| core/weights/projection_cache.hpp | Read-only residency probe for predictive admission. |
| core/weights/flash_weight.hpp (new) | Mode parser, shared reservation guard, tile metadata and predictor. |
| core/weights/flash_weight_cuda.hpp (new) | Pinned allocation, event ownership, copy stream, scratch and host fences, measured timing intersections. |
| core/native/hybrid.hpp | Integrate the transfer pipeline, admission and bypass, expert budget and cooperative cancellation, profile output. |
| core/native/cli.hpp | Native policy flags, diagnostics and host/device reservation checks. |
| tests/test_flash_weight.cpp (new) | File, scheduler, ownership, host cache, allocation, DMA, event and lifetime fixtures. |
| tests/native_hybrid.py | Add all-mode Q8 expert comparisons, constrained device eviction, bypass and combined budget checks to the existing fixture. |
| benchmarks/flashweight_compare.py (new) | Write-once paired JSONL driver with private KV directories, trace validation and GPU condition snapshots. |
| benchmarks/flashweight_summary.py (new) | Validate trace parity, group completeness, limits and interval arithmetic. Render summary tables. |
| benchmarks/flashweight_baseline.txt and flashweight_1_0.jsonl (new) | Raw serialized diagnostic and paired measurements respectively. |
| documentation/BhramaFlashWeight_1_0_Technical_Report.md (new) | Architecture, controls, measurements, limits and validation. |
| documentation/BhramaFlashWeight_Benchmark_Report.md (new) | Baseline, controlled inputs, comparative results and interpretation. |
| documentation/BhramaFlashWeight_Development_Changelog.md (new) | This change record. |

No changes to GGUF tensor decoding, CUDA kernels, KV selection, model files, desktop components or sampling. No automatic commit or publication.

Final hardening also fences the copy and compute streams after a submission error and refuses further use of that failed pipeline instance. The final build reproduced the archived sync and full Llama traces and transfer counts. Four standard Qwen trace comparisons, all 20 CPU tests and all 23 CUDA tests passed. See the technical report for coverage limits.

## 1.1 · Pipeline and cache management

[Technical report](BhramaFlashWeight_1_1_Technical_Report.md) · [Benchmark report](BhramaFlashWeight_1_1_Benchmark_Report.md) · [Test evidence](../benchmarks/fw11_validation.txt)

| Files | Changes |
|---|---|
| core/weights/flash_weight_cuda.hpp | Skip the CPU fence only for immutable fixed-cache pointers, retire GEMV at its end event, probe staging readiness and track outstanding transfers. |
| core/weights/flash_weight.hpp | Add bounded reuse, recency, deadline and size scoring. |
| core/native/hybrid.hpp | Protect active expert epochs, defer uncertain reads, admit by reuse and reserve a row-aligned dense prefix in spare capacity. |
| core/memory/stream_budget.hpp and core/native/cli.hpp | Add scoped reservations, pressure counters and reporting for the native hybrid CLI. |
| core/kv_cache/kv_cache_storage.hpp and storage/bhrama_flash_kv/{flash_kv.cpp,prefetch_engine.cpp,prefetch_engine.hpp} | Share the session counters and track KV transfers through completion. |
| tests/test_flash_weight.cpp and tests/native_hybrid.py | Exercise capacity recovery, concurrent claims, shutdown, scoring and packed expert pressure. Make the synthetic fixture importable. |
| benchmarks/fw11.py, fw11_experts.py and fw11_summary.py | Add shuffled pairs, device and process sampling, trace checks, synthetic MoE comparison and report generation. |
| benchmarks/fw11_*.jsonl and fw11_to_v10.patch | Archive raw measurements including warm-ups, pilots and the pre-edit source reconstruction diff. |

The first ten paired full-mode comparisons showed median adjacent overlap of 51.21 ms versus 20.49 ms, with median host event waits of 4.62 ms versus 102.44 ms. Decode throughput medians were close. A separate mode sweep prompted a longer synchronous retest. The final adjustment increases the admission threshold when an incoming expert takes a large fraction of the cache. On a synthetic 512-wide workload this restored 27 demand hits and eliminated 117 evictions compared with the first 1.1 implementation. The fresh ten-pair Llama comparison measured 7.008 versus 7.147 tok/s at the median, with 33.45 versus 54.04 ms of adjacent overlap. No new default mode, extra stream, third buffer or model format was introduced. No model was downloaded or deleted.

## 1.2 · I/O measurements and expert host admission

[Real MoE report](BhramaFlashWeight_1_2_Report.md)

- Added bounded read, queue, staging, expert service and projection submission latency histograms.
- Added host cache hit, miss, eviction and admission bypass counters. The GPU expert path can bypass host admission after sustained misses and periodically probe for reuse.
- Avoided seeking between adjacent file reads.
- Added Windows whole-disk counter sampling, an aligned unbuffered read probe and a randomized comparison driver.
- Validated Qwen3-30B-A3B Q4_K_M against the native CPU reference. Three paired runs measured median decode rates of 0.493 and 0.568 tokens/s. Physical per-file read attribution and whole-GPU idle time remain unavailable.
- CPU and CUDA Release suites passed 20/20 and 23/23 respectively.

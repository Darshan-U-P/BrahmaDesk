# BhramaEngine CPU parallelization investigation

## Result

The measured multi-thread collapse came from the persistent worker pool's idle wait policy. After 2,048 spin iterations, each worker repeatedly called `sleep_for(50us)`. On this Windows host, that short sleep often woke much later than 50 microseconds. Each GEMV dispatch waited for its slowest worker, and inference dispatched GEMV 11,891 times. The wait-policy A/B test isolates this: removing caller yield barely changed latency, while removing worker sleeps or using atomic wait/notify dropped the 4/8-thread kernel medians by about 10x/8x.

The production pool now waits on the generation atomic and is notified on dispatch/stop. Worker count is captured by value when each worker starts, avoiding a concurrent `workers_.size()` read while `resize()` appends workers. This is a separate construction-time data-race fix found during the audit.

## Source audit

- CPU GEMV partitions independent output rows across the caller and persistent workers. Weight rows are traversed in GGUF row order; each worker writes a disjoint output range.
- CPU attention is serial. In the measured request it ran 1,692 times and used about 0.15–0.22 seconds total, versus 12,318–49,942 ms in GEMV. It is not the throughput bottleneck.
- No nested CPU parallelism was found in this inference path. Request processing is serialized by the engine lock.
- Full worker concurrency was observed for all multi-thread configurations after the fix. There were no invalid partitions. CPU utilization ranged from about 191% at 2 threads to 878% at 12 threads in the short diagnostic inference; Windows counters report utilization relative to one logical processor, so values above 100% are expected.
- No reliable memory-bandwidth or cache-miss hardware counter was available/collected. Memory bandwidth and cache contention are not established causes.

## Isolated Q4_K GEMV benchmark

Real model tensor `blk.0.ffn_gate.weight` (Q4_K, 11,008 x 2,048); fixed vector; 2 warmups and 7 measured repetitions. Medians:

| Kernel | Threads | Median |
|---|---:|---:|
| Scalar | 1 | 24.56 ms |
| AVX2/FMA | 1 | 4.42 ms |
| AVX2/FMA | 2 | 2.11 ms |
| AVX2/FMA | 4 | 1.95 ms |
| AVX2/FMA | 8 | 1.07 ms |

AVX2/FMA was about 5.6x faster than the scalar path at one thread. Comparing all output rows, maximum absolute difference was 2.51e-6 and RMS difference was 5.44e-7. Both kernels and CPU-only execution remain available.

In the wait-policy experiment on the same tensor, the original sleep policy had 15.40 ms (4 threads) and 15.61 ms (8 threads) median kernel time; atomic wait/notify measured 1.44 ms and 1.96 ms. Total caller wait across 27 dispatches fell from 380/398 ms to 4.3/6.2 ms. Disabling caller yield alone remained at 15.62/15.59 ms. The sleep policy recorded about 25–26 sleeps per worker for these 27 dispatches. This supports worker wake latency as the cause, rather than caller yield or useful-work imbalance.

## End-to-end sweep

Same model, prompt, CPU-only configuration, context 512, 64 generated tokens and five repetitions. The first table is the original baseline; the second is the build with the pool fix.

| Threads | Original mean tok/s | Original median tok/s | After fix mean tok/s | After fix median tok/s |
|---:|---:|---:|---:|---:|
| 1 | 1.37 | 1.39 | 0.88 | 0.89 |
| 2 | 1.24 | 1.24 | 1.52 | 1.49 |
| 4 | 0.67 | 0.31 | 2.20 | 2.18 |
| 8 | 0.26 | 0.26 | 3.00 | 2.96 |
| 12 | 0.25 | 0.25 | 3.36 | 3.30 |
| 16 | 0.26 | 0.25 | 3.31 | 3.32 |

There were five successful runs and no failures at every setting in the post-fix sweep. At 8 threads, mean decode throughput rose about 11.5x versus the earlier 8-thread mean; at 12 threads it rose about 13.4x. Four threads rose about 3.3x by mean (and about 7x against the anomalously low original median).

The post-fix one-thread mean is lower than the earlier one-thread mean (0.88 vs 1.37 tok/s). One thread does not dispatch work to pool workers, and the pool wait change cannot account for this difference. No clock/thermal sensor data was collected to explain it. Treat absolute one-thread comparison as unresolved. The 12-thread post-fix mean was highest; 16 threads slightly regressed, while 8 threads had the lowest post-fix variability (2.0% CV). No default thread count was hardcoded.

For this model and CPU, 8 threads is the steadier practical choice; 12 threads delivered the highest five-run mean, but its CV was 14.4%. Keep the setting configurable and benchmark the user's actual workload before selecting a process-wide default.

The original four-thread outlier (2.12 tok/s) is consistent with occasionally favorable worker wake timing: the old pool's delay was highly sensitive to when a worker woke relative to each dispatch. Per-run wake timing was not captured in that original benchmark, so this explanation remains supported but not proven for that particular run.

## Validation and files

- CPU-only build completed successfully.
- CTest: 8/8 passed.
- Full Q4_K GEMV scalar/AVX output comparison reported above; no existing dedicated CPU GEMV CTest was present.
- FlashKV and CUDA source/execution were not changed as part of the CPU fix. Existing separate CUDA/FlashKV workspace edits were left intact.

Code changes are in `BhramaEngine.cpp` and the diagnostics build wiring in `CMakeLists.txt`. Diagnostic scripts are `run_cpu_investigation.ps1` and `run_wait_policy_experiments.ps1` under this directory. The diagnostic-only targets are gated behind `BHRAMA_BUILD_CPU_DIAGNOSTICS=OFF` by default.

Artifacts:

- Original benchmark: `../cpu_thread_sweep/runs/20261216T144552Z_b3706694/report.md`
- Fixed benchmark: `thread_sweep_after_fix/20261216T185653Z_aa46c492/report.md` (raw runs, counters, summary and plots are beside it)
- Kernel, Windows performance counter and inference diagnostics: `runs/20261216T184937Z/summary.json`
- Wait policy A/B results: `runs/20261216T181040Z/wait_policy/results.csv`

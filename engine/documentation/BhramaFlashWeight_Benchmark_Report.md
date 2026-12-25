# FlashWeight 1.0 · baseline before optimization

Measured the unoptimized hybrid loading strategy with diagnostic timers enabled. Local Llama 3.2 1B Instruct Q4_K_M, prompt “The capital of France is”, 16 greedy outputs, 6 threads, MTP 1, 256 MiB GPU weight budget, 128 MiB RAM cache, 4 MiB double buffer and fixed FlashKV on with 1 MiB per tier. This single serialized diagnostic run is excluded from comparative timing.

| Observation | Measured value |
|---|---:|
| Logical requested and delivered FFN bytes | 9,751,756,800 each |
| Read calls / repeated exact ranges | 5,120 / 4,864 |
| Read service / queue / caller wait ms | 10,867.4 / 129.54 / 6,873.74 |
| Logical service throughput | 897 MB/s |
| Buffer allocation ms / occupied peak bytes / reuse | 1.04 / 4,193,280 / 5,118 |
| Pageable / pinned bytes | 4,194,304 / 0 |
| Worker read intersecting host callback ms | 4,137.73 |
| H2D bytes / calls / peak concurrent calls | 9,751,756,800 / 5,120 / 1 |
| H2D event / upload wall ms | 2,042.28 / 7,120.65 |
| Profile wait / GEMV event ms | 6,251.29 / 5,439.68 |
| RAM hits / GPU hits / GPU misses / evictions | 0 / 0 / 960 / 935 |
| GPU matrix cache high water bytes | 262,668,288 |
| Decode throughput | 0.594 tok/s |

The scan evicted almost one whole projection per miss. Both LRU tiers missed on every revisit. The synchronous default stream orders copies and GEMV. The callback overlap measures CPU wall time, not GPU concurrency. Physical NVMe reads and whole-device idle time were unavailable. Event-by-event barriers perturb this run. Use paired results for policy decisions.

## Seven-mode paired comparison

[Baseline output](../benchmarks/flashweight_baseline.txt) · [Raw trial data](../benchmarks/flashweight_1_0.jsonl) · [Run script](../benchmarks/flashweight_compare.py) · [Validator and table renderer](../benchmarks/flashweight_summary.py)

The synchronous row below uses the original admission policy and blocking upload API, with the common timing ring enabled. The first diagnostic run above uses the heavier, individually serialized sampler. It is excluded from the comparisons.

### Protocol

- Windows, Intel i7-11800H, 32 GB installed RAM, NVIDIA GeForce RTX 3050 Ti Laptop GPU with 4 GB VRAM, Samsung NVMe. The local Llama-3.2-1B-Instruct-Q4_K_M.gguf file was used without modification. The 256 MiB budget applies to GPU FFN weight storage and tile scratch. The model itself is smaller than the physical GPU. This tests constrained residency, not an out-of-system-RAM checkpoint.
- Each invocation uses the same prompt, five input IDs (791 6864 315 9822 374), 16 greedy output tokens, six threads, 4 MiB total staging, 128 MiB RAM projection capacity, MTP 1 and exactly 1 MiB each for KV RAM and VRAM. Fixed FlashKV prediction is enabled. The script runs fresh processes and private temporary KV trees. It samples GPU state before launching the engine. Windows file cache, concurrent GPU clients, thermal state, power and clock speed are uncontrolled.
- One warmup per mode is excluded. Each of three measured rounds runs all seven modes in rotated, alternating order. Equal-length comparisons use the same hybrid executable. The sample is small and the GPU is shared. Use within-round comparisons and traffic reductions alongside timing. This is not a clean-device throughput ceiling.
- Rates use 15 selection intervals divided by measured decode seconds. SD is sample standard deviation. Changes compare unrounded medians. Paired wins compare the matching synchronous trial in the same round. P50 and P95 pool the 45 measured intervals per mode and use nearest ranks. Wall time includes process startup, prefill, output and shutdown.
- Bytes and operations are per-run medians over prefill and decode. H2D excludes hidden state, KV, embeddings and other transfers outside FFN weight upload. A GPU hit is a demand projection found resident, regardless of its byte size. Evictions count whole matrices. Logical host file-read bytes can come entirely from Windows cache. No physical device bandwidth or cache-miss rate was measured.
- Times below are median cumulative milliseconds per run. Reader wait measures demand blocking inside the file worker wait. Host overlap intersects read service with the preceding consumer callback. It can include cache copies and waits. GPU overlap sums intersections of a copy event interval with the most recently submitted GEMV event interval. This is a conservative adjacent-operation measure. CUDA events include possible dispatch gaps and interference. They do not establish simultaneous instruction execution or SM occupancy.
- Stream wait spans the default-stream dependency on the weight copy. In synchronous mode it brackets the blocking transfer. In asynchronous modes it measures the residual stream wait after submission. Host fence measures waits on incomplete CUDA events including ring retirement. These are overlapping observations, not additive bottleneck components. Device-wide idle time is unavailable without a hardware trace. No idle time is inferred from API names.
- Memory figures are MiB. Peaks refer to tracked buffers, not process RSS or whole-device consumption. Host cache is maximum reported final occupancy. Slot reuse is an operation count. The three 4 MiB activation buffers, KV usage, OS file cache, CUDA runtime and context memory are separate.
- First-tile forecast metrics exclude within-matrix read-ahead. A useful request is matched by demand, including if still pending. A late tile was pending at the instant the caller needed it. A high useful fraction alone is not evidence of speedup.

### Reproduce from the engine root

    python benchmarks/flashweight_compare.py benchmarks/flashweight_new_run.jsonl 3
    python -X utf8 benchmarks/flashweight_summary.py benchmarks/flashweight_new_run.jsonl 3

Each destination is opened exclusively to protect existing archives. The driver expects the CUDA Release build under build/phase14_cuda and the model under D:/model.

| Mode | Median tok/s | Mean | Sample SD | vs sync | Paired wins | P50 ms | P95 ms | Wall s |
|---|---|---|---|---|---|---|---|---|
| sync | 0.600 | 0.598 | 0.026 | +0.00% | — | 1692.88 | 1893.81 | 34.14 |
| pinned | 0.674 | 0.660 | 0.079 | +12.31% | 2/3 | 1508.80 | 1824.66 | 29.91 |
| async | 0.668 | 0.704 | 0.067 | +11.34% | 3/3 | 1420.11 | 1705.67 | 30.14 |
| both | 0.677 | 0.723 | 0.097 | +12.69% | 3/3 | 1396.49 | 1691.15 | 29.42 |
| predict | 0.695 | 0.764 | 0.120 | +15.76% | 3/3 | 1374.72 | 1616.35 | 28.64 |
| residency | 0.755 | 0.768 | 0.033 | +25.79% | 3/3 | 1321.52 | 1393.20 | 24.31 |
| full | 0.921 | 0.966 | 0.185 | +53.35% | 3/3 | 1161.34 | 1430.01 | 21.75 |

| Mode | Read bytes | Read calls | Repeated | H2D bytes | H2D calls | GPU hits | Hit ratio | Evictions | RAM hits |
|---|---|---|---|---|---|---|---|---|---|
| sync | 9751756800 | 5120 | 4864 | 9751756800 | 5120 | 0 | 0.00% | 935 | 0 |
| pinned | 9751756800 | 5120 | 4864 | 9751756800 | 5120 | 0 | 0.00% | 935 | 0 |
| async | 9751756800 | 5120 | 4864 | 9751756800 | 5120 | 0 | 0.00% | 935 | 0 |
| both | 9751756800 | 5120 | 4864 | 9751756800 | 5120 | 0 | 0.00% | 935 | 0 |
| predict | 9751756800 | 5120 | 4864 | 9751756800 | 5120 | 0 | 0.00% | 935 | 0 |
| residency | 2265710592 | 1187 | 931 | 4761059328 | 2498 | 494 | 51.46% | 0 | 247 |
| full | 2265710592 | 1187 | 931 | 4761059328 | 2498 | 494 | 51.46% | 0 | 247 |

| Mode | Read service | Queue | Reader wait | Host overlap | H2D | GEMV | GPU overlap | Stream wait | Host fence |
|---|---|---|---|---|---|---|---|---|---|
| sync | 10061.90 | 115.12 | 6686.78 | 3543.56 | 1862.71 | 5987.20 | 0.00 | 1970.47 | 3169.02 |
| pinned | 10210.70 | 120.90 | 6812.11 | 3524.91 | 1265.57 | 5765.10 | 0.00 | 1442.33 | 2955.90 |
| async | 10150.60 | 111.12 | 8191.74 | 2153.13 | 1650.00 | 240.97 | 4.07 | 345.46 | 1827.55 |
| both | 10135.80 | 104.77 | 8943.21 | 1361.00 | 1013.69 | 309.39 | 3.53 | 627.60 | 1952.71 |
| predict | 9571.91 | 90.83 | 6262.73 | 1357.68 | 998.35 | 329.07 | 4.43 | 920.61 | 2942.59 |
| residency | 2371.43 | 40.47 | 2076.08 | 163.15 | 495.25 | 1835.96 | 1.16 | 14240.30 | 12229.30 |
| full | 2381.09 | 23.59 | 2137.53 | 146.02 | 622.19 | 1967.71 | 17.23 | 6702.55 | 5707.63 |

| Mode | Pinned | Pageable | Staging peak | RAM cache | Device scratch | GPU cache peak | GPU weight peak | Slot reuse |
|---|---|---|---|---|---|---|---|---|
| sync | 0.00 | 4.00 | 4.00 | 125.25 | 2.00 | 250.50 | 252.50 | 5118 |
| pinned | 4.00 | 0.00 | 4.00 | 125.25 | 2.00 | 250.50 | 252.50 | 5118 |
| async | 0.00 | 4.00 | 4.00 | 125.25 | 2.00 | 250.50 | 252.50 | 5118 |
| both | 4.00 | 0.00 | 4.00 | 125.25 | 2.00 | 250.50 | 252.50 | 5118 |
| predict | 4.00 | 0.00 | 4.00 | 125.25 | 2.00 | 250.50 | 252.50 | 5118 |
| residency | 4.00 | 0.00 | 4.00 | 125.25 | 2.00 | 250.50 | 252.50 | 1185 |
| full | 4.00 | 0.00 | 4.00 | 125.25 | 4.00 | 250.50 | 254.50 | 1185 |

| Mode | Attempts | Accepted | Useful | Late | Unused | Cancelled | Duplicate hints | Next tiles | Late tiles |
|---|---|---|---|---|---|---|---|---|---|
| predict | 1256 | 960 | 960 | 13 | 0 | 0 | 296 | 4160 | 4160 |
| residency | 268 | 219 | 219 | 165 | 0 | 0 | 49 | 968 | 968 |
| full | 268 | 219 | 219 | 163 | 0 | 0 | 49 | 968 | 968 |

Pre-launch telemetry across measured trials

- Free VRAM (MiB) ranged from 859 to 984.
- Board power (W) ranged from 26.73 to 34.91.
- GPU temperature (°C) ranged from 88.03 to 89.
- GPU use (%) ranged from 75 to 99.

## Interpretation

The strongest result is lower data movement. The two residency modes eliminated the 935 whole-matrix GPU evictions per run observed with LRU. GPU demand hits rose from zero to 494 of 960. An additional 247 host cache hits avoided file reads. Logical read payload fell 76.77%, repeated ranges fell 80.86% and uploaded payload fell 51.18%. Those byte counts were stable across the comparison. Prediction alone did not change them.

Full improved median decode from 0.600 to 0.921 tok/s (+53.35% using unrounded values), with three wins in three paired rounds. Paired sync/full rates were 0.571/1.169, 0.600/0.808 and 0.624/0.921 tok/s. Median wall time fell from 34.14 to 21.75 seconds. Full was also the most variable mode. Residency alone had lower P95 latency than full (1,393.20 versus 1,430.01 ms) and materially lower speed variance. The device was already busy before each measured run. Do not apply these absolute speeds or the percentage gain to an idle GPU, different budgets or larger models.

Full has measurable adjacent copy/GEMV overlap (17.23 ms median) but that interval explains little of the wall-time change. GPU stream dependency intervals rose from 1,970.47 to 6,702.55 ms and host event waits from 3,169.02 to 5,707.63 ms. Residency alone waited even longer on both. The eviction-free path uses additional tiled launches, and the current host-cache copy fence is conservative. GPU clock intervals also include scheduling delays on this shared device. Event times cannot be treated as exclusive kernel or DMA service times. The reader wait fell from 6,686.78 to 2,137.53 ms. No evidence establishes that the GPU itself was idle throughout any wait.

Full used all 219 median accepted matrix hints but 163 were still pending when demanded. All 968 median subsequent tile reads were pending at the next callback boundary. A worker can hide part of a read without finishing by that boundary. Counting matched predictions as fully hidden latency would misstate the result. There was no stale-work cancellation in this deterministic dense workload. Cancellation and error paths were tested separately.

The common archive contains 28 runs (7 warmups, 21 measured). The validator checked identical prompt IDs, greedy IDs, output text, length and stopping behavior, as well as budget arithmetic and event-path activation. No run emitted EOS early. Model weights were unchanged. The evidence supports offering full as an option for a constrained sequential scan. Keep the original default pending a longer idle-GPU test and sparse-expert measurements.

## Final build check

The timed archive was frozen before finalizing concurrent caller protection, the exceptional CUDA failure guard, shared-limit validation, expert cancellation and the separate standard CLI path. The final Release build was checked again with the archived sync and full arguments. Both reproduced the text, token trace, logical bytes, read count, upload bytes, GPU hits and misses, evictions and kernel counts. These two checks were excluded from timing statistics. The seven-mode timing matrix was not repeated after those changes.

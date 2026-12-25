# BhramaFlashKV 2.0 · Adaptive predictive SSD prefetching

## Decision

Keep the fixed policy available and leave defaults unchanged. Full mode lowered the fraction of late predictions and reduced the median measured demand wait in both longer workloads. It did **not** beat fixed median decode speed in any of the three workloads. The largest full-policy gain against disabled prediction was 2.91% at 640 MiB and 48 tokens. Fixed gained 3.94% there. Three rounds are too few to resolve small effects confidently.

## From a layer visit to an attention read

The original storage owner maps layer and aligned token start to a KV block. A block can reside on the GPU, in host memory or in its own checksummed BFKV file. The admission loop polls outstanding predictions before walking the next layer's completed history. It skips the current writable block. A managed SSD request returns a validated payload, which can wait in the scheduler until host capacity exists. A RAM block can be copied through a pinned buffer to a device allocation. A demand miss still uses synchronous restoration or the existing transfer path. The fixed loop defaults to one layer, four in-flight requests and 8 MiB each of configured RAM and VRAM prefetch budget.

The extension runs inside that same loop. The decoder still determines the exact blocks required by attention. Reuse scores never mask keys, change logits, select experts or draft tokens. The preview CLI calls schedule once per decoder layer. The main TransformerEngine also passes its existing selection and decode context. The benchmarks use exact attention in the native hybrid preview path.

1. Record the time between consecutive layer visits within the same token. Keep an exponential moving average per layer and a global fallback. For a valid sample, the new mean is 0.8 times the previous mean plus 0.2 times the sample. Ignore nonpositive, nonfinite and minute-long outliers.
2. Estimate load time from the async read average, host restoration average and applicable per-block CUDA H2D event time. Before the first async read, use the measured synchronous restore estimate. The initial layer fallback is the configured fixed depth. Once a layer estimate exists, compute H = ceil((load + margin) / layer time). Clamp to the configured bounds, remaining layers and effective slots. No complete historical block means no lookahead.
3. Bound admission by the request cap, prefetch bytes and RAM capacity with demand headroom. Occupied workers and queue depth can shut admission off. A backlog or lack of free RAM limits speculation to two slots. VRAM checks reserve room for demand. Under saturation the existing near-layer exchange can demote an unpinned cold victim outside the horizon when host headroom permits. The new paths reserve additional host space for the layer history before that exchange.
4. For distance d, set the consumption estimate to the current time plus d times estimated layer duration. Rank deadline candidates by earliest latest-start time, equivalent to smallest slack (deadline minus now minus estimated load). Prefer higher confidence on ties and then block ID at admission or submission ID in the scheduler. Reuse a reserved vector capped by free slots. The existing three queues service runnable ordinary requests first, respecting their priority and order. Deadline requests leave a queue slot for ordinary traffic when capacity exceeds one. A running read is never preempted. Synchronous demand may still wait on the SSD backend mutex.
5. Full mode uses 1,024 direct-mapped records keyed by physical block ID plus per-layer samples and access counts. A collision resets the slot. Frequency is uses / (uses + 1), recency is 1 / (1 + intervening accesses / layer count) for seen blocks and zero otherwise. Progression is 1 / d. Confidence is their normalized weighted sum. Hit, late and observed tier-transition counts are diagnostic. The other new policies use 1 / d. Fixed has no confidence or deadline estimate.
6. Cancel stale full-mode work after token changes, skipped layers or horizon contraction. Queued reads are removed under the scheduler mutex. Running reads are marked for discard and reaped only on completion. Discarding a completed payload leaves the original SSD record intact. A CUDA transfer retains its source reference and both allocations through event completion. Only then can the device result be discarded or handed to the storage owner. External references prevent cancellation. Published blocks follow normal ownership and eviction. Shutdown requests cancellation and drains remaining operations before tearing down the managers.

The storage lock serializes cache ownership. The prediction transition lock serializes polling, cancellation and promotion and permits same-thread callback re-entry. I/O workers own their payloads and never modify the tier map. Admission buffers and history are bounded. Individual requests still use the existing entry map, worker payload and backend validation buffer. The saturation path still takes an LRU snapshot. The implementation does not promise allocation-free operation.

**Why there are no batched reads.** Each ID has a separate file, header and payload. No verified combined byte range exists. Every successful read still validates magic, identity, format, size and checksum before copying. Batch count is zero and a nonempty stream has one block per read.

## Controls and reproduction

Use --kv-prefetch off for the disabled baseline. With --kv-prefetch on, --kv-policy accepts fixed (default), adaptive (variable horizon), deadline (fixed horizon with slack ordering), combined (both) and full (both plus history and stale-work cancellation). The four new modes share pressure guards and candidate admission, so comparisons against fixed include that change. Basic queued cancellation on shutdown and existing demand arbitration remain available across policies.

Both CLIs accept --kv-min 1, --kv-max 6, --kv-margin-ms 5, --kv-frequency 0.25, --kv-recent 0.25 and --kv-progression 0.5. Layer options take integers from 1 to 64. Minimum must not exceed maximum. Margin and weights accept finite values from 0 to 10000. All-zero weights disable the confidence tie break. The main CLI retains --kv-prefetch-lookahead, --kv-prefetch-max-inflight, --kv-prefetch-ram-mb, --kv-prefetch-vram-mb and --kv-prefetch-stats. The native preview uses --bench-flash.

From the engine root with the two existing Visual Studio build trees, use the following PowerShell commands. Choose a fresh output path for each comparison.

    cmake --build build/phase14_cpu --config Release --parallel 4
    cmake --build build/phase14_cuda --config Release --parallel 4
    ctest --test-dir build/phase14_cpu -C Release --output-on-failure
    ctest --test-dir build/phase14_cuda -C Release --output-on-failure
    python benchmarks/adaptive_compare.py benchmarks/another_run.jsonl 3
    python -X utf8 benchmarks/adaptive_summary.py benchmarks/another_run.jsonl 3

## Measurement protocol

The [paired driver](../benchmarks/adaptive_compare.py) extends the [archived comparison](../benchmarks/flash_compare.md). The [raw JSONL](../benchmarks/flash_adaptive_v2.jsonl) contains flags, prompt IDs, selected IDs, EOS, text, intervals and counters. The [summary script](../benchmarks/adaptive_summary.py) verifies group completeness and recomputes these tables.

- Machine reported an i7-11800H, about 32 GB system RAM, RTX 3050 Ti Laptop with 4,096 MiB and driver 621.01, and Samsung MZVL4512HBLU NVMe on D.
- Model D:/model/Llama-3.2-1B-Instruct-Q4_K_M.gguf. Prompt “The capital of France is” produced five input IDs. Six CPU threads, 4 MiB streamed weight staging, 128 MiB host weight cache, 640 or 256 MiB expert VRAM budget, 1 MiB each for KV RAM and KV VRAM, MTP 1. All runs reported CUDA kernel execution and restorations.
- Each configuration had one warmup round and three measured rounds. Every round visited all six modes in rotated, alternating order with fresh processes and private KV directories. Windows file cache, clocks, GPU power and thermal conditions were uncontrolled. Earlier development trials were excluded. This measures logical read traffic, not physical NVMe activity.
- The historical off / fixed medians were 14.925 / 14.031, 10.481 / 10.677 and 1.828 / 1.828 tok/s respectively. These are separate historical runs. The tables below use contemporaneous measurements only.
- Each speed is (N − 1) divided by seconds between first and last token selection. SD is sample standard deviation across runs. Percent changes compare unrounded medians. Wins compare paired runs. P50 and P95 are nearest-rank pooled inter-token intervals. First byte and process wall duration are medians including startup.
- Σ denotes a sum over three measured runs. Read bytes count validated KV payloads across demand and speculative reads, excluding headers, writes and streamed model weights. Spec reads count successful predictive SSD reads. Accepted includes RAM-to-GPU predictions. Useful and late share the accepted denominator and can overlap. Late means demand required a blocking poll, including waiting for RAM even after I/O completion. Wasted bytes cover evictions before use and discarded completed results.
- Demand ms is median cumulative time inside synchronous SSD restores and demand reconciliation of pending predictions, excluding unrelated eviction work and ordinary H2D transfers. Read ms is median cumulative time inside the locked backend read routine. Queue ms measures summed enqueue-to-start delays per run, shown as a median. These times overlap and should not be added.
- Horizon and confidence show means of per-run means. Pressure counts admission refusals including candidate displacement. Estimated misses count negative slack at admission. Observed misses count successful predictions first seen ready after the forecast deadline. They include polling delay. Timed is the number with a usable deadline. Peak queue and staging are maxima. Staging counts logical outstanding reservations, including completed unconsumed entries. RAM and VRAM are median final KV usage, and weight peak is maximum GPU cache occupancy. None measures whole-process memory.

## Measured results

### 640 MiB weight budget · 16 tokens

| Mode | Median | Mean | SD | vs off | vs fixed | Wins vs fixed | P50 ms | P95 ms | First byte s | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| off | 13.974 | 14.008 | 0.136 | +0.00% | +1.09% | 2/3 | 69.42 | 105.91 | 0.765 | 1.954 |
| fixed | 13.823 | 13.873 | 0.235 | -1.08% | +0.00% | — | 65.20 | 109.58 | 0.738 | 1.943 |
| adaptive | 13.829 | 13.859 | 0.260 | -1.04% | +0.04% | 2/3 | 67.73 | 103.64 | 0.756 | 1.954 |
| deadline | 14.160 | 14.268 | 0.581 | +1.33% | +2.44% | 2/3 | 64.83 | 100.69 | 0.739 | 1.913 |
| combined | 14.215 | 13.984 | 0.536 | +1.72% | +2.83% | 2/3 | 65.78 | 103.67 | 0.745 | 1.912 |
| full | 13.557 | 13.634 | 0.277 | -2.98% | -1.92% | 0/3 | 69.20 | 106.30 | 0.772 | 1.997 |

| Mode | Read bytes Σ | Spec reads Σ | Accepted Σ | Useful | Late | Wasted B Σ | Cancelled Σ | Demand ms | Read ms | Queue ms |
|---|---|---|---|---|---|---|---|---|---|---|
| off | 15728640 | 0 | 0 | — | — | 0 | 0 | 27.80 | 26.59 | 0.00 |
| fixed | 15728640 | 0 | 39 | 100.0% | 0.0% | 0 | 0 | 28.74 | 27.24 | 0.00 |
| adaptive | 15728640 | 0 | 39 | 100.0% | 0.0% | 0 | 0 | 27.54 | 26.03 | 0.00 |
| deadline | 15728640 | 0 | 39 | 100.0% | 0.0% | 0 | 0 | 28.18 | 26.84 | 0.00 |
| combined | 15728640 | 0 | 39 | 100.0% | 0.0% | 0 | 0 | 27.96 | 26.61 | 0.00 |
| full | 15728640 | 0 | 39 | 100.0% | 0.0% | 0 | 0 | 28.15 | 26.81 | 0.00 |

| Mode | H mean / max | Confidence | Pressure Σ | Est / observed / timed Σ | Peak queue | Staging KiB | RAM / VRAM KiB | Weight peak MiB |
|---|---|---|---|---|---|---|---|---|
| off | 0.00 / 0 | 0.00 | 0 | 0 / 0 / 0 | 0 | 0 | 960 / 1024 | 465.0 |
| fixed | 1.00 / 1 | 0.00 | 135 | 0 / 0 / 0 | 0 | 128 | 960 / 1024 | 465.0 |
| adaptive | 2.79 / 4 | 1.00 | 378 | 0 / 0 / 39 | 0 | 128 | 960 / 1024 | 465.0 |
| deadline | 1.00 / 1 | 1.00 | 135 | 0 / 0 / 39 | 0 | 128 | 960 / 1024 | 465.0 |
| combined | 2.76 / 3 | 1.00 | 373 | 0 / 0 / 39 | 0 | 128 | 960 / 1024 | 465.0 |
| full | 2.76 / 3 | 0.84 | 373 | 0 / 0 / 39 | 0 | 128 | 960 / 1024 | 465.0 |

### 640 MiB weight budget · 48 tokens

| Mode | Median | Mean | SD | vs off | vs fixed | Wins vs fixed | P50 ms | P95 ms | First byte s | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| off | 9.655 | 9.802 | 0.262 | +0.00% | -3.79% | 1/3 | 104.05 | 146.14 | 0.768 | 5.750 |
| fixed | 10.035 | 9.897 | 0.274 | +3.94% | +0.00% | — | 104.04 | 134.81 | 0.766 | 5.604 |
| adaptive | 9.594 | 9.625 | 0.107 | -0.64% | -4.40% | 1/3 | 107.30 | 148.52 | 0.768 | 5.802 |
| deadline | 9.827 | 9.854 | 0.385 | +1.77% | -2.08% | 1/3 | 107.14 | 134.28 | 0.742 | 5.646 |
| combined | 9.938 | 9.921 | 0.060 | +2.93% | -0.97% | 1/3 | 106.70 | 131.86 | 0.786 | 5.641 |
| full | 9.936 | 9.854 | 0.163 | +2.91% | -0.99% | 1/3 | 107.11 | 130.60 | 0.754 | 5.601 |

| Mode | Read bytes Σ | Spec reads Σ | Accepted Σ | Useful | Late | Wasted B Σ | Cancelled Σ | Demand ms | Read ms | Queue ms |
|---|---|---|---|---|---|---|---|---|---|---|
| off | 286261248 | 0 | 0 | — | — | 0 | 0 | 524.18 | 502.02 | 0.00 |
| fixed | 286261248 | 1881 | 1920 | 100.0% | 46.4% | 0 | 0 | 546.73 | 537.57 | 31.99 |
| adaptive | 286261248 | 1451 | 1490 | 100.0% | 31.8% | 0 | 0 | 519.43 | 544.53 | 51.40 |
| deadline | 286261248 | 1380 | 1419 | 100.0% | 33.4% | 0 | 0 | 517.67 | 547.27 | 27.23 |
| combined | 286261248 | 1458 | 1497 | 100.0% | 31.7% | 0 | 0 | 490.98 | 517.94 | 50.40 |
| full | 286261248 | 1457 | 1496 | 100.0% | 31.7% | 0 | 0 | 493.06 | 520.78 | 47.11 |

| Mode | H mean / max | Confidence | Pressure Σ | Est / observed / timed Σ | Peak queue | Staging KiB | RAM / VRAM KiB | Weight peak MiB |
|---|---|---|---|---|---|---|---|---|
| off | 0.00 / 0 | 0.00 | 0 | 0 / 0 / 0 | 0 | 0 | 960 / 1024 | 465.0 |
| fixed | 1.00 / 1 | 0.00 | 690 | 0 / 0 / 0 | 3 | 320 | 960 / 1024 | 465.0 |
| adaptive | 2.01 / 3 | 0.97 | 3250 | 0 / 1239 / 1490 | 4 | 320 | 960 / 1024 | 465.0 |
| deadline | 1.00 / 1 | 1.00 | 1107 | 0 / 1196 / 1419 | 3 | 192 | 960 / 1024 | 465.0 |
| combined | 2.02 / 4 | 0.97 | 3263 | 0 / 1196 / 1497 | 4 | 320 | 960 / 1024 | 465.0 |
| full | 2.01 / 3 | 0.79 | 3252 | 0 / 1163 / 1496 | 4 | 320 | 960 / 1024 | 465.0 |

### 256 MiB weight budget · 32 tokens

| Mode | Median | Mean | SD | vs off | vs fixed | Wins vs fixed | P50 ms | P95 ms | First byte s | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| off | 1.980 | 1.978 | 0.016 | +0.00% | +0.07% | 1/3 | 497.83 | 576.63 | 2.332 | 18.086 |
| fixed | 1.978 | 1.979 | 0.003 | -0.07% | +0.00% | — | 502.48 | 578.11 | 2.338 | 18.124 |
| adaptive | 1.972 | 1.963 | 0.017 | -0.39% | -0.32% | 0/3 | 504.58 | 582.09 | 2.325 | 18.290 |
| deadline | 1.950 | 1.950 | 0.016 | -1.50% | -1.43% | 0/3 | 507.02 | 585.80 | 2.326 | 18.340 |
| combined | 1.965 | 1.967 | 0.011 | -0.78% | -0.70% | 0/3 | 505.07 | 584.92 | 2.334 | 18.213 |
| full | 1.972 | 1.980 | 0.023 | -0.42% | -0.34% | 1/3 | 500.63 | 577.29 | 2.333 | 18.170 |

| Mode | Read bytes Σ | Spec reads Σ | Accepted Σ | Useful | Late | Wasted B Σ | Cancelled Σ | Demand ms | Read ms | Queue ms |
|---|---|---|---|---|---|---|---|---|---|---|
| off | 125829120 | 0 | 0 | — | — | 0 | 0 | 259.46 | 242.19 | 0.00 |
| fixed | 125829120 | 345 | 384 | 100.0% | 44.5% | 0 | 0 | 258.97 | 258.15 | 4.75 |
| adaptive | 125829120 | 264 | 303 | 100.0% | 29.7% | 0 | 0 | 246.60 | 256.80 | 3.98 |
| deadline | 125829120 | 264 | 303 | 100.0% | 29.7% | 0 | 0 | 248.02 | 257.65 | 3.87 |
| combined | 125829120 | 264 | 303 | 100.0% | 29.7% | 0 | 0 | 249.41 | 256.58 | 3.58 |
| full | 125829120 | 264 | 303 | 100.0% | 29.7% | 0 | 0 | 243.71 | 254.16 | 3.78 |

| Mode | H mean / max | Confidence | Pressure Σ | Est / observed / timed Σ | Peak queue | Staging KiB | RAM / VRAM KiB | Weight peak MiB |
|---|---|---|---|---|---|---|---|---|
| off | 0.00 / 0 | 0.00 | 0 | 0 / 0 / 0 | 0 | 0 | 960 / 1024 | 250.5 |
| fixed | 1.00 / 1 | 0.00 | 690 | 0 / 0 / 0 | 2 | 256 | 960 / 1024 | 250.5 |
| adaptive | 1.00 / 1 | 1.00 | 771 | 0 / 179 / 303 | 2 | 192 | 960 / 1024 | 250.5 |
| deadline | 1.00 / 1 | 1.00 | 771 | 0 / 195 / 303 | 2 | 192 | 960 / 1024 | 250.5 |
| combined | 1.00 / 1 | 1.00 | 771 | 0 / 105 / 303 | 2 | 192 | 960 / 1024 | 250.5 |
| full | 1.00 / 1 | 0.81 | 771 | 0 / 203 / 303 | 2 | 192 | 960 / 1024 | 250.5 |

## Findings and limitations

- **16 tokens.** There were no speculative reads from disk. The predictions moved existing RAM blocks to VRAM. Despite reaching three layers in full mode, the work did not translate into a throughput gain. The 39 accepted predictions across measured runs were all consumed. This is a poor workload for judging SSD queue ordering.
- **48 tokens.** Full mode reduced speculative SSD reads from 1,881 to 1,457 and late fraction by 14.7 percentage points versus fixed. Median measured demand time fell 53.67 ms. The 95th percentile interval improved by 4.21 ms, while the median interval rose 3.07 ms. The total payload remained 91 MiB per run. More reads moved to demand. The data do not establish a reduction in physical SSD traffic.
- **32 tokens at 256 MiB.** The horizon stayed at one. Full reduced the late fraction by 14.8 percentage points and peak staging from 256 to 192 KiB. Median throughput differed from fixed by just 0.34%. Lower weight residency is consistent with a larger non-KV cost, but these runs cannot separate cache churn, CPU compute and GPU transfer costs.
- **Calibration.** Full predicted zero negative-slack starts yet observed 1,163 of 1,496 timed completions after the forecast deadline at 48 tokens. The initial service model misses queue contention, RAM availability and polling granularity. A result observed past an estimated deadline can still be ready on demand. This is a substantial forecast error. Do not interpret confidence as a calibrated probability.
- There was no recorded waste or cancellation in these sequential real-model runs. The synthetic fixtures exercise cancellation. Exact history has high reuse and the relatively shallow queues limit the opportunity to benefit from reordering. No long-context stability, sparse quality, concurrent multi-session throughput, SSD endurance or power-controlled claim follows from this test.
- Next, timestamp successful read and CUDA event completion separately from publication, estimate host-capacity delay, and test a pressure-adjusted tail margin on held-out workloads. Measure the cost of scanning extra candidates. Run more rounds with controlled power and warm/cold file cache protocols before enabling adaptive prediction by default. A future indexed extent format could allow coalescing while retaining individual BFKV validation.

## Verification and source map

Release builds completed for CPU and CUDA. CTest passed 19/19 and 22/22 respectively. The prefetch executable also passed ten consecutive iterations in each configuration. The builds still emitted existing MSVC environment-variable, conversion and CUDA runtime-link warnings. No sanitizer or physical device I/O trace was run.

- Storage tests cover BFKV validation, missing and damaged files, eviction, reinitialization, demand restore and cleanup. New deterministic tests cover simulated latencies, token and depth boundaries, capacity, invalid values, collisions, deadline order, tie breaking, demand precedence, queue reservation, reference guards, forced host allocation failure, GPU allocation exhaustion and event-safe cancellation. Two readers pin and verify a restored block after a token change. The worker test gates the SSD mutex to exercise queued, active and completed reads.
- All 72 Llama runs (54 measured plus 18 warmups) matched input IDs 791, 6864, 315, 9822, 374, greedy IDs and decoded text within each configuration. All reached their requested length with EOS false. No SSD read, host/device allocation, transfer or prefetch failure was reported. A separate 17-token synthetic test selected EOS ID 2 immediately in every mode on both builds, with matching printed logits and empty generated text. These checks do not establish bitwise equivalence of arbitrary models.
- See the [development changelog](BhramaFlashKV_Development_Changelog.md) for the source inventory. The main storage loop is in [flash_kv.cpp](../storage/bhrama_flash_kv/flash_kv.cpp), the estimators in [adaptive.hpp](../storage/bhrama_flash_kv/adaptive.hpp), the worker ordering in [async_io.cpp](../storage/bhrama_flash_kv/async_io.cpp) and the handoff logic in [prefetch_engine.cpp](../storage/bhrama_flash_kv/prefetch_engine.cpp).

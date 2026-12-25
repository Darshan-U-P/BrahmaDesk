# Performance measurements • 1.3 candidate

## Full test • 129 input and 64 output tokens

The [previous series](../../benchmarks/llamacpp_comparison/results/20261223_215334_806638/comparison_summary.csv) contains six measured maximum-offload pairs before interruption. The [new series](../../benchmarks/llamacpp_comparison/results/20261225_143027_053525/comparison_summary.csv) has one warm-up and one measured pair. The new measurements are a reproduction sample. A single run cannot establish tail behavior across runs. The historical timestamp included first selection in prefill. The new harness separates prompt work from first selection.

| Engine | Prompt tok/s | Decode tok/s | TTFT s | Median / P95 interval ms | Process peak MiB | Device peak MiB | Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native control | 0.562 | 0.527 | 229.39 | 1878 / 2363 | 1985 | 4089 | 350.80 |
| Native candidate | 3.326 | 2.736 | 38.79 | 347 / 496 | 1632 | 4089 | 62.50 |
| llama.cpp current pair | 9.782 | 15.681 | 13.19 | 55 / 116 | 12905 | 3549 | 26.06 |

The observed changes relative to the historical median are 5.91× prompt and 5.20× decode. The candidate reached 17.4% of llama.cpp decode in the measured pair. The external reference itself previously measured 21.55 tok/s. Its device-wide disk reads rose from 3.44 to 10.98 GiB between series. Cache, memory pressure and power conditions were uncontrolled. A time-series comparison includes these effects. No causal speedup ratio is established.

## Quick test • 15 input and 8 output tokens

[Reproduced control](../../benchmarks/llamacpp_comparison/results/20261223_231133_706263/comparison_summary.csv) with one measured pair per case. [New results](../../benchmarks/llamacpp_comparison/results/20261225_143318_492672/comparison_summary.csv) with three measured pairs per case and one warm-up pair. All nine measured pairs matched all eight generated IDs. The quick tests are development feedback.

| Placement | Native decode before → after | New native P90 / P95 tok/s | New llama.cpp decode | Native prompt before → after | New TTFT s | Native peak RAM / device MiB |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 0.547 → 1.543 | 1.562 / 1.564 | 11.303 | 0.576 → 2.505 | 5.988 | 1588 / 207 |
| 2048 MiB | 0.469 → 2.361 | 2.373 / 2.374 | 11.930 | 0.572 → 2.475 | 6.061 | 1327 / 2851 |
| 3072 MiB | 0.540 → 2.694 | 2.719 / 2.722 | 11.172 | 0.590 → 2.714 | 5.526 | 1325 / 4089 |

One earlier [development run](../../benchmarks/v13/batch.jsonl) at 2048 MiB took 54.26 s, including 42.07 s waiting for results and 41.28 s in projection event intervals. Both intervals include outstanding work and must not be added. Device utilization stayed near 99% while process read bytes barely changed. Attribution to another process or to a specific kernel is unresolved. All three fresh measured runs took 9.5–9.6 s.

## Protocol

Intel i7-11800H, 32 GB RAM, Windows 11, RTX 3050 Ti Laptop 4 GiB, CUDA 12.8, Visual Studio 2022 x64 Release. Both harnesses use six threads and context 256. The native side has 512 MiB host weight cache, 8 MiB staging and exact FlashKV. GPU configurations reserve 256 MiB KV. llama.cpp commit 868803eb50d0c014f8c68a6ab94a877e90920416 uses CPU expert placement for the first 42 or 45 layers for comparable GPU weight budgets. They are different placement strategies. Model SHA-256 a015794bfb1d69cb03dbb86b185fb2b9b339f757df5f8f9dd9ebdab8f6ed5d32. The manifests contain executable digests, flags and driver details.

Both use the same raw prompt per preset, greedy selection and a new process and KV state per run. Engine order is seeded and randomized within pairs. OS pages are retained. Prompt rate divides actual inputs by measured prompt seconds. TTFT starts after setup. Decode rate counts N−1 intervals for N emitted tokens. Intervals include the next forward and sampling. Wall time includes process startup and teardown. GPU utilization and VRAM describe the whole device. Working set excludes OS cache outside the process. The new full native sample averaged 31.5% device utilization. See [FlashWeight](BhramaEngine_1_3_FlashWeight_Report.md) for storage, uploads and event measurements.

From the engine root, after building the two comparison harnesses, run `python benchmarks/llamacpp_comparison/run.py --preset quick --pairs 3 --warmups 1` or `python benchmarks/llamacpp_comparison/run.py --preset full --configs max_gpu --pairs 1 --warmups 1`. Existing results remain separate. Use ten pairs for release qualification. The separate projection benchmark uses ten measured repetitions per shape.
## Production CLI • Qwen3 MoE short sweep

These [raw samples](../../benchmarks/v13/final.jsonl) use one warm-up and one timed process per configuration, 15 input and eight generated tokens, before the final CPU-only FlashKV initialization guard. Every run matched the eight historical native IDs. Do not pool their rates with the harness results. The executable uses production compilation flags and the CLI's shared resource reservations.

| CPU threads / placement | Prompt tok/s | Decode tok/s | Peak working set MiB | Approximate CPU equivalents |
|---|---:|---:|---:|---:|
| 1 CPU, streamed | 1.27 | 0.77 | 1589 | 1.15 |
| 4 CPU, streamed | 2.13 | 1.37 | 1588 | 2.06 |
| 8 CPU, streamed | 2.33 | 1.45 | 1589 | 2.56 |
| 6, 128 MiB host / 1 GiB GPU | 2.44 | 1.80 | 1181 | 1.84 |
| 6, 512 MiB host / 2 GiB GPU | 2.23 | 2.12 | 1327 | 1.61 |
| 6, mapped CPU | 3.51 | 3.69 | 7860 | 4.02 |
| 6, automatic / 2 GiB GPU cap | 3.55 | 3.02 | 7880 | 3.77 |

CPU equivalents sum observed per-thread CPU seconds over wall time including support threads. Short-lived threads can be missed. Auto selected 8,313 CPU and 135 GPU chains. It beat the bounded 2 GiB policy here but consumed much more RAM and trailed direct mapping. Direct mapping can incur faults under pressure. It has no hard working-set guarantee. These figures do not justify changing defaults.

## Dense controls

The [original and intermediate dense binaries](../../benchmarks/v13/dense.jsonl) ran Qwen2.5 0.5B Instruct Q4_K_M, six threads, 256 context, 15 input and eight output tokens, one warm-up and ten seeded measured repetitions per build and placement. Prompt seconds come from engine metrics. Decode uses the span from the first through eighth flushed stdout piece for both binaries. Coalesced writes are excluded. All 44 runs had identical bytes. This external measurement can include pipe scheduling jitter.

| Requested mode | Prompt before → intermediate | Decode before → intermediate |
|---|---:|---:|
| GPU | 147.43 → 133.19 | 77.66 → 77.50 |
| CPU with automatic attention | 2.26 → 2.38 | 2.23 → 2.36 |

GPU prompt throughput regressed in this series. Its cause is unresolved. Both CPU-labelled binaries still attempted GPU attention with zero offloaded layers. The second row therefore does not represent CPU-only inference. The dense control exposed this through nonzero H2D and D2H counters. The final routing change prevents the implicit CUDA path. Explicit CUDA attention remains available.

## Final prompt order check

The [production CLI comparison](../../benchmarks/v13/full_order.jsonl) used the final binary, 129 input and 64 output tokens, six threads, 512 MiB host cache, 3072 MiB GPU expert cap and FlashKV. Both paths reproduced the original native 64 IDs. One run per path, original order first, with checkpoint hashing but no separate warm-up. This comparison is diagnostic and has order bias.

| Order | Prompt s | Prompt tok/s | Decode tok/s | Wall s | GPU hits | Upload GiB | Logical delivery GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Token-major | 46.448 | 2.777 | 2.602 | 71.39 | 69.43% | 60.23 | 61.40 |
| Eight-token tiles | 37.659 | 3.425 | 2.754 | 61.20 | 61.28% | 76.92 | 78.12 |

Tiling cut prompt time by 18.9% in this pair. The increased transfer volume tracks the change in order even with the same allocator and admission policy. The [15-token order check](../../benchmarks/v13/placement.jsonl) at 2 GiB recorded 5.883 s token-major versus 5.984 s tiled, a slight loss. The working set, launch cost and cache reuse should inform future tile selection. Keep the reference switch available.

## Final Qwen2.5 0.5B dense measurements

[Final raw data](../../benchmarks/v13/release_dense.jsonl) and [percentiles](../../benchmarks/v13/metrics.csv) cover one warm-up and ten measured requests per mode. The final series ran separately from the original paired controls. CPU KV transfer counters were zero throughout. All 82 original, intermediate, strict and final dense processes including warm-ups produced one identical byte sequence and eight distinct stdout chunks before the newline.

| Mode | Prompt tok/s | Decode tok/s | Wall s | Working set MiB | Device at first token MiB |
|---|---:|---:|---:|---:|---:|
| Strict CPU | 12.389 | 12.418 | 2.140 | 549 | 207 |
| GPU | 118.382 | 77.982 | 0.646 | 552 | 671 |

The 207 MiB CPU device reading is system-wide background use. GPU decode was close to the original 77.66. GPU prompt throughput was 19.7% below the original 147.43. The latter includes startup effects in a fresh process and needs dedicated profiling. The strict CPU reference after the placement guard but before Q5_0 acceleration was 2.49 decode tok/s over three measured runs. The final ten-run median is about 4.98× that reference.

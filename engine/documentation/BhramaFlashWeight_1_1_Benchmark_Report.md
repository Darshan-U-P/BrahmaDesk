# BhramaFlashWeight 1.1 benchmark report

The Windows test machine used an i7-11800H with 16 logical CPUs, 32 GB RAM and an RTX 3050 Ti Laptop GPU with driver 621.01. Each run started a new native process with an empty private FlashKV directory. Windows file caching, clocks, background activity and GPU power were uncontrolled. The historical 0.600 and 0.921 tok/s and 17.23 ms overlap are context only.

All short trials used Llama 3.2 1B Instruct Q4_K_M, the prompt “The capital of France is”, five input tokens, 16 greedy output tokens, MTP 1 and six threads. FFN budgets were 256 MiB GPU including scratch, 128 MiB host cache and 4 MiB staging. FlashKV used 1 MiB per tier with prefetch enabled. Each group excluded round zero for every mode. Within each round Python shuffled the mode order with seed 11073. The driver checked output text, token IDs, EOS, weight caps, CUDA execution, event timing and KV read failures. The old- prefix identifies the saved pre-edit 1.0 binary.

Throughput uses 15 inter-token intervals divided by decode time. Token percentiles pool measured intervals with inclusive linear interpolation. SD is sample standard deviation across runs. Wall time covers process creation through exit. Prefill uses the engine timer through first emission. Timing and counter columns are per-run medians except where labelled. H2D and GEMV cover streamed FFN projections over the entire invocation. Adjacent overlap sums CUDA event interval intersections with the preceding GEMV. It does not measure SM occupancy. Logical reads can hit the OS cache. Useful indicates a matching first-tile request even when late. Deferred hints never entered the queue.

NVML device-wide samples and psutil process samples were collected approximately every 200 ms. Peaks are sampled maxima, including the process peak working-set counter. CPU is mean process time through the last sample divided by elapsed time and 16. GPU utilization, temperature and power means are sample-weighted. Other GPU clients affect these numbers. Brief peaks may be missed.

## Interpretation of the archived runs

**Final full-mode result** — Median throughput changed from 7.008 to 7.147 tok/s (+2.0% comparing medians). The median of the ten paired changes was +1.83%, with six wins. P95 dropped from 174.28 to 168.47 ms. Host event wait fell from 108.44 to 6.32 ms and adjacent overlap rose from 33.45 to 54.04 ms. Median read wait remained about 1.23 seconds per process. These results support reduced synchronization overhead. Variation across pairs is larger than the typical throughput gain.

The last change affects expert admission only. The final comparison uses the revised executable and a fresh control in the same session. The initial pairs, seven-mode sweep, stress and fallback comparisons precede that adjustment. All tables use distinct archives. The dedicated fallback retest had median rates of 2.097 and 2.087 tok/s for old and new respectively, with a median within-pair change of +0.23%. These small shifts in both directions do not establish a systematic fallback regression.

In the initial ten pairs before the expert admission adjustment the ratio of the two throughput medians was about +0.4%. Taking the median of the ten individual percentage changes instead yields +5.90%. Different runs occupy the middle of each distribution. Six wins and four losses provide weak evidence for an overall throughput gain. The consistent result is less waiting on CUDA events and more adjacent overlap. The fixed-cache pilot and the initial paired build both show this effect.

Median logical reads fell by 78.375 MiB and uploads by 28.493 MiB per process. However, median host read wait rose from 1,809.5 to 1,911.8 ms. The largest loss occurred in pair 5, where read wait grew from 1,735 to 2,125 ms and H2D time from 648 to 806 ms. Pair 6 moved in the opposite direction. These counters include prefill and overlap, so they cannot be summed or attributed to physical SSD speed. Pooled P95 fell, while the worst individual interval grew from about 341 to 360 ms. Median prefill grew by 54 ms. No runs were removed.

The seven-mode sweep used different operating conditions. Pinned and async alone did not beat synchronous in this sample. All four nonresident alternatives and sync incurred 935 median GPU evictions, while residency and full incurred zero. Both versions of full already avoided whole-matrix churn. The small difference between residency and full in this sweep does not justify another buffer. The three-round fallback result prompted a separate ten-round retest. Compare only within a group.

## Pre-edit baseline

| Mode | Pairs | Median tok/s | Mean | SD | Token P50 ms | P90 | P95 | Wall s | Prefill s |
|---|---|---|---|---|---|---|---|---|---|
| old-sync | 10 | 1.563 | 1.467 | 0.234 | 655.154 | 851.102 | 896.566 | 12.752 | 2.741 |
| old-full | 10 | 5.396 | 5.131 | 0.623 | 192.084 | 251.698 | 271.153 | 4.204 | 1.000 |

old-full relative to old-sync had a median paired change of **+250.62%**, ranging from +230.18% to +291.05%. It was faster in 10 of 10 pairs.

| Mode | H2D ms | GEMV ms | Adjacent overlap ms | Host fence ms | Stalls | Read wait ms | Read ops | Logical MiB | Upload MiB | Copies |
|---|---|---|---|---|---|---|---|---|---|---|
| old-sync | 1819.275 | 362.252 | 0 | 212.308 | 942.500 | 5580.695 | 5120 | 9300.000 | 9300.000 | 5120 |
| old-full | 599.308 | 173.404 | 26.292 | 106.782 | 1462.500 | 1549.735 | 1187 | 2160.750 | 4540.500 | 2498 |

| Mode | GPU hits | GPU misses | GPU evictions | RAM hits | Cached GPU MiB | Staging peak % | Pinned MiB | Accepted | Useful % | Late | Cancelled | Deferred |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| old-sync | 0 | 960 | 935 | 0 | 250.500 | 99.976 | 0.000 | 0 | — | 0 | 0 | — |
| old-full | 494 | 466 | 0 | 247 | 250.500 | 99.976 | 4.000 | 219 | 100.000 | 191.500 | 0 | — |

| Mode | Peak device MiB | Peak working set MiB | CPU % | GPU % | Mean °C | Peak °C | Mean W |
|---|---|---|---|---|---|---|---|
| old-sync | 1058.773 | 621.023 | 8.880 | 27.881 | 79.772 | 85 | 16.417 |
| old-full | 1054.199 | 620.988 | 13.029 | 24.578 | 80.816 | 87 | 22.593 |

## Pilot with fixed-cache fence removal and fewer event records

| Mode | Pairs | Median tok/s | Mean | SD | Token P50 ms | P90 | P95 | Wall s | Prefill s |
|---|---|---|---|---|---|---|---|---|---|
| old-full | 3 | 5.129 | 5.157 | 0.419 | 187.392 | 230.679 | 238.919 | 4.538 | 1.020 |
| full | 3 | 5.489 | 5.576 | 0.199 | 172.124 | 222.090 | 240.006 | 4.122 | 1.004 |

full relative to old-full had a median paired change of **+7.00%**, ranging from +3.86% to +14.40%. It was faster in 3 of 3 pairs.

| Mode | H2D ms | GEMV ms | Adjacent overlap ms | Host fence ms | Stalls | Read wait ms | Read ops | Logical MiB | Upload MiB | Copies |
|---|---|---|---|---|---|---|---|---|---|---|
| old-full | 629.504 | 177.787 | 22.862 | 101.803 | 1455 | 1604.500 | 1187 | 2160.750 | 4540.500 | 2498 |
| full | 577.605 | 178.245 | 54.561 | 7.859 | 152 | 1589.270 | 1187 | 2160.750 | 4540.500 | 2498 |

| Mode | GPU hits | GPU misses | GPU evictions | RAM hits | Cached GPU MiB | Staging peak % | Pinned MiB | Accepted | Useful % | Late | Cancelled | Deferred |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| old-full | 494 | 466 | 0 | 247 | 250.500 | 99.976 | 4.000 | 219 | 100.000 | 190 | 0 | — |
| full | 494 | 466 | 0 | 247 | 250.500 | 99.976 | 4.000 | 219 | 100.000 | 190 | 0 | — |

| Mode | Peak device MiB | Peak working set MiB | CPU % | GPU % | Mean °C | Peak °C | Mean W |
|---|---|---|---|---|---|---|---|
| old-full | 527.312 | 620.852 | 13.059 | 18.106 | 80.985 | 81 | 16.792 |
| full | 527.312 | 620.520 | 12.848 | 15.194 | 80.919 | 81 | 16.627 |

## Intermediate cache and scheduling pilot

| Mode | Pairs | Median tok/s | Mean | SD | Token P50 ms | P90 | P95 | Wall s | Prefill s |
|---|---|---|---|---|---|---|---|---|---|
| old-full | 3 | 5.898 | 6.053 | 0.433 | 159.312 | 206.136 | 220.190 | 3.878 | 0.987 |
| full | 3 | 6.218 | 6.302 | 0.747 | 152.515 | 200.559 | 234.630 | 3.620 | 0.846 |

full relative to old-full had a median paired change of **+5.42%**, ranging from -2.07% to +8.32%. It was faster in 2 of 3 pairs.

| Mode | H2D ms | GEMV ms | Adjacent overlap ms | Host fence ms | Stalls | Read wait ms | Read ops | Logical MiB | Upload MiB | Copies |
|---|---|---|---|---|---|---|---|---|---|---|
| old-full | 589.669 | 173.492 | 28.543 | 106.191 | 1470 | 1459.320 | 1187 | 2160.750 | 4540.500 | 2498 |
| full | 561.082 | 176.785 | 52.918 | 5.745 | 114 | 1343.290 | 1149 | 2082.375 | 4512.007 | 2479 |

| Mode | GPU hits | GPU misses | GPU evictions | RAM hits | Cached GPU MiB | Staging peak % | Pinned MiB | Accepted | Useful % | Late | Cancelled | Deferred |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| old-full | 494 | 466 | 0 | 247 | 250.500 | 99.976 | 4.000 | 219 | 100.000 | 189 | 0 | — |
| full | 494 | 466 | 0 | 247 | 252.000 | 99.976 | 4.000 | 76 | 100.000 | 54 | 0 | 209 |

| Mode | Peak device MiB | Peak working set MiB | CPU % | GPU % | Mean °C | Peak °C | Mean W |
|---|---|---|---|---|---|---|---|
| old-full | 527.312 | 620.496 | 12.990 | 18.526 | 78.333 | 79 | 16.423 |
| full | 529.312 | 623.641 | 13.355 | 18.291 | 78.455 | 79 | 16.484 |

## Initial paired comparison

| Mode | Pairs | Median tok/s | Mean | SD | Token P50 ms | P90 | P95 | Wall s | Prefill s |
|---|---|---|---|---|---|---|---|---|---|
| old-full | 10 | 4.866 | 4.706 | 0.362 | 201.005 | 281.149 | 308.039 | 4.893 | 1.165 |
| full | 10 | 4.884 | 4.808 | 0.395 | 200.787 | 265.838 | 299.136 | 4.869 | 1.219 |

full relative to old-full had a median paired change of **+5.90%**, ranging from -18.76% to +18.12%. It was faster in 6 of 10 pairs.

| Mode | H2D ms | GEMV ms | Adjacent overlap ms | Host fence ms | Stalls | Read wait ms | Read ops | Logical MiB | Upload MiB | Copies |
|---|---|---|---|---|---|---|---|---|---|---|
| old-full | 665.263 | 179.556 | 20.485 | 102.441 | 1446 | 1809.510 | 1187 | 2160.750 | 4540.500 | 2498 |
| full | 640.861 | 180.459 | 51.207 | 4.621 | 100 | 1911.820 | 1149 | 2082.375 | 4512.007 | 2479 |

| Mode | GPU hits | GPU misses | GPU evictions | RAM hits | Cached GPU MiB | Staging peak % | Pinned MiB | Accepted | Useful % | Late | Cancelled | Deferred |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| old-full | 494 | 466 | 0 | 247 | 250.500 | 99.976 | 4.000 | 219 | 100.000 | 189 | 0 | — |
| full | 494 | 466 | 0 | 247 | 252.000 | 99.976 | 4.000 | 53.500 | 100.000 | 28.500 | 0 | 225 |

| Mode | Peak device MiB | Peak working set MiB | CPU % | GPU % | Mean °C | Peak °C | Mean W |
|---|---|---|---|---|---|---|---|
| old-full | 500.527 | 620.641 | 12.234 | 13.899 | 80.923 | 82 | 16.443 |
| full | 502.527 | 623.664 | 12.302 | 14.890 | 80.951 | 82 | 16.404 |

## Final paired comparison after the expert pressure adjustment

| Mode | Pairs | Median tok/s | Mean | SD | Token P50 ms | P90 | P95 | Wall s | Prefill s |
|---|---|---|---|---|---|---|---|---|---|
| old-full | 10 | 7.008 | 6.977 | 0.232 | 138.323 | 168.461 | 174.277 | 3.222 | 0.747 |
| full | 10 | 7.147 | 7.105 | 0.427 | 138.461 | 164.252 | 168.474 | 3.168 | 0.749 |

full relative to old-full had a median paired change of **+1.83%**, ranging from -8.23% to +19.99%. It was faster in 6 of 10 pairs.

| Mode | H2D ms | GEMV ms | Adjacent overlap ms | Host fence ms | Stalls | Read wait ms | Read ops | Logical MiB | Upload MiB | Copies |
|---|---|---|---|---|---|---|---|---|---|---|
| old-full | 562.363 | 172.932 | 33.451 | 108.438 | 1485 | 1228.875 | 1187 | 2160.750 | 4540.500 | 2498 |
| full | 522.569 | 178.226 | 54.041 | 6.319 | 118.500 | 1236.710 | 1149 | 2082.375 | 4512.007 | 2479 |

| Mode | GPU hits | GPU misses | GPU evictions | RAM hits | Cached GPU MiB | Staging peak % | Pinned MiB | Accepted | Useful % | Late | Cancelled | Deferred |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| old-full | 494 | 466 | 0 | 247 | 250.500 | 99.976 | 4.000 | 219 | 100.000 | 188 | 0 | — |
| full | 494 | 466 | 0 | 247 | 252.000 | 99.976 | 4.000 | 24.500 | 100.000 | 4.500 | 0 | 261.500 |

| Mode | Peak device MiB | Peak working set MiB | CPU % | GPU % | Mean °C | Peak °C | Mean W |
|---|---|---|---|---|---|---|---|
| old-full | 500.527 | 618.559 | 12.496 | 20.648 | 74.963 | 77 | 16.380 |
| full | 502.527 | 621.691 | 12.897 | 19.826 | 75.068 | 77 | 16.297 |

## Dedicated fallback retest in a later session

| Mode | Pairs | Median tok/s | Mean | SD | Token P50 ms | P90 | P95 | Wall s | Prefill s |
|---|---|---|---|---|---|---|---|---|---|
| old-sync | 10 | 2.097 | 2.085 | 0.038 | 464.170 | 536.314 | 555.724 | 9.679 | 2.158 |
| sync | 10 | 2.087 | 2.078 | 0.056 | 472.138 | 531.664 | 541.564 | 9.673 | 2.162 |

sync relative to old-sync had a median paired change of **+0.23%**, ranging from -7.13% to +3.26%. It was faster in 6 of 10 pairs.

| Mode | H2D ms | GEMV ms | Adjacent overlap ms | Host fence ms | Stalls | Read wait ms | Read ops | Logical MiB | Upload MiB | Copies |
|---|---|---|---|---|---|---|---|---|---|---|
| old-sync | 1449.985 | 253.377 | 0 | 148.950 | 935.500 | 4715.990 | 5120 | 9300.000 | 9300.000 | 5120 |
| sync | 1394.440 | 242.510 | 0 | 141.108 | 931 | 4734.530 | 5120 | 9300.000 | 9300.000 | 5120 |

| Mode | GPU hits | GPU misses | GPU evictions | RAM hits | Cached GPU MiB | Staging peak % | Pinned MiB | Accepted | Useful % | Late | Cancelled | Deferred |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| old-sync | 0 | 960 | 935 | 0 | 250.500 | 99.976 | 0.000 | 0 | — | 0 | 0 | — |
| sync | 0 | 960 | 935 | 0 | 250.500 | 99.976 | 0.000 | 0 | — | 0 | 0 | 0 |

| Mode | Peak device MiB | Peak working set MiB | CPU % | GPU % | Mean °C | Peak °C | Mean W |
|---|---|---|---|---|---|---|---|
| old-sync | 498.527 | 618.414 | 8.758 | 19.697 | 72.307 | 74 | 13.400 |
| sync | 498.527 | 618.859 | 8.765 | 19.206 | 72.349 | 74 | 13.435 |

## Mode sweep and fallback check

| Mode | Pairs | Median tok/s | Mean | SD | Token P50 ms | P90 | P95 | Wall s | Prefill s |
|---|---|---|---|---|---|---|---|---|---|
| old-sync | 3 | 1.858 | 1.795 | 0.123 | 536.720 | 633.297 | 648.726 | 10.919 | 2.476 |
| sync | 3 | 1.851 | 1.856 | 0.034 | 523.053 | 598.925 | 622.767 | 10.868 | 2.440 |
| pinned | 3 | 1.668 | 1.662 | 0.082 | 584.857 | 687.788 | 705.325 | 12.160 | 2.789 |
| async | 3 | 1.786 | 1.803 | 0.065 | 543.899 | 631.793 | 669.454 | 11.191 | 2.417 |
| both | 3 | 1.738 | 1.747 | 0.101 | 560.429 | 640.979 | 644.530 | 11.771 | 2.576 |
| predict | 3 | 1.881 | 1.828 | 0.112 | 524.112 | 610.297 | 638.452 | 10.711 | 2.408 |
| residency | 3 | 6.329 | 6.231 | 0.171 | 157.175 | 185.334 | 191.397 | 3.603 | 0.868 |
| full | 3 | 6.352 | 6.354 | 0.143 | 156.078 | 179.688 | 189.632 | 3.537 | 0.827 |

sync relative to old-sync had a median paired change of **-0.39%**, ranging from -2.53% to +14.47%. It was faster in 1 of 3 pairs.

full relative to sync had a median paired change of **+243.18%**, ranging from +240.30% to +243.37%. It was faster in 3 of 3 pairs.

| Mode | H2D ms | GEMV ms | Adjacent overlap ms | Host fence ms | Stalls | Read wait ms | Read ops | Logical MiB | Upload MiB | Copies |
|---|---|---|---|---|---|---|---|---|---|---|
| old-sync | 1776.870 | 339.028 | 0 | 203.217 | 955 | 5427.310 | 5120 | 9300.000 | 9300.000 | 5120 |
| sync | 1648.240 | 301.741 | 0 | 176.590 | 947 | 5440.360 | 5120 | 9300.000 | 9300.000 | 5120 |
| pinned | 1748.720 | 409.333 | 0 | 164.504 | 511 | 4774.860 | 5120 | 9300.000 | 9300.000 | 5120 |
| async | 1733.010 | 265.404 | 0 | 169 | 965 | 5572.930 | 5120 | 9300.000 | 9300.000 | 5120 |
| both | 1468.640 | 265.787 | 0 | 174.148 | 995 | 6346.040 | 5120 | 9300.000 | 9300.000 | 5120 |
| predict | 1433.100 | 257.815 | 0 | 167.812 | 1004 | 5636.260 | 5120 | 9300.000 | 9300.000 | 5120 |
| residency | 472.476 | 168.520 | 3.011 | 5.426 | 101 | 1456.990 | 1187 | 2160.750 | 4540.500 | 2498 |
| full | 551.572 | 177.859 | 54.305 | 6.104 | 117 | 1420.400 | 1149 | 2082.375 | 4512.007 | 2479 |

| Mode | GPU hits | GPU misses | GPU evictions | RAM hits | Cached GPU MiB | Staging peak % | Pinned MiB | Accepted | Useful % | Late | Cancelled | Deferred |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| old-sync | 0 | 960 | 935 | 0 | 250.500 | 99.976 | 0.000 | 0 | — | 0 | 0 | — |
| sync | 0 | 960 | 935 | 0 | 250.500 | 99.976 | 0.000 | 0 | — | 0 | 0 | 0 |
| pinned | 0 | 960 | 935 | 0 | 250.500 | 99.976 | 4.000 | 0 | — | 0 | 0 | 0 |
| async | 0 | 960 | 935 | 0 | 250.500 | 99.976 | 0.000 | 0 | — | 0 | 0 | 0 |
| both | 0 | 960 | 935 | 0 | 250.500 | 99.976 | 4.000 | 0 | — | 0 | 0 | 0 |
| predict | 0 | 960 | 935 | 0 | 250.500 | 99.976 | 4.000 | 324 | 100.000 | 2 | 0 | 930 |
| residency | 494 | 466 | 0 | 247 | 250.500 | 99.976 | 4.000 | 62 | 100.000 | 41 | 0 | 208 |
| full | 494 | 466 | 0 | 247 | 252.000 | 99.976 | 4.000 | 28 | 100.000 | 7 | 0 | 258 |

| Mode | Peak device MiB | Peak working set MiB | CPU % | GPU % | Mean °C | Peak °C | Mean W |
|---|---|---|---|---|---|---|---|
| old-sync | 498.527 | 620.777 | 8.557 | 20.181 | 79.578 | 81 | 13.928 |
| sync | 498.527 | 620.723 | 8.696 | 19.791 | 79.491 | 80 | 14.251 |
| pinned | 498.527 | 620.680 | 9.238 | 21.481 | 79.381 | 80 | 13.596 |
| async | 498.527 | 621.070 | 8.903 | 19.503 | 79.497 | 80 | 14.062 |
| both | 498.527 | 620.613 | 8.638 | 19.250 | 79.477 | 80 | 14.032 |
| predict | 498.527 | 620.781 | 9.119 | 19.282 | 79.534 | 80 | 14.149 |
| residency | 498.527 | 620.516 | 12.611 | 18.764 | 80.055 | 81 | 16.509 |
| full | 502.527 | 623.488 | 13.337 | 21.389 | 79.778 | 80 | 16.265 |

## Session capacity and concurrent activity

Nominal reservations cover the session's configured subsystems. Unused capacity need not be allocated. The simultaneous lease count records a submission while the other subsystem still held a transfer lease. Retired events can lag hardware completion.

| Full 1.1 | Reserved pageable MiB | Reserved pinned MiB | Reserved device MiB | Peak KV tickets | Peak weight tickets | Concurrent claims | FFN cache + scratch MiB |
|---|---|---|---|---|---|---|---|
| Final ten-pair median | 137.000 | 260.000 | 277.000 | 1.000 | 14.000 | 565.000 | 256.000 |
| llama-2-7b-chat.Q2_K.gguf | 144.000 | 260.000 | 284.000 | 1.000 | 15.000 | 559.000 | 256.000 |
| Mistral-7B-Instruct-v0.3-Q2_K.gguf | 144.000 | 260.000 | 284.000 | 1.000 | 15.000 | 543.000 | 255.999 |
| Llama-3.2-1B-Instruct-Q4_K_M.gguf | 137.000 | 260.000 | 277.000 | 1.000 | 14.000 | 14677.000 | 256.000 |

## Synthetic packed MoE under cache pressure

Two layers, four experts per layer, top two routes, Q8 weights and the same four input IDs and seven generated tokens per configuration. The 2 MiB GPU partition includes scratch. The synchronous reference uses one scratch slot and full mode uses two. Compare full modes to assess placement. Output and all printed logits must agree. These are counts from a synthetic workload, without a throughput claim.

| Width | Version | Mode | GPU hits | Evictions | Uploaded KiB | Protected bypass | Route matches | Predictions |
|---|---|---|---|---|---|---|---|---|
| 256 | v11 | sync | 105 | 0 | 1020.000 | 0 | 35 | 36 |
| 256 | v10 | full | 105 | 0 | 1020.000 | — | 33 | 34 |
| 256 | v11 | full | 105 | 0 | 1020.000 | 0 | 35 | 36 |
| 320 | v11 | sync | 105 | 4 | 1912.500 | 0 | 35 | 36 |
| 320 | v10 | full | 44 | 99 | 11475.000 | — | 21 | 21 |
| 320 | v11 | full | 77 | 6 | 4568.750 | 28 | 35 | 36 |
| 512 | v11 | sync | 42 | 127 | 35904.000 | 0 | 18 | 18 |
| 512 | v10 | full | 16 | 124 | 34544.000 | — | 18 | 18 |
| 512 | v11 | full | 27 | 0 | 25296.000 | 90 | 36 | 36 |

The initial 1.1 policy in fw11_experts.jsonl recorded 60 hits and 42 evictions at width 320. At width 512 it recorded zero hits and 117 evictions. Raising the replacement threshold in proportion to the incoming matrix’s share of capacity improved both cases. The table uses fw11_pressure.jsonl, including fresh runs of 1.0. Its legacy speculative loader produces variable counts. All printed first-step logits and generated text matched the synchronous reference.

## Additional checkpoints and sustained decode

| Local checkpoint | Mode | Output tokens | tok/s | Wall s | Logical MiB | Upload MiB | GPU peak cache MiB | KV restorations |
|---|---|---|---|---|---|---|---|---|
| llama-2-7b-chat.Q2_K.gguf | old-full | 4 | 0.466 | 26.140 | 13155.312 | 14042.188 | 240.195 | 256 |
| llama-2-7b-chat.Q2_K.gguf | full | 4 | 0.481 | 19.728 | 13007.500 | 13947.750 | 252.000 | 256 |
| Mistral-7B-Instruct-v0.3-Q2_K.gguf | old-full | 4 | 0.508 | 24.473 | 14595.000 | 15568.000 | 243.250 | 0 |
| Mistral-7B-Instruct-v0.3-Q2_K.gguf | full | 4 | 0.557 | 16.321 | 14595.000 | 15498.007 | 251.999 | 0 |
| Llama-3.2-1B-Instruct-Q4_K_M.gguf | old-full | 128 | 3.148 | 42.719 | 12156.750 | 28564.500 | 250.500 | 5641 |
| Llama-3.2-1B-Instruct-Q4_K_M.gguf | full | 128 | 3.444 | 38.247 | 11616.375 | 28368.048 | 252.000 | 5641 |

Each stress case ran once per binary in fixed order with matching traces and output. Both 7B trials used 8 MiB per KV tier. The 128-token run used 1 MiB per tier. These check execution and consistency only. See the [technical report](BhramaFlashWeight_1_1_Technical_Report.md) for reproduction instructions and limitations.

# 1.3 profiling

The [projection samples](../../benchmarks/v13/kernels_base.csv) contain name, type, rows, columns, batch, CPU threads (zero means CUDA), repetition, elapsed ms, caller or event synchronization ms, CUDA launch wall ms and maximum absolute deviation. Negative repetitions warm the device. Device event times cover a single projection between stream events. CPU times include dispatch. CUDA weights are already resident. The benchmark uses the first 1,024 rows at most.

| Projection | Batch | 1 CPU thread ms | 6 threads ms | CUDA ms |
|---|---:|---:|---:|---:|
| Q4_K expert gate | 1 | 0.184 | 0.045 | 0.047 |
| Q4_K expert gate | 8 | 1.930 | 0.394 | 0.068 |
| Q6_K expert down | 1 | 0.412 | 0.081 | 0.045 |
| Q6_K output slice | 1 | 1.256 | 0.280 | 0.046 |
| Q6_K output slice | 8 | 4.259 | 0.761 | 0.087 |

Medians use ten timed samples. Different shapes favor different numbers of threads. A warm single matrix is a poor proxy for running every expert in sequence. CPU cache misses, process-specific physical bytes and sustained DRAM bandwidth were unavailable. OS process read counts include buffered operations. CUDA event intersection covers the preceding projection only. CPU wall, queue, DMA, kernel and synchronization measurements can overlap.

## Native phase measurements

The 2 GiB request took 41.38 s, including 17.98 s in attention (0.43 s in KV and score work), 21.97 s in grouped expert work, 0.785 s routing and 0.0024 s dispatch. The CPU request took 41.72 s, including 20.71 s attention and 19.33 s expert work. Model mapping was under 0.2 ms and metadata parsing around 21 ms. [Raw profiles](../../benchmarks/v13/diag.jsonl) include per-core samples, thread CPU seconds and cumulative counters.

The expanded [matrix sweep](../../benchmarks/v13/projections_base.csv) isolated Q5_K attention output at 38.05 ms single threaded and 11.69 ms with six threads for 1,024 rows. This run overlapped profiler startup, so rerun the control separately for comparative claims. Nsight Compute reported ERR_NVGPUCTRPERM. Context switch collection also required administrative privileges.

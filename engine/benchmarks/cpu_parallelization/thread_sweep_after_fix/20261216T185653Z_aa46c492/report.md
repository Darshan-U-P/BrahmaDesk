# CPU thread-sweep benchmark

Run ID: 20261216T185653Z_aa46c492  
Model: C:\Users\ASUS\AppData\Roaming\brahma-desk\models\Qwen2.5-3B-Instruct-Q4_K_M.gguf (1840.5 MiB)  
CPU: Intel64 Family 6 Model 141 Stepping 1, GenuineIntel (16 logical processors)  
Power scheme: Power Scheme GUID: 6fecc5ae-f350-48a5-b669-b472cb895ccf  (Turbo)

## Configuration

CPU-only: load mode cpu, GPU layers 0, attention backend cpu; FlashKV disabled.
Context 512; max generation 64 tokens; temperature 0.0.
One 16-token-cap warmup and five measured repetitions per setting.
The exact same measured prompt and settings are used each repetition. Short cache-reset requests between measurements prevent prefix-cache reuse; these are unmeasured and saved under raw/.
Model load/startup time is recorded separately and excluded from inference TTFT and generation time.
Decode tok/s = (sampled SSE token events - 1) / (generation wall time - TTFT). The engine emits one content SSE event per sampled token.
Peak RAM is the process peak working set reported by Windows. CPU utilization is process CPU time divided by request wall time and can exceed 100%.

## Results

| Threads | Successful / failed | Mean tok/s | Median tok/s | Std dev | Mean TTFT | Peak RAM | CV |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5 / 0 | 0.88 | 0.89 | 0.02 | 47.898 s | 1930.1 MiB | 2.6% |
| 2 | 5 / 0 | 1.52 | 1.49 | 0.06 | 27.648 s | 1930.0 MiB | 4.0% |
| 4 | 5 / 0 | 2.20 | 2.18 | 0.06 | 19.461 s | 1930.1 MiB | 2.8% |
| 8 | 5 / 0 | 3.00 | 2.96 | 0.06 | 14.408 s | 1930.1 MiB | 2.0% |
| 12 | 5 / 0 | 3.36 | 3.30 | 0.49 | 12.160 s | 1930.2 MiB | 14.4% |
| 16 | 5 / 0 | 3.31 | 3.32 | 0.09 | 12.915 s | 1930.3 MiB | 2.8% |

Highest mean: **12 threads** (3.36 tok/s).
Best median: **16 threads** (3.32 tok/s).
Most consistent by coefficient of variation: **8 threads** (2.0%).
Diminishing returns begin by 16 threads: 12→16 changes mean throughput -1.4% (5% plateau threshold).
Adjacent declines: 12→16 -1.4%
Recommended default for this model/hardware: **12 threads**, chosen by five-run mean; consider median and variability too.

## Interpretation

No Windows memory-bandwidth counter was collected. Throughput scaling is measured; bandwidth saturation, synchronization, scheduler overhead, and thermal limits are possible explanations, not directly measured causes.
The OS may retain model pages between thread settings. Startup time is measured separately. Cache-reset requests are excluded from the five measured repetitions.

## Graphs

### Threads Mean Tps

![threads_mean_tps.svg](threads_mean_tps.svg)

### Threads Median Tps

![threads_median_tps.svg](threads_median_tps.svg)

### Threads Ttft

![threads_ttft.svg](threads_ttft.svg)

### Threads Variability

![threads_variability.svg](threads_variability.svg)

## Artifacts

results.csv has one row per measured repetition, including failures. summary.json contains configuration and aggregates. raw/ contains server logs, request payloads, full SSE responses, metadata, and error text.

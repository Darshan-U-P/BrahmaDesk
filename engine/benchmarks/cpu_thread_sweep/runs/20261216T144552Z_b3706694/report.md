# CPU thread-sweep benchmark

Run ID: 20261216T144552Z_b3706694  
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
| 1 | 5 / 0 | 1.37 | 1.39 | 0.03 | 31.478 s | 1929.8 MiB | 1.9% |
| 2 | 5 / 0 | 1.24 | 1.24 | 0.01 | 25.975 s | 1929.8 MiB | 1.0% |
| 4 | 5 / 0 | 0.67 | 0.31 | 0.81 | 142.631 s | 1929.9 MiB | 121.2% |
| 8 | 5 / 0 | 0.26 | 0.26 | 0.00 | 169.701 s | 1930.1 MiB | 0.4% |
| 12 | 5 / 0 | 0.25 | 0.25 | 0.00 | 172.933 s | 1930.2 MiB | 0.2% |
| 16 | 5 / 0 | 0.26 | 0.25 | 0.03 | 173.903 s | 1930.4 MiB | 11.5% |

Highest mean: **1 threads** (1.37 tok/s).
Best median: **1 threads** (1.39 tok/s).
Most consistent by coefficient of variation: **12 threads** (0.2%).
Diminishing returns begin by 2 threads: 1→2 changes mean throughput -9.6% (5% plateau threshold).
Adjacent declines: 1→2 -9.6%, 2→4 -46.1%, 4→8 -61.0%, 8→12 -3.5%
Recommended default for this model/hardware: **1 threads**, chosen by five-run mean; consider median and variability too.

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

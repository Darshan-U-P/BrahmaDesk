# Controlled benchmark report

Preset: full. Output limit: 64 tokens.

Recorded 4 runs, including warm-ups. 2 measured runs completed with the required output length. Expected 2 measured runs. Failures and incomplete runs remain in the raw log.

Decode throughput counts the intervals after the first token. TTFT starts after model loading and context creation. Wall time includes loading, inference, reporting and cleanup. All table values are medians of successful measured runs.

## max_gpu

| Metric | BhramaEngine | llama.cpp |
|---|---:|---:|
| Decode tok/s | 2.74 | 15.68 |
| Prefill tok/s | 3.33 | 9.78 |
| TTFT seconds | 38.79 | 13.19 |
| Token P50 ms | 347.06 | 54.57 |
| Token P95 ms | 496.48 | 116.27 |
| Decode seconds | 23.03 | 4.02 |
| Wall seconds | 62.50 | 26.06 |
| Process peak RSS MiB | 1631.99 | 12905.22 |
| System used MiB | 18415.09 | 28654.83 |
| Device-wide peak VRAM MiB | 4088.53 | 3548.53 |
| GPU weight cache peak / model buffer MiB | 3063.87 | 3097.42 |
| Device GPU utilization % | 31.49 | 19.32 |
| GPU max temperature C | 79.00 | 78.00 |
| GPU mean power W | 15.18 | 12.32 |
| Device-wide disk read GiB | 0.12 | 10.98 |

Valid pairs 1. Median paired decode ratio Bhrama / llama 0.17. Insufficient pairs for an interval.
Identical token sequences in 0 pairs. First differing positions are recorded in comparison_results.json.

### Bhrama streaming measurements

| Metric | Median |
|---|---:|
| logical_weight_gib | 78.21 |
| h2d_weight_gib | 76.92 |
| file_read_p50_ms | 0.22 |
| file_read_p95_ms | 0.36 |
| queue_p95_ms | 0.03 |
| read_wait_p95_ms | 0.38 |
| expert_p95_ms | 1.51 |
| host_cache_mib | 511.91 |
| host_hits | 97.00 |
| host_misses | 1304.00 |
| host_evictions | 750.00 |
| gpu_hit_ratio | 0.61 |
| gpu_evictions | 59931.00 |
| weight_gap_ms | 8562.78 |
| copy_ms | 9076.72 |
| gemv_ms | 6917.16 |
| overlap_ms | 20.29 |
| pinned_mib | 8.00 |
| kv_vram_mib | 36.00 |
| kv_ram_mib | 0.00 |

## Failures

No completed runs reported a failure.

## Limitations

GPU telemetry and physical disk counters are device-wide and include other processes. Windows file cache may serve logical reads without physical reads. GPU weight cache peak and llama model buffer size measure different allocations. The latter includes all GPU model tensors. CPU-mapped model buffers are not equivalent to private committed RAM. Device sampling can miss short peaks. llama.cpp does not expose comparable expert-cache, per-read or weight-transfer metrics through this harness. No cold-cache reset or fixed power limit was applied. Thermal and background activity can affect results. Bootstrap intervals describe paired runs on this machine and do not establish general performance.

All individual timings, telemetry, output IDs, decoded text, exit codes and logs are in comparison_raw.jsonl.

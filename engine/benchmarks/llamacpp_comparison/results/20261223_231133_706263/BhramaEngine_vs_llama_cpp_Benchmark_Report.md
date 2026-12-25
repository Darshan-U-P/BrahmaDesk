# Controlled benchmark report

Preset: quick. Output limit: 8 tokens.

Recorded 12 runs, including warm-ups. 6 measured runs completed with the required output length. Expected 6 measured runs. Failures and incomplete runs remain in the raw log.

Decode throughput counts the intervals after the first token. TTFT starts after model loading and context creation. Wall time includes loading, inference, reporting and cleanup. All table values are medians of successful measured runs.

## max_gpu

| Metric | BhramaEngine | llama.cpp |
|---|---:|---:|
| Decode tok/s | 0.54 | 16.43 |
| Prefill tok/s | 0.59 | 11.02 |
| TTFT seconds | 25.43 | 1.36 |
| Token P50 ms | 1830.34 | 53.09 |
| Token P95 ms | 2288.75 | 79.05 |
| Decode seconds | 12.95 | 0.43 |
| Wall seconds | 39.56 | 7.02 |
| Process peak RSS MiB | 1487.55 | 9595.44 |
| System used MiB | 16467.43 | 23271.29 |
| Device-wide peak VRAM MiB | 4088.53 | 3532.53 |
| GPU weight cache peak / model buffer MiB | 3063.97 | 3097.42 |
| Device GPU utilization % | 23.97 | 14.08 |
| GPU max temperature C | 72.00 | 75.00 |
| GPU mean power W | 9.66 | 16.79 |
| Device-wide disk read GiB | 0.21 | 1.87 |

Valid pairs 1. Median paired decode ratio Bhrama / llama 0.03. Insufficient pairs for an interval.
Identical token sequences in 1 pairs. First differing positions are recorded in comparison_results.json.

### Bhrama streaming measurements

| Metric | Median |
|---|---:|
| logical_weight_gib | 9.53 |
| h2d_weight_gib | 9.31 |
| file_read_p50_ms | 0.66 |
| file_read_p95_ms | 1.07 |
| queue_p95_ms | 0.05 |
| read_wait_p95_ms | 1.12 |
| expert_p95_ms | 6.32 |
| host_cache_mib | 209.57 |
| host_hits | 1.00 |
| host_misses | 225.00 |
| host_evictions | 0.00 |
| gpu_hit_ratio | 0.59 |
| gpu_evictions | 7097.00 |
| weight_gap_ms | 4162.99 |
| copy_ms | 4616.57 |
| gemv_ms | 3403.71 |
| overlap_ms | 0.48 |
| pinned_mib | 8.00 |
| kv_vram_mib | 6.00 |
| kv_ram_mib | 0.00 |

## gpu_2g

| Metric | BhramaEngine | llama.cpp |
|---|---:|---:|
| Decode tok/s | 0.47 | 15.08 |
| Prefill tok/s | 0.57 | 9.50 |
| TTFT seconds | 26.20 | 1.58 |
| Token P50 ms | 2100.43 | 56.97 |
| Token P95 ms | 2507.53 | 86.02 |
| Decode seconds | 14.92 | 0.46 |
| Wall seconds | 42.58 | 7.03 |
| Process peak RSS MiB | 1299.57 | 8887.32 |
| System used MiB | 16142.01 | 22735.60 |
| Device-wide peak VRAM MiB | 2896.53 | 2406.53 |
| GPU weight cache peak / model buffer MiB | 2039.98 | 1976.92 |
| Device GPU utilization % | 24.64 | 7.08 |
| GPU max temperature C | 75.00 | 75.00 |
| GPU mean power W | 10.62 | 13.67 |
| Device-wide disk read GiB | 0.05 | 0.98 |

Valid pairs 1. Median paired decode ratio Bhrama / llama 0.03. Insufficient pairs for an interval.
Identical token sequences in 1 pairs. First differing positions are recorded in comparison_results.json.

### Bhrama streaming measurements

| Metric | Median |
|---|---:|
| logical_weight_gib | 12.21 |
| h2d_weight_gib | 11.90 |
| file_read_p50_ms | 0.66 |
| file_read_p95_ms | 1.02 |
| queue_p95_ms | 0.04 |
| read_wait_p95_ms | 1.02 |
| expert_p95_ms | 6.05 |
| host_cache_mib | 248.10 |
| host_hits | 4.00 |
| host_misses | 267.00 |
| host_evictions | 0.00 |
| gpu_hit_ratio | 0.47 |
| gpu_evictions | 11094.00 |
| weight_gap_ms | 5250.18 |
| copy_ms | 5827.15 |
| gemv_ms | 2740.26 |
| overlap_ms | 0.17 |
| pinned_mib | 8.00 |
| kv_vram_mib | 6.00 |
| kv_ram_mib | 0.00 |

## cpu

| Metric | BhramaEngine | llama.cpp |
|---|---:|---:|
| Decode tok/s | 0.55 | 11.72 |
| Prefill tok/s | 0.58 | 8.44 |
| TTFT seconds | 26.06 | 1.78 |
| Token P50 ms | 1782.82 | 82.86 |
| Token P95 ms | 2031.25 | 97.27 |
| Decode seconds | 12.80 | 0.60 |
| Wall seconds | 39.56 | 6.67 |
| Process peak RSS MiB | 1594.54 | 8174.87 |
| System used MiB | 16408.11 | 21829.25 |
| Device-wide peak VRAM MiB | 206.53 | 206.53 |
| GPU weight cache peak / model buffer MiB | 0.00 | N/A |
| Device GPU utilization % | 0.01 | 0.77 |
| GPU max temperature C | 76.00 | 75.00 |
| GPU mean power W | 7.92 | 12.73 |
| Device-wide disk read GiB | 0.14 | 0.49 |

Valid pairs 1. Median paired decode ratio Bhrama / llama 0.05. Insufficient pairs for an interval.
Identical token sequences in 1 pairs. First differing positions are recorded in comparison_results.json.

### Bhrama streaming measurements

| Metric | Median |
|---|---:|
| logical_weight_gib | 32.90 |
| h2d_weight_gib | 0.00 |
| file_read_p50_ms | 0.66 |
| file_read_p95_ms | 0.98 |
| queue_p95_ms | 0.02 |
| read_wait_p95_ms | 1.02 |
| expert_p95_ms | 3.92 |
| host_cache_mib | 511.59 |
| host_hits | 8967.00 |
| host_misses | 37129.00 |
| host_evictions | 36574.00 |
| gpu_hit_ratio | 0.00 |
| gpu_evictions | 0.00 |
| weight_gap_ms | 0.00 |
| copy_ms | 0.00 |
| gemv_ms | 0.00 |
| overlap_ms | 0.00 |
| pinned_mib | 0.00 |
| kv_vram_mib | 0.00 |
| kv_ram_mib | 6.00 |

## Failures

No completed runs reported a failure.

## Limitations

GPU telemetry and physical disk counters are device-wide and include other processes. Windows file cache may serve logical reads without physical reads. GPU weight cache peak and llama model buffer size measure different allocations. The latter includes all GPU model tensors. CPU-mapped model buffers are not equivalent to private committed RAM. Device sampling can miss short peaks. llama.cpp does not expose comparable expert-cache, per-read or weight-transfer metrics through this harness. No cold-cache reset or fixed power limit was applied. Thermal and background activity can affect results. Bootstrap intervals describe paired runs on this machine and do not establish general performance.

All individual timings, telemetry, output IDs, decoded text, exit codes and logs are in comparison_raw.jsonl.

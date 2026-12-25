# Controlled benchmark report

Preset: quick. Output limit: 8 tokens.

Recorded 24 runs, including warm-ups. 18 measured runs completed with the required output length. Expected 18 measured runs. Failures and incomplete runs remain in the raw log.

Decode throughput counts the intervals after the first token. TTFT starts after model loading and context creation. Wall time includes loading, inference, reporting and cleanup. All table values are medians of successful measured runs.

## max_gpu

| Metric | BhramaEngine | llama.cpp |
|---|---:|---:|
| Decode tok/s | 2.69 | 11.17 |
| Prefill tok/s | 2.71 | 9.21 |
| TTFT seconds | 5.53 | 1.63 |
| Token P50 ms | 375.35 | 82.29 |
| Token P95 ms | 436.23 | 142.94 |
| Decode seconds | 2.60 | 0.63 |
| Wall seconds | 8.75 | 8.70 |
| Process peak RSS MiB | 1324.90 | 9592.62 |
| System used MiB | 17213.02 | 24357.47 |
| Device-wide peak VRAM MiB | 4088.53 | 3532.53 |
| GPU weight cache peak / model buffer MiB | 3063.66 | 3097.42 |
| Device GPU utilization % | 25.14 | 6.82 |
| GPU max temperature C | 79.00 | 79.00 |
| GPU mean power W | 16.34 | 14.69 |
| Device-wide disk read GiB | 0.05 | 3.69 |

Valid pairs 3. Median paired decode ratio Bhrama / llama 0.24. Insufficient pairs for an interval.
Identical token sequences in 3 pairs. First differing positions are recorded in comparison_results.json.

### Bhrama streaming measurements

| Metric | Median |
|---|---:|
| logical_weight_gib | 11.34 |
| h2d_weight_gib | 11.11 |
| file_read_p50_ms | 0.23 |
| file_read_p95_ms | 0.38 |
| queue_p95_ms | 0.02 |
| read_wait_p95_ms | 0.39 |
| expert_p95_ms | 1.58 |
| host_cache_mib | 231.26 |
| host_hits | 4.00 |
| host_misses | 253.00 |
| host_evictions | 0.00 |
| gpu_hit_ratio | 0.51 |
| gpu_evictions | 6545.00 |
| weight_gap_ms | 1152.82 |
| copy_ms | 1213.01 |
| gemv_ms | 689.91 |
| overlap_ms | 1.19 |
| pinned_mib | 8.00 |
| kv_vram_mib | 6.00 |
| kv_ram_mib | 0.00 |

## gpu_2g

| Metric | BhramaEngine | llama.cpp |
|---|---:|---:|
| Decode tok/s | 2.36 | 11.93 |
| Prefill tok/s | 2.48 | 8.70 |
| TTFT seconds | 6.06 | 1.73 |
| Token P50 ms | 388.05 | 86.52 |
| Token P95 ms | 525.04 | 104.34 |
| Decode seconds | 2.96 | 0.59 |
| Wall seconds | 9.57 | 8.92 |
| Process peak RSS MiB | 1326.97 | 8884.41 |
| System used MiB | 17090.59 | 23790.75 |
| Device-wide peak VRAM MiB | 2850.53 | 2412.53 |
| GPU weight cache peak / model buffer MiB | 2039.87 | 1976.92 |
| Device GPU utilization % | 25.46 | 4.29 |
| GPU max temperature C | 79.00 | 79.00 |
| GPU mean power W | 16.15 | 14.26 |
| Device-wide disk read GiB | 0.04 | 4.41 |

Valid pairs 3. Median paired decode ratio Bhrama / llama 0.20. Insufficient pairs for an interval.
Identical token sequences in 3 pairs. First differing positions are recorded in comparison_results.json.

### Bhrama streaming measurements

| Metric | Median |
|---|---:|
| logical_weight_gib | 14.11 |
| h2d_weight_gib | 13.85 |
| file_read_p50_ms | 0.22 |
| file_read_p95_ms | 0.36 |
| queue_p95_ms | 0.03 |
| read_wait_p95_ms | 0.38 |
| expert_p95_ms | 1.58 |
| host_cache_mib | 277.88 |
| host_hits | 7.00 |
| host_misses | 300.00 |
| host_evictions | 0.00 |
| gpu_hit_ratio | 0.38 |
| gpu_evictions | 7184.00 |
| weight_gap_ms | 1436.23 |
| copy_ms | 1510.56 |
| gemv_ms | 613.33 |
| overlap_ms | 0.62 |
| pinned_mib | 8.00 |
| kv_vram_mib | 6.00 |
| kv_ram_mib | 0.00 |

## cpu

| Metric | BhramaEngine | llama.cpp |
|---|---:|---:|
| Decode tok/s | 1.54 | 11.30 |
| Prefill tok/s | 2.51 | 7.47 |
| TTFT seconds | 5.99 | 2.01 |
| Token P50 ms | 636.02 | 84.37 |
| Token P95 ms | 688.63 | 104.75 |
| Decode seconds | 4.54 | 0.62 |
| Wall seconds | 11.03 | 8.42 |
| Process peak RSS MiB | 1587.51 | 8172.21 |
| System used MiB | 17413.04 | 22961.43 |
| Device-wide peak VRAM MiB | 206.53 | 206.53 |
| GPU weight cache peak / model buffer MiB | 0.00 | N/A |
| Device GPU utilization % | 0.00 | 0.21 |
| GPU max temperature C | 78.00 | 78.00 |
| GPU mean power W | 12.17 | 12.89 |
| Device-wide disk read GiB | 0.02 | 5.05 |

Valid pairs 3. Median paired decode ratio Bhrama / llama 0.14. Insufficient pairs for an interval.
Identical token sequences in 3 pairs. First differing positions are recorded in comparison_results.json.

### Bhrama streaming measurements

| Metric | Median |
|---|---:|
| logical_weight_gib | 16.36 |
| h2d_weight_gib | 0.00 |
| file_read_p50_ms | 0.21 |
| file_read_p95_ms | 0.35 |
| queue_p95_ms | 0.01 |
| read_wait_p95_ms | 0.38 |
| expert_p95_ms | 1.96 |
| host_cache_mib | 511.63 |
| host_hits | 24633.00 |
| host_misses | 18439.00 |
| host_evictions | 17878.00 |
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

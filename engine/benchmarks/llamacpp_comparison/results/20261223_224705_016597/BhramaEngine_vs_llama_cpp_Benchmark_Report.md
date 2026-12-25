# Controlled benchmark report

Preset: quick. Output limit: 8 tokens.

Recorded 24 runs, including warm-ups. 18 measured runs completed with the required output length. Expected 18 measured runs. Failures and incomplete runs remain in the raw log.

Decode throughput counts the intervals after the first token. TTFT starts after model loading and context creation. Wall time includes loading, inference, reporting and cleanup. All table values are medians of successful measured runs.

## max_gpu

| Metric | BhramaEngine | llama.cpp |
|---|---:|---:|
| Decode tok/s | 0.52 | 14.97 |
| Prefill tok/s | 0.58 | 9.74 |
| TTFT seconds | 25.85 | 1.54 |
| Token P50 ms | 1927.66 | 57.78 |
| Token P95 ms | 2316.12 | 89.35 |
| Decode seconds | 13.57 | 0.47 |
| Wall seconds | 41.08 | 7.73 |
| Process peak RSS MiB | 1485.08 | 9328.79 |
| System used MiB | 16115.99 | 23132.33 |
| Device-wide peak VRAM MiB | 4088.53 | 3532.53 |
| GPU weight cache peak / model buffer MiB | 3063.97 | 3097.42 |
| Device GPU utilization % | 21.36 | 6.13 |
| GPU max temperature C | 77.00 | 77.00 |
| GPU mean power W | 10.79 | 16.00 |
| Device-wide disk read GiB | 0.05 | 0.64 |

Valid pairs 3. Median paired decode ratio Bhrama / llama 0.03. Insufficient pairs for an interval.
Identical token sequences in 3 pairs. First differing positions are recorded in comparison_results.json.

### Bhrama streaming measurements

| Metric | Median |
|---|---:|
| logical_weight_gib | 9.54 |
| h2d_weight_gib | 9.31 |
| file_read_p50_ms | 0.69 |
| file_read_p95_ms | 1.07 |
| queue_p95_ms | 0.04 |
| read_wait_p95_ms | 1.07 |
| expert_p95_ms | 6.32 |
| host_cache_mib | 209.57 |
| host_hits | 1.00 |
| host_misses | 225.00 |
| host_evictions | 0.00 |
| gpu_hit_ratio | 0.59 |
| gpu_evictions | 7097.00 |
| weight_gap_ms | 3777.43 |
| copy_ms | 4244.58 |
| gemv_ms | 3151.60 |
| overlap_ms | 0.43 |
| pinned_mib | 8.00 |
| kv_vram_mib | 6.00 |
| kv_ram_mib | 0.00 |

## gpu_2g

| Metric | BhramaEngine | llama.cpp |
|---|---:|---:|
| Decode tok/s | 0.47 | 14.51 |
| Prefill tok/s | 0.54 | 9.13 |
| TTFT seconds | 27.69 | 1.64 |
| Token P50 ms | 2134.24 | 60.35 |
| Token P95 ms | 2519.46 | 89.52 |
| Decode seconds | 15.05 | 0.48 |
| Wall seconds | 44.19 | 7.02 |
| Process peak RSS MiB | 1296.68 | 8385.07 |
| System used MiB | 15889.26 | 22234.71 |
| Device-wide peak VRAM MiB | 2896.53 | 2406.53 |
| GPU weight cache peak / model buffer MiB | 2039.98 | 1976.92 |
| Device GPU utilization % | 22.95 | 5.67 |
| GPU max temperature C | 77.00 | 77.00 |
| GPU mean power W | 10.86 | 14.84 |
| Device-wide disk read GiB | 0.04 | 0.28 |

Valid pairs 3. Median paired decode ratio Bhrama / llama 0.03. Insufficient pairs for an interval.
Identical token sequences in 3 pairs. First differing positions are recorded in comparison_results.json.

### Bhrama streaming measurements

| Metric | Median |
|---|---:|
| logical_weight_gib | 12.21 |
| h2d_weight_gib | 11.90 |
| file_read_p50_ms | 0.69 |
| file_read_p95_ms | 1.07 |
| queue_p95_ms | 0.04 |
| read_wait_p95_ms | 1.07 |
| expert_p95_ms | 6.05 |
| host_cache_mib | 248.10 |
| host_hits | 4.00 |
| host_misses | 267.00 |
| host_evictions | 0.00 |
| gpu_hit_ratio | 0.47 |
| gpu_evictions | 11094.00 |
| weight_gap_ms | 5266.86 |
| copy_ms | 5883.72 |
| gemv_ms | 2777.50 |
| overlap_ms | 0.13 |
| pinned_mib | 8.00 |
| kv_vram_mib | 6.00 |
| kv_ram_mib | 0.00 |

## cpu

| Metric | BhramaEngine | llama.cpp |
|---|---:|---:|
| Decode tok/s | 0.53 | 10.89 |
| Prefill tok/s | 0.55 | 8.18 |
| TTFT seconds | 27.46 | 1.83 |
| Token P50 ms | 1915.72 | 86.50 |
| Token P95 ms | 2149.36 | 106.50 |
| Decode seconds | 13.30 | 0.64 |
| Wall seconds | 42.07 | 7.16 |
| Process peak RSS MiB | 1587.02 | 7888.60 |
| System used MiB | 16230.42 | 21614.81 |
| Device-wide peak VRAM MiB | 206.53 | 206.53 |
| GPU weight cache peak / model buffer MiB | 0.00 | N/A |
| Device GPU utilization % | 0.00 | 0.43 |
| GPU max temperature C | 77.00 | 76.00 |
| GPU mean power W | 8.72 | 13.08 |
| Device-wide disk read GiB | 0.08 | 0.49 |

Valid pairs 3. Median paired decode ratio Bhrama / llama 0.05. Insufficient pairs for an interval.
Identical token sequences in 3 pairs. First differing positions are recorded in comparison_results.json.

### Bhrama streaming measurements

| Metric | Median |
|---|---:|
| logical_weight_gib | 33.21 |
| h2d_weight_gib | 0.00 |
| file_read_p50_ms | 0.66 |
| file_read_p95_ms | 1.02 |
| queue_p95_ms | 0.02 |
| read_wait_p95_ms | 1.07 |
| expert_p95_ms | 4.09 |
| host_cache_mib | 511.28 |
| host_hits | 9091.00 |
| host_misses | 37467.00 |
| host_evictions | 36911.00 |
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

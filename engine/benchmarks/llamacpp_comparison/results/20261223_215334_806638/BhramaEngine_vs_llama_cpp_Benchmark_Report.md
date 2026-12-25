# Controlled benchmark report

Preset: full. Output limit: 64 tokens.

Recorded 16 runs, including warm-ups. 12 measured runs completed with the required output length. Expected 60 measured runs. Failures and incomplete runs remain in the raw log.

Decode throughput counts the intervals after the first token. TTFT starts after model loading and context creation. Wall time includes loading, inference, reporting and cleanup. All table values are medians of successful measured runs.

## max_gpu

| Metric | BhramaEngine | llama.cpp |
|---|---:|---:|
| Decode tok/s | 0.53 | 21.55 |
| Prefill tok/s | 0.56 | 37.45 |
| TTFT seconds | 229.39 | 3.44 |
| Token P50 ms | 1877.74 | 43.85 |
| Token P95 ms | 2362.85 | 58.90 |
| Decode seconds | 119.65 | 2.92 |
| Wall seconds | 350.80 | 12.84 |
| Process peak RSS MiB | 1985.02 | 12784.38 |
| System used MiB | 16732.87 | 26464.78 |
| Device-wide peak VRAM MiB | 4088.53 | 3548.53 |
| GPU weight cache peak / model buffer MiB | 3063.97 | 3097.42 |
| Device GPU utilization % | 28.77 | 15.53 |
| GPU max temperature C | 77.00 | 77.50 |
| GPU mean power W | 8.83 | 16.03 |
| Device-wide disk read GiB | 0.74 | 3.44 |

Valid pairs 6. Median paired decode ratio Bhrama / llama 0.02. Insufficient pairs for an interval.
Identical token sequences in 0 pairs. First differing positions are recorded in comparison_results.json.

### Bhrama streaming measurements

| Metric | Median |
|---|---:|
| logical_weight_gib | 63.19 |
| h2d_weight_gib | 61.92 |
| file_read_p50_ms | 0.69 |
| file_read_p95_ms | 1.02 |
| queue_p95_ms | 0.04 |
| read_wait_p95_ms | 1.07 |
| expert_p95_ms | 6.32 |
| host_cache_mib | 511.84 |
| host_hits | 64.00 |
| host_misses | 1083.00 |
| host_evictions | 519.00 |
| gpu_hit_ratio | 0.69 |
| gpu_evictions | 66050.00 |
| weight_gap_ms | 34268.20 |
| copy_ms | 41740.30 |
| gemv_ms | 36472.95 |
| overlap_ms | 23.90 |
| pinned_mib | 8.00 |
| kv_vram_mib | 36.00 |
| kv_ram_mib | 0.00 |

## gpu_2g

| Metric | BhramaEngine | llama.cpp |
|---|---:|---:|
| Decode tok/s | N/A | N/A |
| Prefill tok/s | N/A | N/A |
| TTFT seconds | N/A | N/A |
| Token P50 ms | N/A | N/A |
| Token P95 ms | N/A | N/A |
| Decode seconds | N/A | N/A |
| Wall seconds | N/A | N/A |
| Process peak RSS MiB | N/A | N/A |
| System used MiB | N/A | N/A |
| Device-wide peak VRAM MiB | N/A | N/A |
| GPU weight cache peak / model buffer MiB | N/A | N/A |
| Device GPU utilization % | N/A | N/A |
| GPU max temperature C | N/A | N/A |
| GPU mean power W | N/A | N/A |
| Device-wide disk read GiB | N/A | N/A |

Valid pairs 0. Median paired decode ratio Bhrama / llama N/A. Insufficient pairs for an interval.
Identical token sequences in 0 pairs. First differing positions are recorded in comparison_results.json.

### Bhrama streaming measurements

| Metric | Median |
|---|---:|
| logical_weight_gib | N/A |
| h2d_weight_gib | N/A |
| file_read_p50_ms | N/A |
| file_read_p95_ms | N/A |
| queue_p95_ms | N/A |
| read_wait_p95_ms | N/A |
| expert_p95_ms | N/A |
| host_cache_mib | N/A |
| host_hits | N/A |
| host_misses | N/A |
| host_evictions | N/A |
| gpu_hit_ratio | N/A |
| gpu_evictions | N/A |
| weight_gap_ms | N/A |
| copy_ms | N/A |
| gemv_ms | N/A |
| overlap_ms | N/A |
| pinned_mib | N/A |
| kv_vram_mib | N/A |
| kv_ram_mib | N/A |

## cpu

| Metric | BhramaEngine | llama.cpp |
|---|---:|---:|
| Decode tok/s | N/A | N/A |
| Prefill tok/s | N/A | N/A |
| TTFT seconds | N/A | N/A |
| Token P50 ms | N/A | N/A |
| Token P95 ms | N/A | N/A |
| Decode seconds | N/A | N/A |
| Wall seconds | N/A | N/A |
| Process peak RSS MiB | N/A | N/A |
| System used MiB | N/A | N/A |
| Device-wide peak VRAM MiB | N/A | N/A |
| GPU weight cache peak / model buffer MiB | N/A | N/A |
| Device GPU utilization % | N/A | N/A |
| GPU max temperature C | N/A | N/A |
| GPU mean power W | N/A | N/A |
| Device-wide disk read GiB | N/A | N/A |

Valid pairs 0. Median paired decode ratio Bhrama / llama N/A. Insufficient pairs for an interval.
Identical token sequences in 0 pairs. First differing positions are recorded in comparison_results.json.

### Bhrama streaming measurements

| Metric | Median |
|---|---:|
| logical_weight_gib | N/A |
| h2d_weight_gib | N/A |
| file_read_p50_ms | N/A |
| file_read_p95_ms | N/A |
| queue_p95_ms | N/A |
| read_wait_p95_ms | N/A |
| expert_p95_ms | N/A |
| host_cache_mib | N/A |
| host_hits | N/A |
| host_misses | N/A |
| host_evictions | N/A |
| gpu_hit_ratio | N/A |
| gpu_evictions | N/A |
| weight_gap_ms | N/A |
| copy_ms | N/A |
| gemv_ms | N/A |
| overlap_ms | N/A |
| pinned_mib | N/A |
| kv_vram_mib | N/A |
| kv_ram_mib | N/A |

## Failures

No completed runs reported a failure.

## Limitations

GPU telemetry and physical disk counters are device-wide and include other processes. Windows file cache may serve logical reads without physical reads. GPU weight cache peak and llama model buffer size measure different allocations. The latter includes all GPU model tensors. CPU-mapped model buffers are not equivalent to private committed RAM. Device sampling can miss short peaks. llama.cpp does not expose comparable expert-cache, per-read or weight-transfer metrics through this harness. No cold-cache reset or fixed power limit was applied. Thermal and background activity can affect results. Bootstrap intervals describe paired runs on this machine and do not establish general performance.

All individual timings, telemetry, output IDs, decoded text, exit codes and logs are in comparison_raw.jsonl.

# CUDA backend • 1.3 candidate

The [profile](BhramaEngine_1_3_Profiling_Report.md) and local Nsight Systems trace in build/v13/trace.nsys-rep separate allocator traffic from kernel duration. The initial two-output trace recorded 2,168 allocation and free calls apiece. The cache now indexes projections by offset, checks size, and reuses retired equal-size allocations. A staged miss can bypass admission. A completed result download separates live epochs. See [hybrid execution](BhramaEngine_1_3_Hybrid_Execution_Report.md).

The CUDA Q5_K specialization decodes packed weights in the projection kernel for a single activation or a prompt tile. These measurements use resident weights, CUDA events and the same projection slices as the CPU test.

| Median milliseconds | Batch | Control | Candidate |
|---|---:|---:|---:|
| Q5_K attention output | 1 | 0.1673 | 0.0776 |
| Q5_K attention output | 8 | 0.8819 | 0.1369 |
| Q6_K expert down | 1 | 0.0368 | 0.0372 |
| Q6_K expert down | 8 | 0.0569 | 0.0642 |

[Raw measurements](../../benchmarks/v13/isolated_gpu_tile.csv) include dispatch, event waits and numerical deviation. The Q6_K result shows why the Q5_K gain cannot be generalized. The native hybrid route still computes attention projections on CPU. The Q5_K CUDA slice alone cannot explain the MoE speedup. On this 4 GiB GPU the 18.63 GB checkpoint cannot be fully resident.

Compute Sanitizer memcheck reported zero errors on the projection test and a two-output real MoE run with a 512 MiB GPU cap. Local logs are build/v13/memcheck.log and moe-memcheck.log. Nsight Compute denied performance counter access (ERR_NVGPUCTRPERM). Occupancy, cache misses, memory throughput and scheduler stalls remain unverified. No CUDA graph or general grouped-expert CUDA kernel was added.
## Device routing check

The [two-token validation](../../benchmarks/v13/placement.jsonl) reported 24 offloaded layers in GPU mode. CPU placement reported zero GPU layers, VRAM, H2D, D2H and KV device traffic. Both used the local Qwen2.5 0.5B checkpoint. New [CPU placement fixtures](../../tests/dense_cpu_placement.py) enforce zero KV transfers with explicit CPU and automatic attention. Model weights, templates and sampling flags were not changed.

# BhramaEngine Step 8 — Persistent CUDA execution pipeline

## Summary

A persistent activation workspace and a first connected GPU layer path are implemented. For each resident GPU layer, normalization, quantized Q/K/V projection, Q/K normalization, RoPE, output projection, residuals, FFN normalization, gate/up projection, SiLU gating, down projection and residual accumulation are queued on the device. Activations remain on device across those operations and successive resident layers. The engine still crosses to the host for Q/K/V cache writes and the current host-facing attention interface. This is a hybrid pipeline, not a fully GPU-resident transformer.

The GPU was already occupied by another application during this work. Initial `nvidia-smi` readings were 99% utilization, 89°C and 2,893/4,096 MiB used; later readings were 47%, 87.5°C and 2,818/4,096 MiB. Consequently, no controlled end-to-end model throughput result is reported.

## Architecture and transfer map

Model inspected: Qwen2.5-3B-Instruct-Q4_K_M GGUF, 36 layers, hidden size 2,048, feed-forward size 11,008, 16 query heads, 2 KV heads, head dimension 128, context length 32,768, and 151,936 vocabulary entries. Benchmark context is commonly 512.

| Operation and location | Transfer before Step 8 | Transfer after Step 8 | Necessity / possible residency |
|---|---:|---:|---|
| GGUF model weights (`GGUFFile::load`, `TransformerEngine::load`) | Memory mapped host weights; selected layer weights copied H2D once during load | Same | Needed for GPU GEMV. Only the contiguous layer prefix that fits the budget is uploaded. |
| Token embedding (`forward_into`) | CPU dequantizes token embedding | 8,192 B H2D to start each forward token on GPU | CPU dequantization remains; embedding lookup/dequantization kernel is not implemented. |
| Each layer's seven projections (`matmul`, `BhramaEngine_cuda.cu`) | 93,184 B H2D + 114,688 B D2H per GPU layer, synchronously, for Q/K/V/O/gate/up/down inputs and outputs | No per-projection H2D; device GEMVs chain on persistent buffers | Removed because intermediate activations and projection results stay in the workspace. |
| Q/K/V post-processing (`forward_into`) | CPU bias, Q/K RMSNorm and RoPE | GPU bias, RMSNorm and RoPE | Remains on GPU; Q/K/V are then copied to host for KV cache writes and current attention API. Q+K+V D2H = 10,240 B per GPU layer. |
| KV writes (`KVCache` / `FlashKVCacheStorage`) | Host K/V | Host K/V remains authoritative | Not yet device-direct. At context 512 with 16-token blocks, one KV block is 32,768 B; each migrated block is copied H2D once and may later be copied D2H on eviction. |
| CUDA attention (`FlashKVCacheStorage::run_cuda_attention`, `attention.cu`) | Query H2D 8,192 B + pointer table H2D (for 512 context: 256 B) + output D2H 8,192 B; each call synchronizes | Same host-facing interface | Query/output device-pointer API remains future work. If FlashKV is disabled or CUDA attention fails, CPU attention runs. |
| Attention output to next projection | Host result uploaded H2D 8,192 B | Same, after either CPU or host-facing CUDA attention | Can be removed by a device-query/device-output attention API. |
| Output projection (`forward_into`) | Legacy GPU matmul had H2D input + D2H logits | Device GEMV; logits D2H 607,744 B only when all layers and output weights fit. Otherwise hidden state D2H 8,192 B then CPU output projection. | Token sampling remains CPU-side. |

Before Step 8, the projection round trips alone were **207,872 B (203 KiB) per layer**, or about **7.14 MiB** over 36 layers per token, excluding attention and KV movement. With the new path, the 7 projection H2D/D2H pairs are eliminated. The remaining Q/K/V host cache boundary, host-facing attention boundary, optional KV residency movement, and final logits/hidden-state boundary are listed above.

The GGUF remains memory mapped and unchanged. Quantized formats unsupported by the CUDA GEMV are not offloaded; their layers use CPU execution. Supported formats are checked before layer placement.

## Persistent buffers and VRAM budget

`BhramaEngine_cuda.cu` now allocates activation slots once at model load: X, normalized X, attention output, Q, K, V, FFN gate, FFN up and logits. Capacities derive from model dimensions, so different hidden, KV, FFN, vocabulary and sequence sizes are handled. No activation `cudaMalloc`/`cudaFree` occurs per token or layer. Layer kernels use the default CUDA stream with ordered launches; the existing attention engine retains its own stream and synchronizes before returning. Host boundaries complete before their buffers are reused. Release synchronizes before freeing buffers.

The startup budget now subtracts a 320 MiB display/runtime safety reserve, up to the configured FlashKV budget (256 MiB default), and 8 MiB for attention scratch when FlashKV is enabled. Persistent scratch and activation capacity, pre-uploaded norm/bias/RoPE vectors, layer weights and output weights are counted against the remaining model budget. Placement stops at the first layer that does not fit; allocation failures free partial allocations and leave later layers on CPU. KV's default VRAM budget is explicitly set to 256 MiB so the tier manager and transfer allocator use the same limit.

For this GGUF, the layer projection weights occupy about 1,590 MiB in total and the tied token embedding/output matrix is about 243 MiB. The new activation plus legacy transfer scratch uses about 1.32 MiB for these dimensions, before norm/RoPE vectors, CUDA runtime, KV and attention scratch. In the controlled run, free VRAM at load was 3,295.7 MiB; all 36/36 layers were placed on the GPU and the engine reported 1,836.4 MiB reserved.

## GPU coverage and numerical validation

Implemented GPU operations for resident layers: quantized GEMV (existing supported kernels), RMSNorm, bias addition, RoPE, residual addition and SiLU multiplication. CUDA attention remains separately implemented in FlashKV and still copies query/output through host memory. CPU embedding dequantization, CPU sampling, host KV writes, CPU attention fallback and CPU suffix layers remain.

CUDA execution primitive tests cover F32 GEMV, RMSNorm, RoPE, bias, residual and SiLU against CPU formulas. The test reported max absolute, max relative and mean absolute errors of **0** for its test vectors. This is primitive-level validation; full transformer layer intermediate comparisons were not run.

Existing CUDA attention validation compares GQA outputs against the CPU reference across contexts 1–2,048 and reports max absolute error **5.36442e-7**, max relative error **3.86099e-4**, mean absolute error **1.62993e-8**; its FlashKV integration comparison reported max absolute error **1.19209e-7**. These cover the attention kernel, not the integrated transformer pipeline.

## Tests and measurements

- CUDA-enabled Release build: passed with CUDA 12.8 / MSVC 2022, architectures 75/86/89.
- CUDA-enabled CTest: **11/11 passed**, including KV transfer, attention and new CUDA execution primitive tests.
- CUDA-disabled Release build: passed.
- CUDA-disabled CTest: **8/8 passed**.
- CUDA attention test timings were collected while another application occupied the GPU and are not controlled performance measurements. For non-model-shaped test cases, context 512 measured 1.93 ms CPU attention versus 16.58 ms CUDA wall time (6.13 ms reported kernel time); context 2,048 measured 9.38 ms CPU versus 41.06 ms CUDA wall (33.44 ms kernel). The end-to-end comparison below disabled FlashKV, so it measures GPU transformer layers with CPU attention fallback.

### Matched end-to-end CPU/CUDA comparison

Run artifacts: [comparison report](cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/report.md), [CSV results](cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/results.csv), [GPU telemetry](cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/gpu_samples.csv), [raw GPU server log](cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/raw/02_gpu_server.log). The same CUDA-enabled Release executable was used in CPU and GPU modes. All settings used Qwen2.5-3B-Instruct-Q4_K_M, context 512, temperature 0, identical prompt, 64-token generation, 16-token warmup, and five measured requests with cache-reset requests between measurements. Configurations ran CPU 8, GPU auto-offload, CPU 12. FlashKV was disabled for all runs; the GPU run therefore used CPU attention fallback.

| Configuration | Successful runs | Mean decode tok/s | Median tok/s | Mean TTFT | Process CPU utilization | Peak process working set |
|---|---:|---:|---:|---:|---:|---:|
| CPU, 8 threads | 5/5 | 5.608 | 5.527 | 7.736 s | 632% | 2,046.2 MiB |
| CUDA auto-offload, 36/36 layers resident | 5/5 | 23.293 | 22.881 | 1.638 s | 99% | 2,047.5 MiB |
| CPU, 12 threads | 5/5 | 5.583 | 5.552 | 7.731 s | 925% | 2,046.6 MiB |

CUDA was **4.15x** faster than CPU 8-thread mean and **4.17x** faster than CPU 12-thread mean. Mean TTFT was about 79% lower. CPU 8 and 12 means differed by less than 0.5%, so 12 threads did not improve this measured CPU configuration. Process CPU utilization is process CPU seconds divided by request wall time and can exceed 100% on multicore CPUs.

The half-second Windows `nvidia-smi` sampler recorded 467 samples for the complete run, peaking at 94% GPU utilization and 2,224 MiB total GPU memory used. These are GPU-wide counters, include desktop/compositor use, and are not process-specific; WDDM did not expose per-process GPU memory here. Peak process RAM is Windows peak working set, not a decode-only sample. H2D/D2H byte counts remain derived from buffer sizes and transfer sites; CUDA runtime transfer counters were not collected. The result supports the persistent CUDA layer path on this GPU/model/context, but does not establish behavior with FlashKV/CUDA attention enabled or on other GPUs.

An initially interrupted runner attempt used repeated configuration groups; it was stopped and excluded. The linked result is the corrected five-repetition comparison.

## Changed files

- `BhramaEngine.cpp`: VRAM budget/placement, GPU layer path, CPU fallback and inference error handling.
- `BhramaEngine_cuda.cu`, `BhramaEngine_cuda.cuh`: persistent activation allocation and device operation API.
- `CMakeLists.txt`: modular CUDA execution library and CUDA execution test.
- `tests/test_cuda_execution.cpp`: primitive correctness test.
- `benchmarks/cuda_persistent_pipeline_step8.md`: this audit and implementation report.
- `benchmarks/cuda_persistent_pipeline/compare_cpu_gpu.py`: matched CPU/CUDA benchmark runner with Windows process and GPU-wide telemetry collection.
- `benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/`: matched run data and logs.

Pre-existing CUDA attention and FlashKV changes in the workspace were preserved.

## Next required measurement

Further work, if pursued, is a matched FlashKV/CUDA-attention versus CPU-attention benchmark and explicit CUDA transfer timing/counters. This result only establishes the persistent layer path with CPU attention fallback.

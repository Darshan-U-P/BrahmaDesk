# BhramaEngine — Engineering Summary & Benchmark Report

**Source Directory:** [Main/engine](file:///d:/all%20project/Projects/AI%20projects/BrahmaDesk/BrahmaDesk-Phase1-Starter/Main/engine)  
**Current Engine Version:** `BhramaEngine v0.3.1 (native-cpp20+avx2+cuda+cache)`

---

## 1. What Was Built & Optimized

### Core Engine ([BhramaEngine.cpp](file:///d:/all%20project/Projects/AI%20projects/BrahmaDesk/BrahmaDesk-Phase1-Starter/Main/engine/BhramaEngine.cpp) & [BhramaEngine_cuda.cu](file:///d:/all%20project/Projects/AI%20projects/BrahmaDesk/BrahmaDesk-Phase1-Starter/Main/engine/BhramaEngine_cuda.cu))
- **Native GGUF v2/v3 Loader:** Windows memory-mapped I/O (`CreateFileA` + `MapViewOfFile`) with BPE / SentencePiece / byte-fallback tokenizer.
- **Supported architectures** Dense Qwen2 and Qwen2.5 after native validation. See [current policy](COMPATIBILITY.md).
- **Supported Quantizations:** `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q6_K` (both CPU and CUDA).
- **3 Core Placement Modes (`--load-mode`):**
  - `gpu` — Full GPU offload (auto-fits layers into VRAM with 320 MiB headroom).
  - `cpu+ram` — CPU-only with full `PrefetchVirtualMemory` RAM warming.
  - `cpu+ram+ssd+gpu` — Tiered offloading (GPU VRAM for hot layers, bounded 512 MiB RAM prefetch, SSD mmap + `.bcache`).
- **Runtime Caching & Speedups (`v0.3.0`):**
  - **SSD `.bcache` (`--ssd-cache-dir`):** Persists pre-dequantized F32 norms/biases and RoPE `sin`/`cos` tables to disk for fast reload.
  - **Precomputed RoPE & Norm/Bias Caches:** Eliminates per-token `pow`/`cos`/`sin` and norm/bias dequantization.
  - **Zero-Allocation `ForwardScratch`:** Reuses scratch buffers across tokens.
  - **Prefix KV-Cache Reuse:** Multi-turn requests sharing a token prefix skip re-evaluating cached prefix tokens.
- **CPU SIMD & Multithreading (`v0.3.1`):**
  - **Runtime CPUID + XGETBV Detection (`supports_avx2_fma()`):** Dispatches AVX2 + FMA kernels for `Q8_0`, `Q4_0`, `Q4_K`, and `Q6_K` with automatic scalar fallback.
  - **Lock-Free `PersistentThreadPool`:** Replaced mutex/condition-variable dispatch with `alignas(64)` atomic spin-then-yield synchronization.

---

## 2. Numerical Validation (Scalar vs AVX2 + FMA)

Tested across 100 randomized trials (`N = 2048`) in `test_quant_accuracy.cpp` (MSVC `/O2 /arch:AVX2`):

| Quantization | Max Absolute Error | Max Relative Error | Status |
|--------------|-------------------|-------------------|--------|
| `Q8_0` | `0.000152588` | `0.000330895` | **PASS** |
| `Q4_K` | `0.000335693` | `7.56337e-06` | **PASS** |
| `Q6_K` | `0.00112915` | `1.28922e-05` | **PASS** |

---

## 3. Observed Benchmark Results

**Test Hardware:** Intel i7-11800H (8 cores / 16 threads) + NVIDIA GeForce RTX 3050 Ti Laptop GPU (4096 MiB VRAM, CUDA 12.8)  
**Test Model:** `Qwen2.5-3B-Instruct-Q4_K_M.gguf` (`1,840.5 MB`, `arch=qwen2`, 36 layers, `embd=2048`, `ctx=1024`, `temperature=0.0`, SSE streaming)

### A. Mode Comparison (`v0.3.0` Baseline, 8 Threads)
| Mode | Startup | Cold TTFT | Warm Prefix TTFT | Decode Speed | Notes |
|------|---------|-----------|------------------|--------------|-------|
| **Full GPU (`gpu`)** | `1.07s` | `0.890s` | `0.021s` (**42× faster**) | **27.87 – 29.04 tok/s** | `36/36` layers on RTX 3050 Ti |
| **CPU + RAM (`cpu+ram`, Scalar)** | `0.53s` | `12.862s` | `0.002s` | **1.95 – 2.00 tok/s** | `0/36` GPU layers |
| **Tiered Cold (`cpu+ram+ssd+gpu`)** | `1.03s` | `0.880s` | `0.021s` | **28.38 – 28.62 tok/s** | `36/36` GPU + `ssd_cache=created` |
| **Tiered Warm (`cpu+ram+ssd+gpu`)** | `1.02s` | `0.837s` | `0.022s` | **26.90 – 27.33 tok/s** | `36/36` GPU + `ssd_cache=hit` |

### B. CPU Speedup: Scalar vs AVX2 + FMA (`cpu+ram`, 8 Threads, 32 Tokens)
| Metric | Before (Scalar) | After (AVX2 + FMA) | Speedup |
|--------|-----------------|--------------------|---------|
| **Cold TTFT** | `12.862s` | **`4.019s`** | **3.20× faster** |
| **Cold Total (32 tok)** | `28.396s` | **`8.747s`** | **3.25× faster** |
| **Decode Speed** | `2.00 tok/s` | **`6.56 tok/s`** | **3.28× faster** |
| **Warm Prefix Total** | `15.903s` | **`6.681s`** | **2.38× faster** |

---

## 4. Known Gaps / Next Milestones
1. **CPU Thread-Sweep Benchmark:** Run the 5-rep sweep (`1, 2, 4, 8, 12, 16` threads) in [strict_benchmark.py](file:///C:/Users/ASUS/.gemini/antigravity/brain/3ac3cd20-a2c0-4c37-a920-c5ce65f63931/scratch/strict_benchmark.py) to find the optimal thread count vs memory bandwidth.
2. **CUDA On-Device Pipeline:** Keep activations & KV-cache on GPU between layers to eliminate per-matmul `H2D`/`D2H` copies.
3. **Additional Formats & Architectures:** Add `Q5_K`, `Q3_K`, `Q2_K`, `IQ*` quantizations and MoE (`qwen2moe` / `qwen3moe`) routing.

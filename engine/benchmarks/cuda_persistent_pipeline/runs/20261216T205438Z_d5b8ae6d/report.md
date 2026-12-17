# Matched CPU and persistent CUDA pipeline comparison

Run: `20261216T205438Z_d5b8ae6d`
Model: `C:\Users\ASUS\AppData\Roaming\brahma-desk\models\Qwen2.5-3B-Instruct-Q4_K_M.gguf`
Engine: `D:\all project\Projects\AI projects\BrahmaDesk\BrahmaDesk-Phase1-Starter\Main\engine\build_step8_cuda\Release\BhramaEngine.exe`
Context 512; max generation 64; temperature 0; five measured repetitions/configuration, with 16-token warmup and cache-reset requests.
Configurations are interleaved CPU 8, GPU auto-offload, CPU 12. CUDA run uses automatic layer placement, FlashKV disabled, and CPU attention fallback to match the prior CPU mode.

| Mode | Successful runs | Mean decode tok/s | Median tok/s | Mean TTFT | Mean process CPU | Peak process RAM |
|---|---:|---:|---:|---:|---:|---:|
| CPU 8 threads | 5/5 | 5.608 | 5.527 | 7.736 s | 632.0% | 2046.2 MiB |
| CUDA auto-offload | 5/5 | 23.293 | 22.881 | 1.638 s | 99.0% | 2047.5 MiB |
| CPU 12 threads | 5/5 | 5.583 | 5.552 | 7.731 s | 925.3% | 2046.6 MiB |

GPU telemetry: 467 samples at 0.5-second intervals; peak sampled utilization 94.0%; peak total VRAM used 2224.0 MiB.
GPU telemetry includes desktop/compositor use, not only this process. Per-process VRAM is not available through this WDDM counter.

See `results.csv`, `gpu_samples.csv`, `summary.json`, and raw server/SSE logs for details.
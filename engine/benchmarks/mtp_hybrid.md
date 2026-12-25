# Hybrid prediction benchmark

Llama 3.2 1B Instruct Q4_K_M on an i7-11800H and RTX 3050 Ti Laptop GPU, Samsung NVMe D: drive. Native CUDA Release CLI. Six threads, 4 MiB staging, 128 MiB packed RAM cache and 1 MiB each for KV RAM and KV VRAM. Fresh process and KV directory per run. One warmup pair then six measured pairs per GPU budget, reversing order each pair. Windows file cache and GPU power were uncontrolled.

Prompt “The capital of France is” produced the same 16 tokens in all 28 runs. Time to first byte includes startup. Decode speed uses 15 intervals from the first flushed byte through the last visible token. Wall time includes exit. Times in seconds.

| GPU weight budget | Prediction | Median first byte | Median decode tok/s | Decode range | Median wall |
|---|---|---:|---:|---:|---:|
| 256 MiB | off | 2.370 | 2.065 | 2.043–2.104 | 9.746 |
| 256 MiB | lookup 4 | 2.435 | 2.024 | 1.972–2.088 | 9.970 |
| 640 MiB | off | 0.733 | 14.690 | 14.062–15.378 | 1.861 |
| 640 MiB | lookup 4 | 0.750 | 14.701 | 14.225–14.876 | 1.876 |

- 256 MiB had a -2.01% change in median decode rate. Prediction was faster in 1 of six pairs.
- 640 MiB had a +0.07% change in median decode rate. Prediction was faster in 3 of six pairs.

The checkpoint uses prompt lookup. Width 4 means one base token plus up to three drafts. Verification is sequential. This test measures neither trained auxiliary heads nor MoE. Logical file reads may be served from Windows cache. The reported bytes are not a measurement of physical SSD traffic.

[Raw measurements](mtp_hybrid.json) · [Run script](mtp_hybrid.py)

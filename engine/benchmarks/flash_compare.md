# FlashKV predictive prefetch benchmark

Llama 3.2 1B Instruct Q4_K_M on a Samsung NVMe SSD, RTX 3050 Ti Laptop and i7-11800H. Native CUDA Release CLI. Only --kv-prefetch changed within pairs. Token drafting was off (--mtp 1). This tests historical KV blocks predicted for upcoming layers, independent of predicting future words or expert routing.

Each pair used a fresh process and fresh KV directory per mode. One warmup pair was excluded per configuration. Mode order alternated. Six CPU threads, 4 MiB staging, 128 MiB RAM weight cache, 1 MiB KV RAM and 1 MiB KV VRAM to force spills. Five input tokens including BOS. All runs produced the same text within each configuration. Compare within rows at the same output length and GPU budget.

Median decode speed uses N−1 intervals between first and last token selection. First byte includes startup, and wall time includes exit. Logical reads may be served by Windows cache. Neither physical SSD throughput nor GPU power was controlled.

| GPU MiB | Tokens | Pairs | Off tok/s | On tok/s | Change | On faster | First byte off/on (s) | Total off/on (s) | Median predictive SSD reads on |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 640 | 16 | 6 | 14.925 | 14.031 | -5.99% | 2/6 | 0.747/0.770 | 1.865/1.977 | 0 |
| 640 | 48 | 6 | 10.481 | 10.677 | +1.88% | 6/6 | 0.747/0.751 | 5.341/5.270 | 627 |
| 256 | 32 | 4 | 1.828 | 1.828 | -0.02% | 2/4 | 2.494/2.466 | 19.568/19.544 | 115 |

Raw results and [benchmark script](flash_compare.py)

- [640 MiB, 16 tokens](flash_640_16.json)
- [640 MiB, 48 tokens](flash_640_48.json)
- [256 MiB, 32 tokens](flash_256_32.json)

# Hybrid expert streaming and token prediction

This experimental engine CLI path supports single-file GGUFs with separate SwiGLU projections. The existing native preview entry point accepts optional GPU execution. Desktop placement, server support and registry statuses have not changed.

## Run

From the engine directory in PowerShell, choose a private, unused cache directory on your SSD.

```powershell
$cache = Join-Path 'D:\model\flashkv_stream' ([guid]::NewGuid().ToString())
& .\build\phase14_cuda\Release\BhramaEngine.exe --experimental-cpu -m 'D:\model\Llama-3.2-1B-Instruct-Q4_K_M.gguf' -p 'The capital of France is' -n 16 -t 6 --weight-stream-mb 4 --weight-cache-mb 128 --expert-vram-mb 640 --flash-kv-dir $cache --kv-ram-mb 1 --kv-vram-mb 1 --mtp 4
```

The tiny KV budgets intentionally cause spills during this short test. Increase them for longer contexts. CUDA exact attention must accommodate at least one layer's visible KV blocks. CPU attention supports sliding windows. Omit both VRAM arguments for CPU execution. Never share a live cache directory between sessions.

## Responsibilities

- The CPU computes attention projections, routing, top-K and weighted aggregation. The selected experts use explicit range reads, two host staging buffers and an LRU packed-weight cache. Dense Llama FFNs use the same projection path. Other model weights remain mapped. File bytes delivered can include OS cache hits.
- Use --stream-ffn to opt in with default host budgets. --weight-stream-mb sets total double buffering. --weight-cache-mb sets packed host cache capacity. --expert-vram-mb enables CUDA GEMV and SwiGLU, retaining activations between the three projections. The device weight budget includes one half-staging-size tile and the LRU cache. Allow 12 MiB more for activations plus runtime, KV and driver allocations. CUDA failures stop generation.
- A persistent worker prefetches the previous token's experts at the same layer while attention runs. Only complete experts fitting the prediction budget are considered. CPU routing determines actual demand. Use --no-expert-prefetch for comparison. This policy can increase reads when routing changes.
- --flash-kv-dir enables the existing tiered storage and layer prefetcher. --kv-ram-mb and --kv-vram-mb are independent of weight budgets. CUDA KV is opt-in. Preview attention uses exact selection. The existing sparse selection experiment remains separate.
- --mtp N includes the base token, from 1 (default) to 8. Independent auxiliary heads named mtp.2.weight through mtp.N.weight have GGUF dimensions [hidden, vocabulary] and predict future offsets from the same normalized hidden vector. Models without these heads use prompt lookup. Every candidate is verified serially by greedy decoding before reuse of its embedding. A mismatch discards the suffix. This does not implement vendor-specific recurrent MTP modules or a batched speculative speedup.

## Evidence

Windows, i7-11800H, RTX 3050 Ti Laptop. Run from the engine directory with Python, psutil-free standard library and the built CUDA executable.

```powershell
python benchmarks/hybrid_local.py build/phase14_cuda/Release/BhramaEngine.exe D:\model\Llama-3.2-1B-Instruct-Q4_K_M.gguf
```

[Raw local measurements](../../benchmarks/hybrid_local.json) cover one warmup pair and three measured pairs in alternating order, fresh processes, six CPU threads, 16 requested tokens. Median total process time was 1.847 s baseline and 1.895 s hybrid. All outputs matched. This short dense test showed no speed advantage. Each hybrid run reported 81 evictions, 80 restorations, 912 weight cache hits on the GPU and 1,280 FFN kernels. Four of eight verified prompt-lookup candidates matched. OS cache and clocks were uncontrolled.

[Generated test cases](../../tests/native_hybrid.py) exercise grouped Mixtral and Qwen3 MoE, numbered legacy Mixtral, FP32 and Q8_0, top-one and top-two routing, forced eviction, tiled GPU-only weight staging, wrong predictions, and independent heads. The FP32 stress case matched 14 of 18 expert predictions and read 18 MiB compared to 15 MiB without prediction. GPU scores were checked against CPU with absolute tolerance 2e-5 and relative tolerance 1e-5. No real MoE or trained MTP checkpoint was available for this validation. No large-model performance claim follows from the fixtures.

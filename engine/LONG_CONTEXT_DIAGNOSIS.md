# Hybrid prefill diagnosis

Calibration before changing execution (mapped, 6 workers, 20/48 GPU layers).
At 255 and 511 input tokens the attention stage grew from 12.01 to 26.44 s
of 38.70 and 70.49 s prefill. CPU experts took 11.66 and 20.70 s.
Weight reads took 17 and 32 ms. Cache waits fell from 2.62 to 0.41 s.
CPU compute and CUDA wait counters overlap these spans. Attention includes
projections. This does not isolate all 26.44 s as KV lookup cost.

Hybrid prefill advances one position per forward. Each CPU attention head
re-enters the locked FlashKV metadata path per historical key and value.
Test one intervention: reuse each contiguous block base within its existing
acquire/release interval. Keep the same order, precision and fallback.

## Results on Qwen3-30B-A3B Q4_K_M

Windows, i7-11800H, RTX 3050 Ti 4 GB, 32 GB RAM. One pass per mode,
greedy eight-token requests, 2048 context. See benchmarks/latency/long-context.csv.
HTTP first text in seconds, mapped versus experimental blocks:

| Input | Mapped | Blocks |
|---|---:|---:|
|256|42.70|41.88|
|512 (34 reused)|76.57|78.10|
|1024 (34 reused)|timeout|timeout|
|1734|timeout|timeout|

The 1734 mapped row is archived from PR 15 (28 reused), blocks started fresh.
They establish failure only. Shorter length probes repeat a single word.
Timeout kills the benchmark process tree at 120 s per request, with small timer
overhead. Missing stages and hashes are unknown. No engine remained after tests.
Live cancellation and long-term stability were not independently validated.

At 512 mapped, the broad attention stage took 28.77 s but the narrower attention
counter was 4.60 s. FlashKV recorded zero SSD reads. At 160 ms per uncached
token, 1706 positions would take about 273 s if linear, versus a 70 ms budget.
Single-position hybrid prefill is too slow across multiple stages. Eliminating
per-token block address resolution alone did not solve it. Next isolate
projection and CPU expert dispatch costs before considering hybrid batching.

At 512, RSS was 11841 vs 11843 MiB. At 1024 both approached 12 GiB.
A single long-run sample showed 13.1 GiB RSS and 3.9 GiB private commit.
Mapped residency, private copies, projection cache, staging, KV and retained
allocator pages cannot be separated by subtraction. No paging cause established.
No memory budget added. VRAM is device-wide. No physical disk counters.

Existing grouped CPU mode combines selected expert rows into two pool calls
per layer. On hello/repeat/code, median decode was 6.73 vs 5.93 tok/s mapped.
Repeat was slower (7.47 vs 8.33). No grouped code changed. No sustained
8–10 tok/s claim. All five completed pairs matched token IDs (40 tokens).
24 native, 16 backend and 3 profiling tests passed. Keep defaults unchanged.

## Reproduce from engine with a Release build and backend Python environment

Use a fresh output name per invocation. For the other runs substitute mapped,
blocks or grouped and cases long or hello,repeat,code as appropriate.

~~~powershell
python benchmarks/latency/desktop.py probe --exe build/v265_cuda/Release/BhramaEngine.exe --model D:/model/Qwen3-30B-A3B-Q4_K_M.gguf --backend-python (Get-Command python).Source --profile --mode blocks --cases 256,512,1024 --threads 6 --tokens 8 --limit 120
python benchmarks/latency/summarize.py build/latency/probe
~~~

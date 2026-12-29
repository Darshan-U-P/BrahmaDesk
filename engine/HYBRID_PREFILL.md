# Hybrid prefill prototype (2.6.6 development)

Based on PR #16. The release and default placement are unchanged.

## Feasibility and design

* The old prefill loop allowed a chunk larger than one only with every layer and the output head resident on CUDA. The GPU scratch allocator already bounds capacity. The hybrid boundary downloaded only one residual and the CPU suffix used one absolute position.
* CUDA projections accept rows. NeoX RoPE indexes the table from the absolute chunk start plus row. FlashKV writes contiguous row ranges split at block boundaries. CUDA scores and values mask each row to its own prefix. A failed direct batch requests a smaller chunk through the existing retry path.
* CUDA routing accepts a batch, but the existing multirow expert path iterates an unordered expert map. That can change reduction order. Hybrid mode invokes the existing single-row router and experts in row order on device after batched attention. No new grouping or asynchronous pipeline. Router indices still synchronize with the host.
* One activation slab crosses the GPU/CPU boundary per chunk. CPU layers consume the same slab layer by layer. Each row uses the existing vector operations and scratch, appends its K/V at the row position, then attends only through that position. CPU experts are still per row, not matrix-matrix kernels. Only the last row produces prompt logits. No duplicate weights or decode batching.
* Only mixed placement, mapped Qwen3 MoE with exact FlashKV and workspace capacity above one is eligible. The experiment is capped at two or four rows. CPU-only retains one row. A serial CPU suffix, per-row routing and GPU/host synchronization limit potential speedup.

## Reproduction

From engine in PowerShell with backend dependencies and psutil in the active Python environment, a Release CUDA build and fresh output names. Each request has a 120-second watchdog. The harness raises on timeout. Summarize the partial run anyway.

~~~powershell
foreach ($mode in 'mapped','hybrid2','hybrid4') {
    python benchmarks/latency/desktop.py "check-$mode" --exe build/v265_cuda/Release/BhramaEngine.exe --model D:/model/Qwen3-30B-A3B-Q4_K_M.gguf --backend-python (Get-Command python).Source --profile --mode $mode --cases 256,512,1024 --threads 6 --tokens 8 --limit 120
    python benchmarks/latency/summarize.py "build/latency/check-$mode"
}
python benchmarks/latency/check_hybrid.py build/latency/check-mapped build/latency/check-hybrid2 build/latency/check-hybrid4
~~~

For the cancellation test use a new run name, hybrid4 and --cases hello,repeat,code --cancel-check.

## Measured results

One pass on i7-11800H, 32 GB RAM and RTX 3050 Ti Laptop 4 GB. Qwen3-30B-A3B
Q4_K_M, six threads, 2048 context, 20/48 GPU layers, eight greedy outputs.
Mapped is the archived exact-before run from PR #16, not an interleaved rerun.
Synthetic prompts repeat a word. API TTFT excludes startup. Throughput uses
uncached tokens. The 512 and 1024 requests reused 34 prefix positions.

|Input|Mapped TTFT / tok/s prefill|Two rows|Four rows|
|---|---|---|---|
|256|42.70 / 6.00|35.61 / 7.20|36.26 / 7.07|
|512|76.57 / 6.25|64.88 / 7.37|63.59 / 7.52|
|1024|timeout|timeout|timeout|

All four completed comparisons matched 32/32 generated IDs. No retries.
At 512 the four-row run used 120 chunks including a final two-row chunk.
Attention including projections fell from 28.77 s to 21.63 s. Decode was
5.60, 5.90 and 4.73 tok/s respectively. The slower four-row observation
requires repetition. No sustained speedup or decode non-regression claim.
No parity result at 1024, so 1734 was skipped.

See benchmarks/latency/hybrid266.csv. CPU compute is instrumented prompt
wall time, not total processor time. GPU kernels, waits and transfer counters
cover the request and overlap host stages. Do not sum them. RSS includes
mapped pages, VRAM is device-wide. Logical FP32 KV is calculated from the
GGUF dimensions (48 layers x 4 KV heads x 128 x K/V x 4 bytes per position).
Physical cache allocation and tier residency were not isolated. Timed-out
requests have no completed stage trace.

24 CUDA-build and 20 CPU-only CTests passed including causal attention and
four-position NeoX RoPE coverage. 16 backend and 3 profiler tests passed.
CPU-only Qwen2.5 0.5B produced identical four-token output with either flag.
A separate hybrid4 smoke test cancelled during prefill, recovered to next
first text in 6.18 s and matched 24/24 IDs across hello, replay and code.
No engine process remained. ID checks do not prove bitwise logits or all
expert indices. Leave this experimental. Do not promote to release.

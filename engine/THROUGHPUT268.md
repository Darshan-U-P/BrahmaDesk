# v2.6.8 decode throughput experiment

Stacked on PR #18, 6b5e222. This is the expert-buffer reuse experiment.
No changes to prefill, routing, quantization, placement defaults, or the released app.

## Decision

The 20-layer reference warm request had 3,866 misses and as many evictions.
It spent 7.47 s on CPU matrix work, 3.44 s in expert-cache waits including
1.76 s in expert copies, over 128 forwards. CPU matrix work remains the
largest aggregate. The preceding Q4_K change already shares input sums.
The placement pilot showed offloading 32 layers reduced CPU work but
increased cache stalls. It also showed no universal advantage to concurrent
projections. Consecutive layers need the previous residual. No new overlap.
The most directly removable cost was repeated allocation in the miss path:
up to three frees and three allocations for one replacement. Eliminating
all non-copy wait at 20 layers would save at most about 13.2 ms/forward,
roughly 8.6 tok/s from 7.70, assuming all other costs stayed fixed. This is
an optimistic bound on that component, not a prediction.

BHRAMA_REUSE_EXPERT_BUFFERS=1 permits synchronous reuse during mapped MoE
decode only. After normal frequency-aware LRU victim selection, require the
same three individual buffer sizes and no pending async copy. Overwrite in
default-stream order after the preceding GEMVs, without an extra device
barrier. Remove the old key first and publish the new expert only after
three successful copies. Partial failures release all buffers and return
the existing miss fallback. Otherwise the original allocation path remains.
The number of hits, experts selected and bytes uploaded should not change.

## Protocol

Windows, i7-11800H, 32 GB RAM, RTX 3050 Ti Laptop 4 GB. Same Qwen3-30B-A3B
Q4_K_M GGUF, 2048 context, six workers, grouped CPU experts, Q4_K sums,
greedy sampling via the local desktop backend. First request per process
warms weights and prompt. Subsequent requests reuse the same prompt. Timing
uses 127 intervals from 128 native output IDs. No startup or TTFT in decode.
Stage timings and byte counters cover 128 forwards including the final unused
forward. Nested spans must not be summed. Logical transfer counters do not
measure physical bus traffic. Activation plus KV counters exclude expert
uploads. CUDA event diagnostics serialize operations and are a separate pair
per placement, never pooled into throughput. Device VRAM is system-wide,
RSS is engine process memory. Cache waits include copies and synchronization.
CUDA event waits overlap device execution and include profiling overhead.

Run from engine with CUDA Release build, backend dependencies and psutil.
Use unused run names. The harness enforces 120 seconds per request.
Pair by warm index within each placement. The first 20-layer reference used
the original PR #18 executable. Subsequent tests use the new binary with
the experimental switch off or on. Reproduction can use the new binary for both.

~~~powershell
foreach ($n in 20,32) {
  foreach ($v in 'base','reuse') {
    foreach ($suffix in '','-diag') {
      $name = "through268-$n-$v$suffix"
      $flags = @()
      if ($v -eq 'reuse') { $flags += '--reuse-expert-buffers' }
      $count = 2
      if (!$suffix) { $count = 4; $flags += '--counts-only' }
      python benchmarks/latency/desktop.py $name --exe build/v265_cuda/Release/BhramaEngine.exe --model D:/model/Qwen3-30B-A3B-Q4_K_M.gguf --backend-python (Get-Command python).Source --profile --mode grouped --q4-sums --layers $n --cases decode128 --tokens 128 --threads 6 --repeats $count --limit 120 @flags
      python benchmarks/latency/summarize.py "build/latency/$name"
    }
  }
}
python benchmarks/latency/throughput268.py build/latency
~~~

## Measured throughput

| GPU layers | buffers | median tok/s (min–max) | interval / p95 ms | warm TTFT ms | peak RSS / device MiB | CPU / GPU % | cache hit % |
|---|---|---|---|---|---|---|---|
|20|original|7.681 (7.657–7.696)|127.66 / 154.19|33|14293 / 3679|18.62 / 32.59|81.12|
|20|reuse|7.419 (7.385–7.583)|132.27 / 156.59|27|14293 / 3687|19.18 / 32.51|81.12|
|32|original|6.869 (6.802–7.147)|140.32 / 194.47|35|14293 / 3673|14.15 / 37.71|70.25|
|32|reuse|7.418 (7.269–7.582)|131.86 / 170.57|35|14293 / 3679|15.19 / 38.57|70.25|

Medians of three requests except ranges and peaks. Engine CPU normalized
to the whole processor. First run of each process excluded. All measured
pairs at 32 improved (+8.0% median), all at 20 regressed (-3.4%). The order
was original then reuse at 20, reversed at 32, with separate processes.
GPU peak temperatures in table order were 75, 77, 87 and 87 C. Temperature,
power and OS cache were not locked. One synthetic request repeated in blocks
cannot establish a universal gain. The older 64-token test used another
prompt. Do not interpret its 6.451 tok/s as the control for these changes.

| GPU layers | buffers | CPU matrix | CPU experts | GPU expert host span | cache wait | expert copy | attention incl. projections | routing |
|---|---|---|---|---|---|---|---|---|
|20|original|60.45|31.64|28.75|26.56|13.65|41.63|16.97|
|20|reuse|64.08|33.62|24.37|22.22|16.01|45.07|19.43|
|32|original|45.46|19.85|61.85|57.47|30.21|32.77|15.34|
|32|reuse|44.53|19.74|53.66|49.53|36.12|31.82|15.04|

Median ms per forward. At 20 layers 2,069 of 3,867 replacements reused
the triple, at 32 layers 4,930 of 9,748. Expert uploads were unchanged at
87.37 and 218.08 MB per forward respectively. Copy wall time rose while
overall wait fell. Removing a prior free can move synchronization into the
copy. Timing does not isolate DMA. Sampling was under 0.1 ms per forward.
Stick with the original 20-layer grouped Q4_K-sums configuration. The
prototype is only a candidate for high-churn setups.

## Feasibility

30–40 tok/s requires 25–33.3 ms per entire token. At the fastest placement,
CPU matrix work alone took 60.45 ms, a conditional ceiling of 16.5 tok/s
even if everything else vanished. The CPU read 1.196 GB of logical packed
matrix payload per forward. 30–40 tok/s requires 35.9–47.9 GB/s of effective
CPU matrix throughput plus GPU work. At 32 layers the cache wait alone
exceeds the target interval even with reuse. These are schedule-specific
bounds, not measured physical bandwidth limits. More VRAM for resident
experts plus a GPU-resident model path could remove both CPU matrix work
and miss-driven uploads. No tested placement establishes that such a system
could reach the target.

## CUDA diagnostics

Separate warm 128-output requests with per-operation CUDA event synchronization.
Totals in ms, not additive. Upload/download events cover instrumented wrappers
only. Expert copies are host timed separately. The counts-only runs above
are the throughput comparison. All raw warm records are in
benchmarks/latency/throughput268.csv (diagnostic=1 for event runs).

| GPU layers | buffers | GPU kernel events | event wait | upload | download | expert copies |
|---|---|---|---|---|---|---|
|20|original|3683|3719|5.59|53.49|1471|
|20|reuse|3767|3748|7.03|57.18|1814|
|32|original|4508|4435|7.55|104.42|3750|
|32|reuse|4371|4178|6.99|109.91|3939|

At 20/32 layers VRAM held 875/837 experts after warmup with no predictive
uploads. Activation plus KV H2D/D2H totals were 295/295 and 169/169 MB
respectively per warm request. The change targets allocation churn, not
transfer volume. Q4_K dequantization remains fused with the existing AVX2/FMA
and CUDA dots. No claim of isolated unpack or kernel launch timing.

## Validation

All 768 paired measured IDs matched. The checker also verified the warmups
and event runs against the reference sequence, and identical per-pair hit,
miss, eviction and upload-byte counts. This is not a proof of identical
logits on all models. Native CTest passed 24/24 CUDA and 20/20 CPU-only,
including router, quantized kernels and cache tests. Three profiler and
35 focused backend tests passed (one warning). A separate full-mode
hello/repeat/code cancellation test with reuse active recovered after
prefill cancellation to first text in 5.73 s and matched replay IDs.
No engine remained running. Explicit cache tests cover failed partial write,
pending async entry, mismatched sizes and 1,000 replacements with bounded
live allocations. No extended leak soak or mid-kernel cancellation test.

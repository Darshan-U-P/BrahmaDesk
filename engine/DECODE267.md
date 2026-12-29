# BhramaEngine 2.6.7 decode experiment

Based on PR #17. Only the opt-in mapped and grouped decode paths can reuse Q4_K
activation sums. No prefill, sampling, placement, expert selection or default
policy change. The CSV generator corrects a counting bug: 64 emitted tokens
span 63 inter-token intervals. Earlier reports counting 64 in this span
overstated speed. The desktop harness runs the source backend and native
server over HTTP/SSE, excluding renderer and model startup.

## Diagnosis and experiment

A detailed pre-change CUDA profile of the 50-token code prompt showed about
71 ms of CPU matrix work per forward on the first warm repeat. The AVX2 Q4_K
dot computed the same eight-lane input sums for the minimum correction in
every output row. Compute them once per CPU matrix and, in grouped mode,
share them across selected gate/up matrices. Grouped down rows retain their
per-expert inputs and ordinary dots. Scratch is reused after the worker pool
joins. The paired-add tree, FMA order and packed weights are unchanged.
Q4_K unpacking remains fused with GEMV, so there is no separate dequantizer
duration. Do not sum CPU matrix, attention, routing, expert and wait spans:
the operation spans include their nested matrix work and waits.

## Reproduce

From engine with a Release CUDA build and active backend Python environment,
using fresh run directories:

~~~powershell
foreach ($key in 'mapped0','mapped1','grouped1','grouped0') {
  $mode = $key.TrimEnd('0','1')
  $opt = @()
  if ($key.EndsWith('1')) { $opt = @('--q4-sums') }
  python benchmarks/latency/desktop.py "d267-$key" --exe build/v265_cuda/Release/BhramaEngine.exe --model D:/model/Qwen3-30B-A3B-Q4_K_M.gguf --backend-python (Get-Command python).Source --mode $mode --threads 6 --cases code --tokens 64 --repeats 4 --profile --counts-only --limit 120 @opt
  python benchmarks/latency/summarize.py "build/latency/d267-$key"
}
python benchmarks/latency/decode267.py build/latency
~~~

Pair by warm request index within each mode. One warmup per process.
The order reverses for grouped to reduce order bias. Temperature and power
were not locked. This is one repeated prompt with complete prompt KV reuse,
not a test of arbitrary prompts. TTFT in the CSV is warm first text.
Native latency uses first to last token. Stage and transfer totals include
the existing extra forward after the last token (64 forwards), unlike the
63 timed intervals. Timings in ms, bytes decimal, RSS process-wide, VRAM
device-wide. GPU utilization and total CPU are sampled across warm requests;
engine CPU is normalized over logical cores. Zero CUDA event times in
counts-only mode mean unavailable. The trace fields cuda_h2d_calls and
cuda_d2h_calls contain bytes, confirmed in Sample, and are renamed here.
Activation bytes are a subset of activation plus KV, expert uploads separate.

## Results

Intel i7-11800H, 32 GB, RTX 3050 Ti Laptop 4 GB, Windows, six CPU threads,
2048 context, 20 of 48 layers on GPU. Qwen3-30B-A3B Q4_K_M in hybrid
SSD mode. See benchmarks/latency/decode267.csv. Entries are medians across
three warm runs except ranges and peaks. Interval p95 is the median of
per-request nearest-rank p95. Each measured run passed the 120 s watchdog.

| Mode | tok/s min / median / max | interval / p95 ms | warm API TTFT ms | engine CPU / GPU % | peak RSS / VRAM MiB |
|---|---|---|---|---|---|
| mapped | 5.723 / 5.883 / 5.898 | 163.5 / 214.1 | 33 | 18.8 / 28.1 | 13616 / 3679 |
| mapped sums | 6.124 / 6.213 / 6.252 | 155.9 / 191.3 | 33 | 18.1 / 29.5 | 13616 / 3681 |
| grouped | 6.005 / 6.081 / 6.280 | 156.8 / 208.8 | 21 | 19.0 / 26.1 | 13616 / 3679 |
| grouped sums | 6.057 / 6.451 / 6.553 | 150.8 / 197.3 | 38 | 18.3 / 30.8 | 13616 / 3679 |

Mapped improved in three pairs, grouped in two. Peak GPU temperature
78-80 C across configurations. All 384 paired token comparisons matched.
No evidence here for broad workload generalization. Keep off by default.

Grouped sums median per-forward ms: attention including projections 47.35
(narrow attention 14.01), CPU experts 38.92, GPU experts 33.72 (cache wait
31.13, expert copy 14.82), routing 20.62, output projection 14.45, sampling
0.058, weight access outside matrix compute 0.012. CPU matrix work across
stages fell from 80.42 to 73.45 ms, mapped from 84.11 to 76.65 ms. GPU
expert host spans include stalls and deferred device work. All modes had
8200 hits and 2040 misses per warm request (80.08%). Transfer counters
were unchanged: 92.00 MB expert H2D and 2.30 MB each way for activation
plus KV per forward. These are logical copy sizes, not hardware counters.

## Feasibility

Measured 1.196 GB CPU matrix payload per forward (row count times packed
stride, excluding separate router). Grouped sums achieves 16.3 GB/s of
logical matrix payload during CPU compute. At unchanged CPU cost alone the
serial ceiling is 13.6 tok/s even with all other work free. The observed
end-to-end envelope is roughly 6-7. Required CPU weight rates for 30 and
40 are 35.9 and 47.9 GB/s. Windows reports two 64-bit 3200 MT/s modules:
51.2 GB/s ideal if independent channels, before competing traffic. CUDA
reports 6001 MHz, 128 bits, about 192 GB/s nominal DDR. GPU packed matrices
in the first 20 layers represent about 0.672 GB per forward using GGUF
dimensions and eight selected experts, excluding router and KV. PCIe 4 x8
reported during testing permits about 15.75 GB/s per direction before
protocol overhead. At 30-40 tok/s expert uploads alone require 2.76-3.68
GB/s. These are ideal rates and payload estimates, not measured bus bandwidth.
Caches, physical reads, launch cost and sustained bus saturation were not
isolated. No absolute silicon ceiling follows from this test.

The target requires 25-33 ms for the entire token. Current CPU matrix time
alone exceeds this by over 2x. The best hardware candidate is enough VRAM
for the full quantized model plus KV, activations and headroom, with a
device-resident execution path. This could remove CPU GEMVs and expert
uploads on misses. It does not guarantee 30-40 tok/s.

## Diagnostic timing and tests

For device event sampling omit --counts-only and use a new run name.
The last warm mapped reference / sums diagnostic requests recorded 38400
sampled kernel calls each, 2005.50 / 2344.47 ms kernel events, 2126.04 /
2401.45 ms event synchronization, 3.41 / 3.45 ms activation H2D and
30.60 / 34.74 ms D2H. The sample destructor waits on each event. The
diagnostic requests were slower with sums (10.97 vs 11.89 s first-to-last)
and are excluded from the low-overhead pairs. These counters cover the
instrumented wrappers only. Wait overlaps kernel time and is not a
measurement of native launch overhead. No isolated launch or physical
DRAM/PCIe counters were available in the harness.

24 CUDA-build CTests, 20 CPU-only CTests, 16 backend tests and 3 latency
tests passed. Native packed tests compare ordinary and prepared Q4_K
dots on randomized inputs when AVX2/FMA is supported. No default change.

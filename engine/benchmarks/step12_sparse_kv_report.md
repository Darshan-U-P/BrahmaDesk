# Step 12 | Optional sparse decode

Keep exact attention as the default. Importance at 50% is the most promising trial here. It retained 134/138 greedy choices on a narrow continuation test and reduced cached 8192-token request time by 21%. Four of six generated sequences matched. It still changed outputs and raised short-prose perplexity. No sparse mode meets an established quality threshold.

## Execution

Use --flash-kv --attention-backend cuda --prefill-mode auto --kv-selection importance --kv-selection-percent 50 --kv-selection-recent-window 16 --kv-selection-stats. For a fixed count replace the percentage with --kv-selection-budget 32. Sparse modes require a positive recent window and exactly one budget. Percentages round up over the live block count including the partial block. Default block width is 16, adjustable with --kv-block-size. --kv-prefetch on is independent. --kv-selection exact preserves full attention. No new model or storage format.

The selector in storage/bhrama_flash_kv/selection.hpp returns sorted per-layer block ordinals before lookup. Empty means exact. Recent takes the newest blocks. Importance fills the protected tail with the highest peak scaled QK logits across all heads of the last exact prompt query. Hybrid reserves block zero if the tail leaves room, then uses the same ranking. Ties favor earlier positions. This is an untrained heuristic, not a reproduction of MFlashKV. See step12_sparse_kv_architecture_audit.md for the research distinction.

The CUDA summary reuses idle fallback output buffers during direct execution and copies a float per block before the existing completion event. Score and sorted ID vectors cost about 144 KiB per 8192-token sequence across 36 layers, plus temporary selected IDs and vector capacity. Ranking refreshes after prompt extension. Budget and tail update each decode step. Repeated prompts reuse the immutable ranking. Newly generated blocks outside the tail have no fresh importance score. This may harm long generations. No extra full KV scan.

Step 10 can ask the same selector for future layers before issuing I/O. Its existing scheduler owns staging, overlap and deduplication. A new prefill cancels outstanding sparse predictions and drains in-flight work. Selected blocks are restored on demand and pinned through completion. Only complete earlier blocks are omitted, so compacted length preserves the current row offset. Keys retain absolute RoPE. The CUDA softmax uses just selected positions. Exact prefill populates every block. Omitted history remains allocated and recoverable. CPU and partial placement remain exact. Invalid or missing rankings, oversized summaries and budgets covering the entire history use dense attention. Direct staging failure retains the existing exact host fallback for that layer. No semantic error detector can recover lost context automatically.

## Measurement

Qwen2.5-3B-Instruct Q4_K_M, RTX 3050 Ti laptop, 36/36 GPU layers, 8256 capacity, Step 11 auto prefill 64 rows, 640 MiB KV. Run benchmarks/step12_sweep.py from engine root. Raw args, requests, SSE, logs, temperature and traces are in step12_runs. The main series begins 20261217_075619. Earlier folders include a 32-token-block exact control, a 16-token logit control, fixed four-block pilots and a failed launcher trial where the legacy hybrid label omitted FlashKV. The name collision was corrected before measured runs.

At each length one progressive extension and four identical cache hits generate 12 greedy pieces each. Then a separate cached 24-token forced continuation records logits, outside performance timing. It overwrites only the generated suffix, which the next extension replaces. Each mode had identical repeated streams within every group. Decode uses 11 intervals through HTTP completion. Each extension has n=1. Mode order and laptop clocks were uncontrolled. The early exact run was substantially faster at short lengths than Step 11. Avoid causal claims about short-context differences. See performance.csv for mean, median and population variance across five requests and separately across four hits, extension TTFT, prefill, transfer counts, hit rates and peaks.

|Tokens|Exact|Exact prefetch|Recent 50%|Importance 50%|Hybrid 50%|Hybrid 25%|
|---:|---:|---:|---:|---:|---:|---:|
|128|29.76|21.96|22.57|22.78|22.83|22.97|
|512|21.26|16.68|19.68|19.62|19.71|21.17|
|1024|15.40|12.67|16.55|16.57|16.56|19.52|
|2048|10.04|8.58|12.62|12.63|12.57|16.40|
|4096|5.66|5.12|8.53|8.52|8.51|12.47|
|8192|3.02|2.95|5.07|5.05|4.78|7.60|

Mean decode tok/s above. At 8192, exact / importance 50 / hybrid 25 averaged 6.25 / 4.93 / 4.37 s for the whole cached request. Extension totals were 173.87 / 172.31 / 172.04 s with 170.02 / 170.16 / 170.74 s TTFT. Prefill stayed near 24.7 new tokens/s. Peak whole-device VRAM was 2854 MiB for every mode. Process peak was about 2048 MiB. No demonstrated capacity savings.

For the same cached cases attention wall time per 12 tokens was 3518 / 2105 / 1405 ms. Selected block visits 221616 / 111024 / 55728, skips 0 / 110592 / 165888, CPU selection time 0 / 3.52 / 1.88 ms. GPU summary cost is included in extension timing. Block bytes in the CSV are full logical block spans, not measured DRAM traffic. Resident H2D including tables and activations was 1871232 / 986496 / 544128 bytes.

### SSD pressure

128 actual tokens, 1 MiB RAM and 1 MiB VRAM KV. SSD payload estimates sum successful demand restores times block bytes and asynchronous prefetch read bytes. They exclude headers and OS caching. Cached means cover four requests. Prefetch useful/queued covers the process including warmup.

|Mode|Decode tok/s|Cached SSD bytes|Cached H2D bytes|Useful / queued|
|---|---:|---:|---:|---:|
|Exact|1.27|115212288|127531392|off|
|Exact prefetch|1.59|117571584|127531392|5019 / 5947|
|Recent 50|2.57|58589184|70894464|off|
|Importance 50|2.54|58589184|70894464|off|
|Hybrid 50|2.54|58589184|70894464|off|
|Hybrid 50 prefetch|3.37|61341696|70894464|4782 / 5431|

### Quality

quality.csv reports all six actual lengths. The teacher trace uses 24 identical target IDs about computer execution. First logits are exact for all modes. Greedy agreement excludes that trivial first choice. KL is exact to candidate in nats over all 24 positions. Generated agreement uses all 12 decoded pieces. At 8192 all sparse modes matched 11 pieces but changed the sequence.

|Mode|8192 max / mean absolute error|8192 KL|Greedy across lengths|Identical streams by length|Prose perplexity|
|---|---:|---:|---:|---:|---:|
|Exact with or without prefetch|0 / 0|0|138/138|6/6|9.28 (off)|
|Recent 50|3.601 / .282|.02067|101/138|2/6|485.97|
|Importance 50|3.190 / .271|.01950|134/138|4/6|9.94|
|Hybrid 50|3.142 / .270|.01930|134/138|4/6|10.00|
|Hybrid 25|6.454 / .554|.06239|119/138|2/6|160.51|

probes.json covers four authored explanatory passages, 24 held-out answer tokens each. Perplexity is exp of pooled mean negative log likelihood on the raw engine distribution. Small diagnostic set only. The length sweep repeats one answer under different amounts of padding and cannot establish general quality. Four additional tasks at 489–495 tokens tested a code word, number, arithmetic and a city twice each. Exact, importance and both hybrid modes scored 8/8. Recent scored 0/8. Its window omitted the early facts. The tasks are short, and even successful answers can conceal changes elsewhere in the distribution.

## Regression and limitations

Release CTest passed 12/12 CUDA and 9/9 CPU-only. Added boundary, tie, missing metadata and noncontiguous softmax checks. Existing cancellation, SSD restore, reset, failed transfer and shutdown tests remain enabled. No injected device failure during a live model request. CPU-only CLI fallback returned the same four tokens with selection exact and hybrid. A full-retention hybrid trace matched exact byte for byte. The 32-token exact control matched ten streams at 128 and 512. Step 11 frozen hashes verified. Long-context sparse SSD quality and other models remain untested. No commits or pushes.

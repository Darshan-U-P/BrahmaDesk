# Step 10 predictive KV prefetch

## Implementation record

The [initial audit](step10_prefetch_architecture_audit.md) covers Step 9 ownership, transfer sites and the scheduling diagram. Existing reference means were 26.43 tok/s hybrid CUDA, 24.44 GPU FlashKV, 17.55 FlashKV CPU attention and 6.24 CPU. The new lengths and prompt differ from that workload.

| Stage | Changes and evidence | Remaining concern at the stage |
|---|---|---|
|1. Audit|Read the clean 24ede66 checkout and recorded the ownership gap. No source changes or tests.|Standalone prefetch did not publish device pointers.|
|2. Scheduling|Added per-cache controls in core/kv_cache/kv_cache_storage.hpp and admission logic in flash_kv.cpp/.hpp.|Scheduling still needed the layer hook.|
|3. Transformer|BhramaEngine.cpp calls schedule before QKV and supports CLI controls.|SSD requests needed bounded lifetime.|
|4. SSD|async_io.cpp/.hpp support retiring payloads. prefetch_engine.cpp joins same-ID reads. Enabled Release assertions in test_prefetch_engine.cpp. Combined stages 2–4 passed CUDA 11/11 and CPU 8/8.|No integrated GPU promotion yet.|
|5. CUDA|prefetch_engine.cpp/.hpp pin RAM during copies. flash_kv.cpp takes ownership on completion.|Resource pressure required dedicated tests.|
|6. Overlap|Nonblocking polls at layer entry, wait for matching demand. Stages 5–6 passed CUDA 11/11 and CPU 8/8.|No background completion thread.|
|7. Pressure|eviction_manager.cpp/.hpp report spills, and FlashKV rejects or cancels lower priority work.|Reused LRU ages initially wasted all SSD reads.|
|8. Statistics|BhramaEngine.cpp emits cumulative PREFETCH statistics. PrefetchEngine records requests and waits. FlashKV separates resident and speculative lookups.|Wait and service timers overlap.|
|9. Validation|Extended test_prefetch_engine.cpp with pressure, failure, reset and promotion checks. CUDA 11/11 and CPU 8/8 after stages 7–9 and again after correcting LRU refresh.|Failure tests cover invalid submission and failed tier transition, not a physical GPU fault.|
|10. Benchmark|step10_compare.py saves HTTP payloads, exact SSE replies, GPU samples and counters in step10_runs.|Results below.|

## Scheduling and storage

Enable with --flash-kv --attention-backend cuda --kv-prefetch on --kv-prefetch-stats. Default is off. Controls are --kv-prefetch-lookahead (1), --kv-prefetch-max-inflight (4), --kv-prefetch-ram-mb (8), --kv-prefetch-vram-mb (8). A single request ceiling also caps transfers. Contiguous KV bypasses the scheduler.

The trigger uses actual layer order, aligned offsets and the causal prefix. Only completed historical blocks qualify. The writable block is excluded. Nearer layers submit first at high priority. Further requests use the low queue. All-resident histories bypass the per-block scan. FlashKV serializes scheduling, demand, publication, and reset. Workers use the existing SSD backend and its checksum checks. Multiple compatible requests are queued together. Files remain separate. If RAM is full, the scheduler can leave the result in bounded staging until demand makes room. A failed read preserves SSD ownership and normal demand can retry. Irrecoverable storage errors fail inference.

When headroom permits, a completed read can advance into RAM-to-device transfer on a poll. The transfer engine holds pinned staging and device references. The source block stays referenced until CUDA completion. Publication transfers the allocation ID to FlashKV, updates both tier and metadata, then attention pins the table through its own completion event. The GPU may overlap I/O and nonblocking copies with projections or attention. No new device-wide barrier is used. Host allocation, D2H eviction and attention completion can still serialize work.

Admission checks staging limits and tier headroom. When VRAM is full and RAM has room, at most one cold unpinned block outside the active layer and lookahead window can be demoted for the nearest prediction. Demand can cancel queued reads and drain competing copies. Reset drains work before releasing managers. The existing SSD LRU now receives a touch on prefetch restoration. The first 1 MiB per tier stress run wasted all 2493 completed reads. After the fix the [64-token pressure run](step10_pressure_final.txt) used 1760 of 2528 requests (69.62%) and wasted 768 (30.38%). It completed 2501 reads totaling 81952768 bytes and 27 speculative H2D transfers totaling 884736 bytes. The run includes checkpoint downloads, so it is unsuitable for throughput comparisons. All 2304 layer calls used direct attention. CPU and GPU argmax matched at lengths 1, 16, 17 and 64. Max absolute logit error was 8.30e-5.

## Counter interpretation

Queued counts admitted logical blocks. Repeated submissions are deduplicated by block ID. Resident predictions avoid I/O. Useful means a completed prediction reached a successful attention call before eviction, counted once. Wasted means an unconsumed completed prediction was displaced or discarded. Late means demand advanced an unfinished request, including reads awaiting RAM admission. Useful fraction divides useful by useful plus wasted. Ordinary GPU cache hits divide already resident, non-prefetch lookups by total lookups. Demand counts block promotions or host restores. No requests means usefulness is undefined. Device residency is distinct from prompt prefix reuse.

SSD latency sums worker read times. Staging includes host allocation/copy and may include eviction. CUDA event timing covers all KV H2D migrations. Transfer bytes in PREFETCH count successful speculative device staging. METRICS includes activation, pointer table and KV traffic. Attention preparation wall time includes block lookup, staging and pinning. Blocked SSD and H2D counters time explicit joins. These intervals overlap and cannot be summed. No isolated time-saved estimate is inferred.

## End-to-end measurements

The [complete hybrid run](step10_runs/20261217_051636/rows.json) and [FlashKV and CPU run](step10_runs/20261217_042601/rows.json) used Qwen2.5-3B-Instruct-Q4_K_M, context capacity 8256, 8 host threads, temperature 0 and 12 generated tokens over HTTP. All GPU modes loaded 36/36 layers. Every length was checked against the engine's tokenized prompt length. The prompt prepends repeated tokens to the Step 9 request. The first request at each length extends an existing prefix. The four subsequent requests reuse the complete prompt and regenerate. Five decode rates are reported per group using 11 intervals through stream completion. There is one measured prompt extension per length, so TTFT and prompt throughput for that extension have no repetition variance. The repeated TTFT column is the mean of the other four. Times exclude model load. Process peak working set and sampled GPU-wide memory peaks in MiB are cumulative through that group. Device sampling was every 500 ms.

The [initial hybrid run](step10_runs/20261217_030105/rows.json) stopped at the original one-hour socket timeout during 8K. The complete retry used a four-hour timeout and the same prefix schedule. Initial hybrid decode means were 22.79, 9.38, 4.55, 2.50 and 1.41 tok/s through 4096. The variability between sessions and sequential ordering limit comparisons, especially at 128. The historical 26.43 tok/s reference used a different prompt length, context and generation cap.

Hybrid uses contiguous host KV and CPU attention. Off and on use device attention with a 640 MiB KV cap selected for the 576 MiB 8K history plus the generated continuation. This differs from the default 256 MiB cap. Pressure uses 6 MiB device KV. Spill uses 1 MiB each of RAM KV and device KV. CPU is the 8-thread fallback. GPU memory includes other applications. Rows in the second table average bytes and preparation time over five requests. Ordinary hits use summed lookups, excluding speculative hits. The last four columns are cumulative since process start, including warmup. KV H2D ms covers migrations only. Zero KV setup in contiguous modes means there is no FlashKV staging phase. Raw logs record total attention path time separately.

| Mode | Prompt | Decode mean | Median | Sample variance | Extension TTFT s | New tokens | Prompt tok/s | Repeat TTFT ms | Peak RAM MiB | Peak GPU MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|hybrid|128|14.739|13.641|2.80596|6.230|121|19.442|8.91|2598.2|2232|
|hybrid|512|9.438|9.485|0.25231|29.146|429|14.732|29.04|2598.4|2232|
|hybrid|1024|5.094|5.119|0.00737|70.690|557|7.886|60.96|2598.5|2232|
|hybrid|2048|2.740|2.743|0.00068|264.292|1069|4.047|173.74|2598.9|2232|
|hybrid|4096|1.510|1.493|0.00300|937.472|2093|2.234|598.94|2599.5|2232|
|hybrid|8192|0.809|0.810|0.00012|3631.292|4141|1.141|2332.47|2600.1|2232|
|pressure_off|128|18.026|18.430|1.16752|4.660|121|25.984|3.39|2024.3|2238|
|pressure_on|128|15.881|15.671|0.40064|5.286|121|22.910|10.01|2024.6|2238|
|cpu|128|4.657|4.608|0.07072|22.896|121|5.289|6.84|2596.6|82|
|off|128|23.229|23.481|0.36234|4.250|121|28.562|14.38|2020.2|2242|
|off|512|16.731|16.821|0.02291|20.222|429|21.236|29.15|2021.6|2270|
|off|1024|12.818|12.691|0.15581|34.863|557|16.004|58.35|2023.1|2306|
|off|2048|8.954|8.887|0.05359|93.494|1069|11.459|261.19|2026.6|2378|
|off|4096|5.443|5.444|0.17772|283.921|2093|7.401|853.81|2033.2|2522|
|off|8192|2.903|2.823|0.02277|965.382|4141|4.307|3165.79|2046.5|2810|
|on|128|21.726|21.730|0.02406|5.020|121|24.127|6.17|2020.5|2242|
|on|512|16.503|16.608|0.05627|20.569|429|20.884|18.96|2021.8|2270|
|on|1024|12.551|12.478|0.02043|35.040|557|15.921|72.83|2023.6|2306|
|on|2048|8.430|8.395|0.01008|95.454|1069|11.235|248.92|2027.0|2378|
|on|4096|5.190|5.207|0.04018|296.442|2093|7.082|928.62|2034.0|2522|
|on|8192|2.880|2.865|0.02390|966.856|4141|4.301|3250.00|2046.8|2810|
|spill_off|128|1.488|1.490|0.00113|35.598|121|3.401|13.20|2021.4|2234|
|spill_on|128|1.773|1.763|0.00174|30.921|121|3.916|12.04|2022.0|2234|

| Mode | Prompt | Mean H2D bytes | Mean D2H bytes | Mean KV setup ms | Ordinary hits % | Async SSD reads | Useful | Wasted | KV H2D ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|hybrid|128|10972364.8|35345100.8|0.000|n/a|0|0|0|0.000|
|hybrid|512|29643571.2|95490355.2|0.000|n/a|0|0|0|0.000|
|hybrid|1024|37403033.6|120485785.6|0.000|n/a|0|0|0|0.000|
|hybrid|2048|68440883.2|220467507.2|0.000|n/a|0|0|0|0.000|
|hybrid|4096|130516582.4|420430950.4|0.000|n/a|0|0|0|0.000|
|hybrid|8192|254667980.8|820357836.8|0.000|n/a|0|0|0|0.000|
|pressure_off|128|205665056.0|228170035.2|847.445|21.083|0|0|0|420.770|
|pressure_on|128|205665056.0|228170035.2|522.432|21.083|0|3762|0|500.593|
|cpu|128|0.0|0.0|0.000|n/a|0|0|0|0.000|
|off|128|360428.8|22000332.8|5.115|99.549|0|0|0|0.000|
|off|512|1386969.6|59437363.2|28.173|99.764|0|0|0|0.000|
|off|1024|2746380.8|74995609.6|90.595|99.894|0|0|0|0.000|
|off|2048|8150848.0|137228595.2|383.269|99.941|0|0|0|0.000|
|off|4096|27453248.0|261694566.4|1650.002|99.969|0|0|0|0.000|
|off|8192|100031910.4|510626508.8|6742.748|99.984|0|0|0|0.000|
|on|128|360428.8|22000332.8|6.686|99.549|0|0|0|0.000|
|on|512|1386969.6|59437363.2|38.405|99.764|0|0|0|0.000|
|on|1024|2746380.8|74995609.6|122.626|99.894|0|0|0|0.000|
|on|2048|8150848.0|137228595.2|562.577|99.941|0|0|0|0.000|
|on|4096|27453248.0|261694566.4|2220.559|99.969|0|0|0|0.000|
|on|8192|100031910.4|510626508.8|8872.686|99.984|0|0|0|0.000|
|spill_off|128|260826707.2|283646259.2|12924.288|0.000|0|0|0|1015.990|
|spill_on|128|260826707.2|283646259.2|10918.196|0.000|16066|13124|2969|949.045|

## Findings and limitations

The [SSD spill comparison](step10_runs/20261217_064159/rows.json) at 128 tokens was the only case where prefetch yielded a higher mean. Decode rose from 1.488 to 1.773 tok/s (+19.2%) and the first extension TTFT fell from 35.60 to 30.92 s. Across the five measured requests, excluding warmup, demand restore payloads fell from 1,157,595,136 to 776,699,904 bytes (successful restores times 32768). Async reads added 455,245,824 bytes across 13893 reads with 7860.21 ms summed worker time (0.566 ms/read). Useful predictions numbered 11624 (83.7%) and wasted predictions 2269 (16.3%). The measured run moved more logical SSD data overall. These are backend payloads, subject to Windows file caching. Synchronous restore latency was not separately timed. Physical disk bandwidth and GPU overlap were not profiled.

With 6 MiB of GPU KV and no SSD spill, all 3762 predictions were consumed. Mean preparation time fell 38.4%, yet total throughput fell 11.9%. The scheduling pass itself can incur allocation, victim scanning, synchronous demotion and staging costs outside the preparation timer. At 640 MiB every historical block was resident and the scheduler admitted no work. The enabled means were slightly lower across all six lengths. At 8192 the difference was below 1%. Keep prefetch off by default. A larger trial with randomized mode order and independent cold starts would be needed to generalize the constrained-cache finding.

All 115 measured SSE responses in the complete runs matched byte for byte within their respective lengths. The summary script checks SHA-256 equality before printing the tables. The older interrupted run is excluded. The working tree retains the original Step 8 and 9 artifacts. The new run directories contain exact commands, prompts, responses, metrics and telemetry. Reproduce with python benchmarks/step10_compare.py hybrid off on cpu pressure_off pressure_on spill_off spill_on and pass the resulting directory to python benchmarks/step10_summary.py.

Remaining limitations include serialized attention per cache, a synchronous victim demotion under VRAM pressure, and no background polling between layer hooks. Allocation and async staging use separate bounded scratch in addition to primary-tier accounting. Transfer service time includes demand copies. Small control transfers and activation copies are included in byte totals but their event timing is excluded from throughput runs. The timer for preparation also covers metadata work. The benchmark is greedy, single-request, and uses synthetic repeated padding. Full prompt latency from an empty cache at each length was not measured. No learned predictor, sparse attention, batched prefill or new storage format was added.

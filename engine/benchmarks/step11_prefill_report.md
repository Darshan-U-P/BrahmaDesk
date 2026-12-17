# Step 11 | Opt-in batched prefill

Reference remains the default. Use --prefill-mode auto or cuda with FlashKV and GPU attention. Both require full placement including the output tensors. cpu forces sequential host prefill. Decode continues to use single-row operations. See step11_prefill_architecture_audit.md for the original path. A shared forward now handles contiguous batches. Tiled Q4_K and Q6_K projections reuse weights across up to eight tokens without materializing a float model. Other formats use one row per grid Y. Bias, norms, both RoPE layouts, FFN and residuals use GPU rows. Embedding lookup remains on host. Only the final prompt row needs vocabulary projection in batched mode.

The smaller of --prefill-batch-size and --prefill-chunk-size limits the chunk, capped at 128 and 64 MiB of scores. Workspace allocation backs off by halves. Staging failure retries smaller chunks down to the existing single-row fallback. Pinned FlashKV history, split device writes, stream events and completion precede unpin. Per-row causal lengths bound both dot products and softmax, including unaligned continuation. A warp evaluates a 128-wide key in the reference reduction order. Other widths use the generic block. The KV storage format is unchanged.

## Progressive HTTP comparison

Qwen2.5-3B-Instruct Q4_K_M, context 8256, temperature 0, 12 streamed tokens. Step 10 off in 20261217_042601 is the historical sequential reference. Run 20261217_073219 used the same warmup, repeated padding and suffix, 640 MiB KV budget and prefetch off. Each row is one extension then four exact prompt hits. Decode means use 11 intervals through stream completion, matching Step 10. TTFT includes stream buffering. No five-sample estimate for extension time. Rates use new tokens only.

|Length|New|Reference / 64 / 17 prefill seconds|64 tok/s|Reference / 64 TTFT seconds|Reference / 64 / 17 decode tok/s|
|---:|---:|---|---:|---|---|
|128|121|4.24 / 1.43 / 2.10|84.70|4.25 / 1.43|23.23 / 22.61 / 21.39|
|512|429|20.20 / 5.49 / 7.74|78.15|20.22 / 5.51|16.73 / 17.12 / 16.44|
|1024|557|34.80 / 8.12 / 11.23|68.57|34.86 / 8.20|12.82 / 12.58 / 12.48|
|2048|1069|93.29 / 19.00 / 26.14|56.25|93.49 / 19.20|8.95 / 8.55 / 8.13|
|4096|2093|282.80 / 51.93 / 69.79|40.30|283.92 / 52.70|5.44 / 5.07 / 5.08|
|8192|4141|961.56 / 167.62 / 218.77|24.70|965.38 / 170.52|2.90 / 2.74 / 2.90|

All 60 generated streams matched historical SHA-256. At 8192 the 64-row extension was 5.74x faster. Decode was 5.5% slower there and 6.9% slower at 4096. Run order and laptop thermal state were uncontrolled. No conclusion of decode parity or speedup. Peak sampled whole-device MiB 2810 / 2854 / 2820, process peak working set about 2047 MiB. Extension plus generation transferred 43,019,648 H2D and 7,900,672 D2H bytes at 8192 for 64, with 145.92 ms KV writes and 119665 ms attention kernels. Serial value aggregation remains expensive.

## Controls and regression

Fresh servers, empty KV, OS file cache uncontrolled, five 128-token runs each (074549 through 074649). Reference / 64 / 17 mean prefill 5.050 / 1.476 / 2.188 s, mean TTFT 5.065 / 1.489 / 2.199 s, decode 21.97 / 21.52 / 21.62 tok/s. Ignore PROFILE in these logs because counts-only reported just attention. Separate serialized BHRAMA_PROFILE run 074723 measured 5328 / 1505 / 2193 ms combined prompt kernel event intervals. 074428 repeated progressive 128 reference at 21.74 and 1 MiB per tier prefetch-on at 1.66 tok/s. CPU eight threads in 074741 processed 121 new tokens in 22.57 s and decoded at 4.92 tok/s. All streams matched. 072952 is an interrupted pilot before warp scoring and excluded.

step11_runs/summary.csv contains per-extension transfers, attention and write timings where available, total latency, TTFT and decode mean, median and population SD with separate hit columns. Unprefixed values are first requests. Historical elapsed reconstructed from TTFT and decode intervals. See step11_compare.py and step11_summary.py. Cold runs set COLD=1, STEP11_LENGTHS=128 and REPS=1 for each process.

step11_check.py checked lengths 1,7,16,17,34,67,99,127 in a 128 context. Full final KV and checkpoint logits were bit identical at both chunk sizes, with prefetch and with SSD pressure. All 8 greedy choices matched. Contiguous fallback max/mean logit error 3.24e-5 / 2.80e-6, KV 1.21e-4 / 1.44e-6. No full 8K tensor comparison. Release CTest 11/11 CUDA and 8/8 CPU-only. Results cover one model. Keep reference available pending broader decode testing.

# V2.5 results

**Keep the pipeline opt-in.** On the real checkpoint the full policy improved short decode throughput by 11.8% over Phase 5 and lowered median request time by 3.9%. In the isolated long-context test the same policy regressed at four pending file reads. Raising that limit to 32 reversed the regression. The appropriate depth depends on the workload.

[Implementation and controls](PIPELINE.md) · [Hardware scope](HARDWARE.md) · [Generation records](../../benchmarks/kv25/qwen.jsonl) · [All medians and sample SDs](../../benchmarks/kv25/qwen-summary.csv) · [Block timelines](../../benchmarks/kv25/timeline.csv)

## Real Qwen3-30B-A3B Q4_K_M generation

One warmup per mode, then ten measured requests per mode in seeded random order. Each process used a private empty KV folder. Five requests used identical repeated input tokens and five used varied tokens. Each had eight input and three greedy output tokens. Six threads, native preview decoder, full FlashWeight, 8 MiB weight staging, 512 MiB each for expert VRAM and host weight cache, 1 MiB each for active GPU and RAM KV, four-token blocks, four concurrent reads. Exact FlashKV attention throughout. OS caches were not purged. Clocks and GPU power were not locked. Build and smoke-test work overlapped part of the first measured round. The small sample and two decode intervals per run limit precision.

Entries give median ± sample SD. TTFT runs from native prompt processing through first selection. Request time includes native setup and the three outputs. Process wall time, separate workload summaries and normalized copy volumes are in the CSV. Pooling two workloads with different prefill costs explains much of the TTFT variance.

| Mode | Decode tok/s | TTFT ms | Request ms | Logical read MiB/s | Ready hits | Late |
|---|---:|---:|---:|---:|---:|---:|
| Existing FlashKV | 1.797 ± 0.122 | 2309 ± 911 | 3638 ± 908 | 48.4 ± 5.9 | 22.2% | unavailable |
| Phase 5 | 1.810 ± 0.076 | 2337 ± 929 | 3597 ± 915 | 59.8 ± 6.0 | 22.2% | 75.4% |
| Async | 1.990 ± 0.240 | 2264 ± 946 | 3627 ± 943 | 52.3 ± 11.1 | 40.7% | 0% |
| Batch | 1.984 ± 0.097 | 2344 ± 914 | 3572 ± 903 | 60.0 ± 9.9 | 40.7% | 0% |
| Full | 2.024 ± 0.070 | 2281 ± 956 | 3458 ± 982 | 67.9 ± 8.3 | 40.7% | 0% |

Ready hits are primary GPU hits plus timely replicas divided by all block lookups. The legacy prefetch path counts unfinished operations (median 47), without equivalent per-block GPU readiness or unused counters. Phase 5 and all new policies had zero unused hints. The full path used 156/156 staged copies. Batching reduced the median number of DMA submissions from 156 to 84. Batch alone did not beat async on decode.

- Median KV H2D was 10.500 MiB for the first two modes and 10.438 MiB for the others (3,648,171 bytes per generated token including prompt uploads). Cache D2H fell from 17.0 to 14.5 MiB. Peak process working set was approximately 1,124 MiB across modes. Median sampled board usage was 895, 917, 897, 897 and 897 MiB respectively.
- Mixed input produced 2,340 expert hits and repeated input 7,791. These are lower and higher reuse workloads, not a guarantee of unique expert routing. Phase 5 → full decode was 1.842 → 2.007 tok/s for varied input and 1.782 → 2.049 for repeated input. All modes preserved each prompt's IDs, respectively [821, 11, 323] and [408, 258, 12]. The preserved pre-change executable agreed on both. The primary TransformerEngine also emitted identical bytes in a separate CPU smoke check.
- Logical file reads fell from 104 to 17. Full median staging time was 42.6 ms versus 113.1 ms in Phase 5. Full median per-request average file-to-pinned time was 9.65 ms and pinned-to-device time 0.035 ms. Prediction and upload completion led demand by 19.08 and 17.99 ms. In the full warmup's 17 file-backed records, median queue delay was 0.012 ms, read service 0.293 ms and read-end to pinned-ready 9.542 ms. The largest delay was polling the completed read, not DMA. File service throughput uses logical bytes divided by summed software read durations. Physical NVMe and PCIe hardware rates were unavailable.

## Isolated CUDA attention under eviction pressure

[Raw sweeps](../../benchmarks/kv25/contexts.csv) · [Summary](../../benchmarks/kv25/context-summary.csv) · [Depth experiment](../../benchmarks/kv25/deep-summary.csv)

Six synthetic layers, four query heads, one KV head, width 64, 128-token blocks. Active VRAM held one layer and RAM held two. Each case filled a fresh cache, warmed once and timed ten six-layer sweeps in fixed mode order. Outputs had to equal the original FlashKV result element-for-element on every sweep. Timings include scheduling, eviction, restoration, copies and attention. These are not full-model generation rates. No synthetic TTFT or expert statistics are inferred.

| Context | Existing ms | Phase 5 ms | Async ms | Batch ms | Full ms |
|---:|---:|---:|---:|---:|---:|
| 257 | 36.9 ± 5.9 | 29.9 ± 2.5 | 17.6 ± 1.0 | 18.2 ± 1.1 | 16.6 ± 0.6 |
| 2,049 | 128.7 ± 6.8 | 131.2 ± 18.2 | 62.3 ± 14.2 | 72.4 ± 11.3 | 64.0 ± 17.0 |
| 8,193 | 468.5 ± 65.8 | 711.4 ± 29.4 | 769.2 ± 53.7 | 737.3 ± 58.4 | 717.2 ± 37.1 |

**8,193-token follow-up.** At depth four too few SSD blocks could be staged, even though accepted copies finished in time. Increasing only the full policy's pending-read cap to 32 gave 353.9 ± 18.1 ms compared with a fresh existing FlashKV baseline of 469.2 ± 16.6 ms. Median staging fell from 439 to 322 ms and evictions from 390 to 262. Both read 24.375 MiB logically at the median. This is a tuning experiment, not evidence that 32 is universally optimal. The ring remained 6 MiB on each side. The [raw run](../../benchmarks/kv25/deep.csv) includes the baseline at its original settings.

## Reproduction

Run from the engine directory after building Release. The generation runner expects a copy of the measured executable under build/kv25/measure.exe and a fresh output stem. The archived executable hash is in each raw record. The final CLI also accepts a custom read depth and prints derived rates. Those diagnostic additions followed the timed run. The parity script additionally needs the preserved build/kv25/before.exe.

```powershell
python benchmarks/kv25/run_matrix.py qwen
build/Release/test_kv_pipeline.exe --bench > benchmarks/kv25/contexts.csv
build/Release/test_kv_pipeline.exe --deep > benchmarks/kv25/deep.csv
python benchmarks/kv25/summarize.py
python benchmarks/kv25/parity.py
ctest --test-dir build -C Release --output-on-failure
ctest --test-dir build/kv5/cpu -C Release --output-on-failure
```

The [CUDA suite](cuda-tests.txt) covers failed file reads, recovery after restoring the authoritative file, reset with outstanding work, overwrite invalidation, eviction during prefetch and exact attention. The [CPU suite](cpu-tests.txt) includes existing fallback, cancellation and predictive index tests. Test logs and raw JSON include local paths. No models are included.


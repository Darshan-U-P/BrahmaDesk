# BhramaFlashWeight 1.1 technical report

[Measurements](BhramaFlashWeight_1_1_Benchmark_Report.md) · [Change log](BhramaFlashWeight_Development_Changelog.md) · [Driver](../benchmarks/fw11.py)

## Scope and audit

The native hybrid FFN path streams gate, up and down projections from one GGUF. Attention, the router, embeddings and the output head retain their existing execution paths. Existing quantization operations, model support checks and CLI mode names are unchanged. The engine still maps the model. This work does not validate a checkpoint larger than physical RAM.

The pre-edit working tree on codex/native-models already contained uncommitted 1.0 and FlashKV work. HEAD alone cannot reproduce that binary. I saved the old executable before editing and included a [reverse source diff](../benchmarks/fw11_to_v10.patch) for use in a disposable copy. The test data identifies each executable by SHA-256.

### Findings

1. The reader has two host slots with exclusive ownership. CUDA uploads already use a nonblocking copy stream and compute runs on the default stream. A fresh compute stream would require new dependencies for input, activation and output operations. No third buffer or extra stream was added.
2. 1.0 fenced every RAM-cache hit before returning to the CPU. Fixed dense projections are immutable and live beyond pipeline shutdown. For the baseline full workload the dense RAM cache served 247 matrix hits, each potentially split into several transfers. Waiting per tile prevented submission of useful work.
3. Every GEMV recorded two consecutive completion events. Only one timestamp is needed. Cache pressure also caused an entire pipeline drain before each LRU eviction. Dense fixed placement avoided that churn but left capacity below a whole matrix unused.
4. An old-route speculative worker could hold the reader until a projection completed. The existing cancellation check only helped between projections. A router miss could therefore impose a read on the critical path. Staging predictions could also wait for an occupied DMA lease.

## Transfer and lifetime rules

| Resource | Owner and release condition |
|---|---|
| Reader slots | The I/O thread writes only after the inference owner checks the previous H2D event. Hints probe readiness without waiting. Demand still fences a busy slot. |
| Fixed dense RAM | Only stable pointers from the fixed cache skip the per-copy CPU fence. Cache misses use reader slots. The pipeline is destroyed before resident buffers, cache, reader and pinned pool. |
| Mutable RAM | LRU data may disappear on the next insertion. Its copy must finish before the callback returns. |
| Scratch tiles | The copy stream waits for the slot's preceding GEMV event. Compute waits for the copy's end event. Full mode alternates two device slots when capacity permits and falls back to one on allocation pressure. |
| Dynamic expert entries | The owner labels every use with an execution epoch. The blocking output download completes default-stream work and dependent H2D before the next epoch. A victim from the active epoch is ineligible. |
| Timing | A bounded ring of 16 samples retires copies at the compute dependency boundary and GEMVs at kernel end. Ring pressure can still block the host. GPU timestamps include scheduling gaps. |
| Errors | A failed submission poisons the pipeline and fences both streams, including failures after enqueue. Destruction drains outstanding work. Failed initial event setup keeps synchronous uploads. Pinned allocation failure retains pageable staging. |

The profiling-only path and ordinary synchronous fallback retain their existing transfer functions. There is no new device-wide barrier. Legacy modes still drain on eviction, and the CUDA allocator can synchronize internally. Double buffering does not guarantee overlap on every device.

## Residency and forecasting

Dense full mode fills stable whole matrices and uses otherwise idle capacity for one contiguous prefix of complete rows. The remaining suffix uses the original stride, offset and quantization, and GEMV output starts after the resident rows. The cache counts the split matrix once as a miss. The benchmark reports the prefix length separately. Residency mode retains whole-matrix placement. A cyclic dense scan does not compete with itself in an LRU.

For sparse dynamic placement, a 2,048-entry direct-mapped table records matrix offsets, demand counts capped at 16, last access, smoothed reuse distance and a forecast horizon capped at 96 accesses. Hash collisions lose history only. Weight identity still requires offset and byte count. The score rewards imminent reuse, decays with age and penalizes large entries relative to available cache capacity. Recent routes receive temporary protection until confirmation, cancellation or expiry. The router remains authoritative. A victim qualifies only if its score multiplied by (1 + 3 × incoming bytes / cache capacity) is no greater than the incoming score. This replacement margin guards against cyclic replacement when an expert consumes a large part of the partition. It is a heuristic validated on three synthetic widths, not a universal optimum. Admission checks reclaimable bytes before eviction, then selects the lowest eligible scores with older entries winning ties. If protected or active entries prevent admission, demand streams through scratch. The table is bounded and the existing route list stores just the last selection per layer.

In dynamic CUDA operation, speculative expert guesses protect cache entries without launching uncertain file reads. A confirmed first expert can request its gate tile before input upload. Up and down hints follow confirmed projections. The previous speculative expert loader remains for legacy modes and CPU use. Thus policy changes in the dynamic path also change the meaning of expert prediction counts. They count route guesses, while prefetch_bytes measures the old worker. No expert weights are substituted on a miss.

Dense next-layer hints use the measured interval from prediction to FFN execution, read and transfer moving averages and the existing margin. A tight gate deadline, outstanding KV transfer or busy staging lease defers an optional request. Within-projection reads continue alternating slots. Queued stale requests can be cancelled. The reader cannot interrupt a blocking file read or DMA already in progress. In dynamic mode speculative I/O is limited to deterministic ranges. A matching hint can still be late. There is no guarantee of zero scheduling overhead or preemption of legacy worker I/O.

## Capacity and contention

The native CLI now creates a session budget. Four owner-scoped leases reserve FFN cache and scratch, host staging and three 4 MiB CUDA work vectors when enabled, KV tiers with the CUDA pinned ceiling, and enabled KV prefetch capacity. Each request checks remaining bytes before mutation. A failed lease leaves prior capacity intact. Destruction returns capacity after model teardown. Zero shared limits retain uncapped aggregate behavior, with individual tier limits still active. A pinned fallback consumes the reserved staging allowance in pageable memory. Reported reservation categories are ceilings, while the pipeline prints actual pinned and pageable bytes.

KV demand copies use scoped transfer counters. Prefetch transfers hold a counter from submission through polling completion. Weight tickets span copy submission through timing retirement or shutdown. Counters are atomic and never require a cross-engine lock. KV pressure defers optional weight work. Concurrent leases can include completed but unretired operations and cannot establish simultaneous physical DMA. Only the CUDA interval intersection measures adjacent transfer and compute overlap. This budget excludes process overhead, mapped files, CUDA context, non-FFN tensors and unrelated processes. It provides no global system memory guarantee.

## Reproduction

Run from the engine directory with the existing VS 2022 x64 and CUDA toolchain. Configure the CPU tree with -DCMAKE_CUDA_COMPILER=NOTFOUND and let CUDA detection run for the GPU tree. Use Release and run CTest in both. The driver needs Python with psutil and NVIDIA NVML. In a **separate disposable copy** of this working tree apply benchmarks/fw11_to_v10.patch using git apply, build the CUDA target there, and place its executable at build/fw11/v10.exe in the benchmark tree. Copy the current CUDA Release executable to build/fw11/v11.exe. Do not apply the reverse patch in the development tree.

~~~powershell
cmake --build build/phase14_cpu --config Release --parallel 5
cmake --build build/phase14_cuda --config Release --parallel 5
ctest --test-dir build/phase14_cpu -C Release --output-on-failure
ctest --test-dir build/phase14_cuda -C Release --output-on-failure
compute-sanitizer --tool memcheck --error-exitcode 9 build/phase14_cuda/Release/test_flash_weight.exe
python benchmarks/fw11.py build/fw11/repeat-baseline.jsonl 10 old-sync old-full
python benchmarks/fw11.py build/fw11/repeat-paired.jsonl 10 old-full full
python benchmarks/fw11.py build/fw11/repeat-fallback.jsonl 10 old-sync sync
python benchmarks/fw11_experts.py build/fw11/repeat-experts.jsonl
python benchmarks/fw11.py build/fw11/repeat-modes.jsonl 3 sync old-sync pinned async both predict residency full
python benchmarks/fw11.py build/fw11/repeat-stress.jsonl stress
python benchmarks/fw11_summary.py
~~~

The expert fixture also uses the existing NumPy test dependency. The dense driver requires the same local D-drive checkpoints. It refuses to overwrite raw output. The summary regenerates tables from archived benchmarks/fw11_*.jsonl, including the two intermediate pilots. The pilots document intermediate binaries and are excluded from the final comparison. Use fresh filenames for repeats. Keep thermal conditions as similar as possible. Do not run CTest or another benchmark at the same time.

## Evidence by binary

The 1.0 hash begins with 3c16a746. Intermediate pilot hashes begin with e64e466e and 6d6fe331. The initial paired, mode, fallback, stress and first synthetic runs used 2bfe6dd5 for 1.1. The final binary begins with 1eab75c3. Its only runtime source change since the initial paired trial is the pressure-aware replacement margin for non-dense dynamic residency. The final ten dense pairs and the pressure comparison use this last binary. No medians mix executable versions. The old executable is the same throughout. The fallback retest and final pairs were performed later under different conditions. Use the commands above with separate output paths for each version. The synthetic pressure runner compares one synchronous reference against both full binaries at three widths.

## Validation and limits

CPU Release passed 20/20 and CUDA Release passed 23/23. Focused MSVC AddressSanitizer and CUDA Compute Sanitizer memcheck passed on test_flash_weight. These focused checks do not establish the absence of all races. The build still reports MSVC size conversions, deprecated functions and linker runtime-library warnings. No warning was disabled.

Tests exercise invalid spans, callback ownership, stale hints, active transfers at shutdown, reused slots, fault injection after DMA enqueue, copy failure, quota rollback, reclamation, overlapping transfer claims, score expiry by cancellation and exact synthetic expert output. The initial 256-wide pressure fixture occupied 1,044,480 bytes of a 1 MiB partition and did not evict. The revised 320- and 512-wide cases compare against synchronous execution and require hits plus eviction or protected bypass. After the admission adjustment, the old residency assertion requiring churn failed with 63 hits, 50 protected bypasses and zero evictions. The updated test checks hits, bypass accounting and exact parity. The 320-wide case explicitly requires both eviction and bypass. MoE evidence remains synthetic. The real 7B cases are dense, and the extended run uses 128 generated tokens. No 8K endurance or physical SSD bandwidth claim follows from these measurements.

The next milestone should capture per-transfer timelines with a real routed checkpoint, compare protection against repeated-route preloading at matched cache pressure, and examine long-context KV spills. Evaluate additional buffering only if traces show usable idle time after accounting for VRAM displaced from resident weights.

# BhramaFlashWeight 1.0

## Purpose and scope

FlashWeight moves packed feed-forward projection weights from one local GGUF through bounded host and GPU storage. The native hybrid decoder is the primary implementation. It accepts its existing supported SwiGLU layouts including dense Llama, packed experts and numbered experts. It uses the original router, quantized dot products, CUDA GEMV, activation, attention and sampling. It does not make additional model architectures supported. It does not stream every tensor in the model. Attention, embedding, normalization, output and other mapped accesses outside the hybrid FFN are excluded from the reported weight bytes.

The standard TransformerEngine has a separate fixed CPU projection cache and an optional streamed CUDA GEMV. It can use the host pool and copy stream. Its GEMV takes host activations and returns host results via a blocking download for every tile. The native hybrid route instead retains gate/up/down activations on the device. This is where pipelining across GPU operations is possible.

## Paths and ownership

    GGUF mapping -> tensor offset, row stride, shape and quantization
                         |
    Explicit file worker -> slot 0 or 1 -> optional whole-matrix RAM cache
                              |                          |
                              +----- H2D copy stream <---+
                                             |
                                      copy-ready event
                                             |
                           whole GPU matrix or reusable device tile
                                             |
                              default-stream packed GEMV
                                             |
                         completion event before tile overwrite

1. The Windows loader maps a read-only file and validates offsets against file size. The hybrid binder derives packed file offsets relative to raw_base. For a packed expert the slice begins at the matrix base plus expert ID times row count times packed row stride. Numbered tensors have independent bases. The reader checks offset first, then row count against remaining bytes divided by stride, avoiding overflowing span multiplication. A row must fit one slot. Final tiles carry an exact row count.
2. WeightStream retains one persistent I/O worker and two alternating buffers. The request record holds one outstanding read. The owner hands off offset, slot and byte count under the worker mutex. The worker publishes success only after a complete read. Each callback sees a contiguous set of rows. On callback failure the outstanding read is drained before propagation. Shutdown notifies and joins the worker.
3. PinnedPool allocates one block of the configured staging budget and lends two nonoverlapping halves to that same reader. The alternative uses two pageable vectors. No extra pair of staging buffers is allocated. A demand call owns the row iteration. A competing speculative caller uses a nonblocking ownership check. The file worker cannot overwrite a borrowed host slot before its last H2D event completes. The reusable pool is per model, not a global shared allocator.
4. WeightPipeline uses one nonblocking copy stream and the existing default compute stream. The compute stream waits for the copy event. Scratch reuse inserts the inverse dependency on the last GEMV for that device slot. The copy event also fences CPU writes to pinned pages. Cache-hit source pointers that lack a reader lease are fenced before their callbacks return. A 16-entry event ring bounds timing records. Recycling an entry waits only if it is still pending.
5. Full mode can alternate two device slots, each half the requested host staging budget. They are subtracted from the GPU weight budget. If the second slot cannot be reserved the path retains one slot. Whole matrices use the remaining budget. Eviction drains outstanding GPU work before freeing a victim. This conservative barrier trades concurrency for safety. The managed host cache uses callbacks that cannot keep a pointer after return.
6. During expert lookahead only the existing worker accesses resident lists. The router joins it before entering demand execution. Predictive modes signal demand when the real route becomes available, so unstarted speculative projections can be skipped. The router always decides the final expert IDs. The legacy expert hint budget is reduced by the actual scratch reservation. A matrix allocation failure can fall back to bounded scratch. A mandatory first tile or activation allocation failure aborts model setup.
7. Device teardown drains both participating streams, including the error path where recording an event after submission fails. Worker ownership ends before host pool destruction. Standard reload drops the old reader and caches before binding another GGUF. In the hybrid CLI, the decoder owns one model for its lifetime. Creating a new instance starts with empty residency lists, new events and empty prediction history.

## Predictor and admission

BhramaWeightPredictor uses measured read, H2D and GEMV intervals. The first valid sample seeds each estimate. Subsequent positive finite samples use 80% old value and 20% new value.

    H = clamp(ceil((read_ms + copy_ms + margin_ms) / compute_ms), 1, available)
    estimated consumption = submission clock + operation distance × compute_ms
    latest start = estimated consumption − read_ms − copy_ms

An empty resource window returns zero. With no compute sample, use one step. Current integration has at most two logical steps, one speculative file request and one sequential next-tile request sharing that same worker. It never permits two worker reads simultaneously. The two-step choice can start the next dense layer's gate after the current down projection. A one-step choice waits for the next layer visit. The next layer visit can overlap the first gate read with attention. The up and down hints follow their preceding GEMV submissions. Further tiles use the existing deterministic alternating read-ahead with tile index and timing counters. These timings are estimates across projections of different sizes. A hint issued just before demand may save little.

The predictor skips known resident matrices, suppresses duplicate offsets, and ranks competing queued work by earliest latest-start, then confidence, then file offset. Dense hints have confidence 1 and expert hints 0.5. A stale queued read may be replaced. An active operation is drained before reuse. Demand for a different range invalidates the outstanding hint. No arbitrary file ranges, background model scans or speculative router decisions are introduced.

## Residency and FlashKV coordination

The initial profile showed a cyclic scan larger than both LRU caches. Replacing one whole projection on nearly every visit provided no reuse. The residency modes admit dense matrices while space remains and bypass further admissions rather than rotating through all of them. GPU admissions bypass duplicate RAM population. The remaining dense projections fill a separate fixed host cache and then stream. Expert demand is sparse and retains LRU replacement. Whole-matrix admission avoids row fragmentation. There is no learned frequency ranking or persistent cache of individual tiles.

FlashKV selects attention-history blocks independently. The two paths do not share prediction scores, locks or queues. The hybrid options --shared-host-mb and --shared-vram-mb enable explicit combined reservation checks before model construction. Host accounting includes the staging pool, projection RAM cache, enabled KV RAM and prefetch allowance, and the existing 256 MiB pinned KV ceiling when GPU KV is requested. Device accounting includes the complete weight budget, 12 MiB of hybrid activation buffers when enabled and KV VRAM plus its prefetch allowance. The check is conservative about overlapping allowances. It uses subtraction to avoid overflow. Without shared caps each subsystem retains its own budgets. The standard engine retains its original free-VRAM, headroom, KV and workspace checks.

These are configured data-buffer limits. They do not bound the file mapping, OS cache, temporary validation copies, allocator metadata, attention workspaces, CUDA contexts or other applications. The interface does not provide global bandwidth arbitration. Available memory and transfer bandwidth can still change during inference.

## Configuration

Use --experimental-cpu as the first argument for the native hybrid CLI. The flag name is historical. Supplying --expert-vram-mb enables CUDA in that path. Positive cuda_kernels and gpu_upload verify actual weight execution.

| --flash-weight | Staging | H2D | Lookahead and GPU policy |
|---|---|---|---|
| sync | Pageable | Synchronous | Original file double buffering and LRU strategy |
| pinned | Pinned if available | Synchronous | Same admission |
| async | Pageable | Async API | CUDA may internally stage or block |
| both | Pinned if available | Async | No added matrix predictions |
| predict | Pinned if available | Async | Projection hints, original LRU |
| residency | Pinned if available | Async | Hints and scan-resistant dense admission |
| full | Pinned if available | Async | Residency plus second scratch tile when feasible |

The default is sync. --weight-stream-mb is the total host staging allowance, --weight-cache-mb is additional host projection capacity, --expert-vram-mb includes GPU cache and scratch. --weight-margin-ms defaults to 0.25. --no-expert-prefetch independently disables historical expert selection hints. --bench-flash enables detailed timing in the native hybrid comparison. --profile-weights selects the original serialized CUDA diagnostic sampler and should be used only for the synchronous diagnostic baseline.

The standard CLI accepts sync, pinned, async and both with --weight-stream-mb and --weight-stream-cuda. It rejects the three hybrid-only policies. CPU-only builds retain host execution and reject explicit GPU requests. CUDA setup failure before the first transfer permits synchronous fallback. DMA, stream and event errors during execution fail the operation rather than exposing a partial tile.

## Diagnostics

- requested and bytes track scheduled and delivered logical FFN payloads. read_ops counts completed reader tiles. repeated tracks exact offset and length matches against a bounded 8,192-range history. service_MBps uses decimal megabytes divided by summed worker service time. File caching and physical SSD operations cannot be resolved from these counters.
- staging_peak is the largest current and next payload sum. slot_reuse counts submissions to previously used slots. pinned and pageable are reserved byte totals. pinned_alloc_ms and alloc_ms record pool and reader-buffer setup. host_cached is final RAM occupancy.
- weight_attempts, weight_accepted, weight_useful, weight_late, weight_cancelled, weight_unused, weight_accuracy and duplicates_suppressed describe first-tile hints. A useful hint can still be pending at demand. weight_missed compares the demand visit to the estimated due time. predicted_tiles and tiles_late separately track deterministic within-matrix read-ahead.
- copies and gpu_upload count packed H2D operations and bytes. gpu_hits and gpu_misses count demand matrix lookups. evicted counts whole device entries. gpu_peak_cached excludes scratch and activations. copy_peak is peak leased copy slots, not an instantaneous hardware queue counter.
- copy_ms, gemv_ms, completion_ms, overlap_ms and weight_gap_ms use CUDA event intervals. Completion includes time to the compute stream passing the dependency. Host-side fence_ms and stalls track incomplete event waits. Timing rings introduce overhead. See the benchmark report for interpretation.

## Source and evidence

See the [change inventory](BhramaFlashWeight_Development_Changelog.md), [baseline and measured results](BhramaFlashWeight_Benchmark_Report.md), [paired runner](../benchmarks/flashweight_compare.py) and [summary validator](../benchmarks/flashweight_summary.py).

## Build and validation record

- Visual Studio Release builds succeeded both with CUDA and with CMAKE_CUDA_COMPILER=NOTFOUND. The complete suites passed 23/23 CUDA and 20/20 CPU. Both include the pre-existing FlashKV tests. MSVC still reports environment-function and conversion warnings. The CUDA static runtime link also reports LNK4098 including for the new test target. No linker warning was suppressed.
- The portable FlashWeight test passed separately with MSVC AddressSanitizer. The fixture covers truncated files, invalid spans, a final partial tile, duplicate and displaced hints, queued or active discard, stale teardown, concurrent demand ownership, simulated timing, shared limits and fixed/LRU cache replacement. The GPU portion used real host allocations and asynchronous transfers over two slots, verified a 251-byte payload, drained pending work and injected allocation, DMA submission and event-record failures. An event failure after submission forces a stream drain. The failed instance rejects reuse. Fault injection does not simulate physical GPU removal.
- The synthetic native hybrid test compares printed logits and text across all seven modes for packed Q8 experts. A 1 MiB device budget exercises eviction and two-slot bypass. Additional tests verify rejection when combined budgets are overcommitted. The existing EOS fixture exercises early termination. All benchmark runs reached their requested length without early termination.
- Standard dense integration was checked separately on local Qwen2.5-0.5B-Instruct-Q4_K_M.gguf with six threads, context 128, one offloaded layer, 4 MiB streamed staging and two deterministic validation tokens. The four standard modes produced byte-identical 2,828,204-byte traces of the captured position-zero activations and logits. This trace is a correctness check only. The validation command did not enable CUDA profiling.
- Repeated construction, pending destruction and cache isolation are tested. An interactive in-process server model swap, an hours-long stress run, GPU Compute Sanitizer, a thread sanitizer, physical I/O telemetry and an idle-device benchmark remain unverified. The process overhead of allocator bookkeeping is outside the data budgets. No new model was downloaded.

## Reproduction

From the engine directory with the existing configured build trees, run the following.

    cmake --build build/phase14_cpu --config Release --parallel 4
    cmake --build build/phase14_cuda --config Release --parallel 4
    ctest --test-dir build/phase14_cpu -C Release --output-on-failure
    ctest --test-dir build/phase14_cuda -C Release --output-on-failure

A single optional hybrid trial using the local reference file needs its own unused KV directory.

    build/phase14_cuda/Release/BhramaEngine.exe --experimental-cpu -m D:/model/Llama-3.2-1B-Instruct-Q4_K_M.gguf -p "The capital of France is" -n 16 -t 6 --weight-stream-mb 4 --weight-cache-mb 128 --expert-vram-mb 256 --kv-ram-mb 1 --kv-vram-mb 1 --mtp 1 --kv-prefetch on --bench-flash --flash-kv-dir build/fw1/example-cache --flash-weight full

The next practical experiments are per-entry eviction events, pinned staging for RAM-cache hits without a synchronous callback fence, cost-aware admission under sparse expert routing, longer prompts and a larger device-budget sweep under controlled GPU load. Retain sync as the compatibility default until those tests establish a broader operating range.

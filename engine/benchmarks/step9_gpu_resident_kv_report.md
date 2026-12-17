# Step 9 GPU-resident FlashKV

## Architecture and ownership

The [Step 8 validation](cuda_persistent_pipeline_validation.md) and the original [transfer audit](cuda_persistent_pipeline_step8.md) describe the starting point. ContiguousKVCacheStorage reserves both F32 planes for every layer and position in RAM. FlashKV allocates blocks by layer and aligned start token. The previous GPU path downloaded Q, K and V on every layer. Writing a VRAM block through a host pointer first demoted the whole block. The host CUDA attention interface promoted it again, uploaded the query and table, downloaded the result and reuploaded it for O.

The new path uses the existing KVBlockManager index, MemoryTierManager accounting and CUDATransferEngine allocations. FlashKV creates a block directly in VRAM on the first token, then writes one K row and one V row device-to-device into separate planes. The table holds device addresses in causal order. GQA maps each query head to its KV group, and both kernels use only positions below the supplied length. Partial blocks have no padding contribution. The result goes straight to XB2. Host queries remain supported for CPU suffix layers.

| Transfer | Contiguous hybrid | Resident full offload |
|---|---|---|
| Load | Weights, norms, biases, RoPE H2D once | Same |
| Embedding | 8192 B H2D per token | Same |
| Per layer | Q/K/V 10240 B D2H, result 8192 B H2D | 2048 B device-to-device and 8 B H2D per block address |
| Migration | None | 32768 B per 16-token block each way via pinned staging when needed |
| Final result | 607744 B logits D2H | Same |

A split model downloads 8192 B at the GPU/CPU boundary instead of device logits. The optional host CUDA interface adds 8192 B each way for query and output plus table bytes. Sampling and embedding selection stay on CPU.

## Pressure and ordering

One primary tier owns each block. The default KV cap is 256 MiB and --flash-kv-vram-mb can reduce it. When full, the oldest eligible unpinned device block moves to RAM. RAM pressure first spills an eligible RAM victim to SSD via EvictionManager. A restore checks the tier again after making space because the target may itself have spilled. Missing data and failed cache initialization raise inference errors. A layer too large for the GPU budget takes the full CPU path. No sparse selection occurs.

The model uses persistent default-stream buffers. A producer event orders the independent attention stream after RoPE. The stream writes K/V, uploads the table, computes scores and values, and waits for completion before output reuse. Scope-bound pins cover all block reads, including early exits. FlashKV serializes operations under its mutex. The server also serializes generation, so concurrent callers share a queue. Transfer waits hold the transfer mutex to prevent polling or shutdown from destroying the event. Reset drains attention before releasing device allocations. This favors predictable lifetimes over overlap.

The existing asynchronous scheduler uses priority queues and per-request completion. PrefetchEngine tracks requests by block and polls SSD and CUDA stages. Demand migration here uses the synchronous eviction manager and waits for each transfer. A future prefetch integration must coordinate ownership and deduplicate against these same IDs. No prediction was added.

## Numerical validation

See [all per-operation errors](step9_metrics.txt). Run python benchmarks/validate_cuda.py --flash-kv --attention-backend cuda with the same setup as Step 8. All 2304 layer calls in the 64-token trace used resident attention. All four CPU argmax results matched.

|Length|Max absolute logit error|Max relative|Mean absolute|
|---:|---:|---:|---:|
|1|8.297e-5|0.1504|1.274e-5|
|16|3.237e-5|1.6|6.902e-6|
|17|5.615e-5|0.2540|6.401e-6|
|64|1.526e-5|0.1863|1.905e-6|

At capacities 512, 2048 and 8192, 17, 64 and 128 actual tokens used 2.25, 4.5 and 9 MiB of device KV. In the 64-token profile, 64 embedding uploads moved 524288 B, 2304 table uploads moved 46080 B and 64 logit downloads moved 38895616 B. The workspace kernel and transfer times in the raw profile exclude the separate attention stream. No KV downloads occurred.

## Regression and pressure tests

CUDA Release CTest passed 11/11. CUDA-disabled Release passed 8/8. Coverage includes a one-block VRAM and one-block RAM limit with pinned victim refusal, SSD spill and restoration, two concurrent callers, GQA and partial blocks, shutdown, transfer lifetime, and recovery from failed workspace allocation. The existing MSVC LNK4098 runtime library warning remains.

The [full-model pressure test](step9_pressure.txt) used --flash-kv-vram-mb 1 --flash-kv-ram-mb 1. All 2304 calls completed on device. End occupancy was 1048576 B VRAM, 1015808 B RAM and 2654208 B SSD. The four logit error triples matched the unrestricted run. Table plus migration H2D reached 184071168 B and migration D2H reached 187695104 B. This demonstrates substantial traffic when residency is constrained. The [capacity sweep](step9_capacity.txt) sampled GPU-wide peaks every 100 ms at the three capacities above, measuring 2224/2226/2228 MiB contiguous and 2226/2230/2238 MiB resident.

## Matched end-to-end benchmark

[Raw requests, replies, logs and samples](step9_runs/20261217_024416/) · [per-request counters](step9_runs/20261217_024416/metrics.json) · [timings](step9_runs/20261217_024416/runs.csv)

Run python benchmarks/step9_compare.py from the engine root. The four groups ran in table order on the i7-11800H and RTX 3050 Ti Laptop 4 GiB, with 8 CPU threads, the same Qwen GGUF and prompt as Step 8, context 512, temperature zero, 16-token warmup, five 64-token streamed requests each and reset prompts between trials. All 20 replies were byte-identical. Each measured request evaluated 44 uncached prompt tokens plus 64 generated tokens. Prompt rate uses forward time excluding tokenization. TTFT includes HTTP overhead. Decode uses 63 intervals after the first token. Model loading is excluded.

| Mode | Decode mean ± SD tok/s | Median | TTFT s | Prompt tok/s | Peak RAM MiB | Peak VRAM MiB | Peak GPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU |6.24 ± 0.29|6.26|7.000|6.35|2048|82|6%|
| CUDA contiguous, CPU attention |26.43 ± 1.87|26.74|1.461|30.58|2050|2224|95%|
| CUDA FlashKV, CPU attention |17.55 ± 1.00|17.16|1.884|23.47|2022|2224|92%|
| CUDA FlashKV, device attention |24.44 ± 0.13|24.43|1.711|25.94|2016|2232|96%|

| Mode | H2D B/request | D2H B/request | Attention wall ms/layer | Device KV staging ms/request | VRAM lookup hits |
|---|---:|---:|---:|---:|---:|
| CPU |0|0|0.187|0|N/A|
| CUDA contiguous |32735232|105449472|0.823|0|N/A|
| CUDA FlashKV CPU attention |32735232|105449472|1.216|0|N/A|
| CUDA FlashKV device attention |1010880|65636352|0.915|6.66|99.91%|

RAM is Windows peak process working set. GPU-wide samples every 250 ms include startup and desktop use. Attention wall time includes waiting for pending projections and KV access on GPU layers. It excludes the subsequent CPU result upload. Staging measures block lookup, pinning and preparation within the attention interval. Device hit rate counts already allocated device blocks, including slots reused across requests. It does not measure prefix reuse. All four configurations recorded zero SSD reads and writes, giving 0 MiB/s each way. The benchmark did not exercise physical SSD bandwidth. Per-request metrics use lightweight counters at copy sites with no diagnostic event serialization.

Resident attention reduced H2D by 96.9% and D2H by 37.8% versus contiguous CUDA. It ran 7.5% slower in mean decode than that fresh baseline and 39.2% faster than FlashKV with CPU attention. The historical CPU 8/12 and CUDA means were 5.61/5.58/23.29 tok/s. The fresh hybrid group declined from 28.93 to 23.92 tok/s, and GPU temperature peaked at 83.84 C in the final group. Fixed order and changing operating conditions limit causal conclusions. Keep contiguous CUDA for this short workload. No general speedup over Step 8 is established.

## Files and limits

- BhramaEngine.cpp and BhramaEngine_cuda.cu/.cuh implement integration, checkpoints, diagnostics and error handling.
- backends/cuda/attention.cu/.cuh and kv_transfer.cu/.cuh implement device I/O, ordering, transfer cleanup and safe waits.
- core/kv_cache/kv_cache_storage.hpp and storage/bhrama_flash_kv/flash_kv.cpp/.hpp implement counters, placement, pinning and demotion.
- tests/test_cuda_execution.cpp and tests/test_cuda_attention.cpp extend error, pressure and concurrency coverage.
- benchmarks/validate_cuda.py, step9_capacity.py, step9_compare.py and the linked reports and data reproduce the runs. The old comparison script received a progress-print indentation repair. Its historical results were left intact.

The matched run preceded final cleanup of consumed transfer records and CUDA allocation error state. The final binary passed CUDA CTest, pressure and capacity checks. Further validation should cover fully populated long contexts, mixed CPU suffix placement, repeated randomized benchmark order and sustained SSD traffic. The host still builds and uploads the address table per layer. Device attention waits per layer and computes full history. Separate engine instances still share the process-wide activation allocator. Use one engine per process and separate cache directories. Step 10 and new storage formats remain outside this change.

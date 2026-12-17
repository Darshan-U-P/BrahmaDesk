# Step 10 architecture audit

Initial checkout 24ede66, clean. Step 9 measured 26.43 tok/s contiguous hybrid and 24.44 resident. With 99.91% residency there may be little work to hide.

## Existing flow

```mermaid
flowchart LR
  T[forward_into layer N] --> Q[Default stream QKV and RoPE]
  Q --> A[FlashKV run_cuda_attention]
  A --> I[KVBlockIndex layer and aligned start]
  I --> S[SSD restore on miss]
  S --> R[RAM]
  R --> H[Pinned async H2D then immediate wait]
  H --> V[VRAM block map]
  I --> V
  V --> P[Pin full history]
  P --> K[Attention stream and completion event]
  K --> F[Release pins and launch O and FFN]
  T -. proposed lookahead .-> L[Existing blocks in upcoming layers]
  L --> B[PrefetchEngine and AsyncIOScheduler]
  B --> H
```

BhramaEngine.cpp forward_into runs each layer in order in both prompt and decode. Existing prefetch_memory_range warms mapped weights only. Contiguous storage owns flat host arrays. BhramaEngine_cuda.cu reuses persistent activations. attention.cu waits on a producer event, writes device K/V rows, uploads a pointer table and reads full causal history before synchronizing its completion event. FlashKV serializes access and releases scoped references afterwards. Host attention acquires blocks per head and pass. The current position is writable.

KVBlockManager owns metadata and aligned host allocations. KVBlockIndex maps layer and aligned start to stable IDs. MemoryTierManager accounts one primary tier per ID. FlashKV owns the allocation ID map. CUDATransferEngine owns pinned and device buffers, stream events and active references. VRAM pressure demotes unpinned LRU blocks to RAM. EvictionManager writes unpinned RAM victims through SSDStorageBackend, which validates format, length and checksum on restore. AsyncIOScheduler has priority queues, cancellation of queued reads and worker latency counters. Each block has its own file, so batch submissions can share a scheduling pass but a single contiguous read would require a format change.

## Gaps and integration plan

PrefetchEngine.predict_and_prefetch looks ahead for one aligned start. Only tests call it. prefetch_block deduplicates, poll advances reads or transfers, consume_block and notify_evicted track usefulness. CUDA completion currently changes tier accounting without installing FlashKV device ownership. SSD completions stop in RAM. Completed I/O payloads persist, cancellation only covers queued reads, and staged bytes can survive failures. Existing cache hits, transfer events and SSD counters do not identify consumption by attention.

1. Schedule at the start of the layer loop before projections. Visit nearer layers first and only existing complete historical blocks before the writable block. Skip fully resident histories cheaply.
2. Own the scheduler in FlashKV. Advance reads at layer boundaries and before attention under the cache mutex. Reuse the async SSD queue and validated reads.
3. Pin RAM sources, stage through the existing asynchronous transfer engine, and publish allocation IDs to FlashKV only after completion. Join matching demand and drain obsolete work before teardown.
4. Cap outstanding staging, preserve demand headroom and yield to demand eviction. Count use after successful attention and distinguish late arrivals from hits.
5. Exercise both builds, failures, concurrency, forced pressure, numerical parity and real sequence lengths. Keep prefetch disabled by default.

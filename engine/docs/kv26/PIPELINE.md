# BhramaFlashKV V2.6 Pipeline

## Data path

The V2.6 prefetch path keeps the existing KV contents and exact-attention lookup rules. A predicted block is only a read-ahead hint; attention still requests the real block ID and uses the ordinary demand path if the hint missed or failed.

1. `Pipeline::offer` reserves a bounded host/device ring slot and submits an SSD read into that pinned host slot.
2. `SSDStorageBackend::read_block` validates the file header, payload length and checksum. It no longer creates a payload vector and copies it into the destination.
3. Independent file reads take a shared storage lock. Writes, deletes, initialization and shutdown take an exclusive lock, so reads can overlap while block files remain stable.
4. On verified read completion, the I/O worker queues a nonblocking host-to-device copy on the dedicated CUDA stream and records per-block CUDA events.
5. Attention waits only for the requested block's event. A read or transfer failure marks that replica invalid and returns to the existing exact demand path.
6. Slot retirement waits for its I/O request and upload event before reuse. The successful path has no device-wide synchronization.

## Adaptive concurrency

The read limit is configurable through `--kv-prefetch-max-inflight`. Adaptive mode starts at eight outstanding reads and changes the limit in steps of four. It samples the latest eight read and queue intervals every eight successful reads. Its queue thresholds are tied to measured prediction lead time, with separate high and low thresholds to avoid oscillation. Real staging or GPU-upload pressure can reduce the limit immediately; latency-only pressure must persist across two sampling windows.

Adaptive mode remains opt-in. Existing modes and the default limit remain unchanged. The controller does not use prediction to drop a KV block required by attention.

## Shared memory reservations

The native CLI reserves weight cache, model staging, active KV, KV prefetch and transfer staging through `StreamBudget` before workers start. The `--kv-reserve-mb` option supplies GPU headroom. The pipeline also checks current CUDA free memory before allocating pinned and device rings.

These are process-level reservations. Other applications can still consume GPU memory after startup, CUDA workspace growth is runtime-dependent, and Windows driver accounting is outside the budget. Allocation failures therefore use the exact fallback path and do not authorize use of an incomplete KV block.

## Measurements

Pipeline reports distinguish:

- I/O queue delay: queued to worker start.
- worker handoff delay: worker start to file read start.
- SSD file service and p95.
- RAM-to-VRAM event duration and upload lead time.
- prediction lead, late and unused counts, failures, and upload bytes per output token.
- logical SSD read count/bytes and peak overlapping read calls.

Windows physical-drive bytes and time are sampled separately by the benchmark harness. They include all system activity and OS file-cache effects, so they are not presented as per-model or per-KV physical NVMe traffic. Hardware cache-miss and bandwidth counters are not reported because they were not available in this run.

## Reliability boundaries

The CPU fallback, CUDA attention math, KV block format, model weights and tokenizer path are unchanged. Predictive copies remain non-authoritative. A bad checksum, missing file, failed CUDA event, cancelled request, invalidated block or late prediction cannot replace the exact block demand with predicted data.

The ordinary Qwen3 MoE checkpoint does not acquire MFlashKV's trained sparse-attention indexer through this work. V2.6 only changes movement and scheduling of the engine's existing exact KV blocks.

# BhramaEngine V2.5 • Predictive KV transfers

[Measurements](RESULTS.md) · [Hardware](HARDWARE.md) · [Phase 5 model review](../kv5/FEASIBILITY.md)

## Contract

This is an opt-in transport optimization for exact FlashKV. It leaves routing, weights, token selection and the attention read set intact. Qwen3 uses completed historical blocks in a two-layer window. No trained sparse indexer is implied. The active partial block is never eligible. The primary FlashKV tier remains authoritative even when a temporary GPU copy is in use.

| --kv-prefetch value | Path |
|---|---|
| off / on | Existing FlashKV demand / legacy policy |
| lookahead | Phase 5 two-layer hints and primary-tier promotion |
| async | One nonblocking copy per selected historical block |
| batch | Combine adjacent ready blocks within each target layer |
| pipeline | Batch with adaptive candidate ranking and pressure checks |

For TransformerEngine add `--flash-kv --flash-kv-dir <session> --kv-prefetch pipeline --kv-prefetch-stats`. For the native preview add `--experimental-cpu --flash-kv-dir <session> --kv-vram-mb 64 --kv-prefetch pipeline --bench-flash`. Supply your own model and generation options. Use a private writable session directory. Add `--kv-timeline` to these diagnostics for per-block records. Keep exact attention. The CPU path retains ordinary Phase 5 restoration when device staging is unavailable. A disabled pipeline is identified by the pipeline report. Default policy is unchanged.

## Lifetime and scheduling

1. FlashKV plans for L+2. Preview decode issues hints after attention and before expert execution. Main TransformerEngine schedules at layer entry. The scheduler bounds the candidate window at 32 and deduplicates by physical block ID within the position. Exact history has known demand. A smoothed success ratio (used + 8)/(used + failures + cancellations + 8) penalizes risky transfers. This is a transport estimate, not model confidence.
2. Full mode ranks by expected overlap using two measured layer intervals, SSD and DMA exponential moving averages, queue load, cache occupancy and traversal order. Occupied slots, pinned and device limits and outstanding I/O impose hard admission caps. Ref-counted blocks remain on the normal path. No candidate can remove another block from the authoritative read set.
3. A three-way ring maps target layer modulo three to paired pinned and GPU storage. A RAM source is copied under the owner lock. The existing asynchronous file workers deliver checksummed SSD payloads. The owner polls at layer boundaries and demand. Ready consecutive logical blocks in adjacent staging slots share one CUDA copy and event. A missing neighbor never delays submission of a ready run. SSD completion alone cannot initiate DMA until the next poll.
4. CUDA receives an immutable pointer table in original attention order. Only matching ID, layer, position and complete prefix geometry can use a replica. The attention stream waits on distinct completion events for the chosen copies. Existing attention completion protects the pointer table and borrowed storage. No device-wide barrier was added. Reclamation can wait for an individual event. The copy stream drains on an exceptional submission error.
5. A missing or failed hint returns to ordinary verified demand restoration. A damaged authoritative file that cannot be restored must fail inference. In-place writes invalidate copies. Session reset cancels queued I/O and drains work before releasing buffers and streams. A copy can coexist with eviction of its primary because it owns its bytes.

## Budget controls

All limits below are MiB. Values in the benchmark are intentionally small for pressure testing.

| Purpose | Main | Preview |
|---|---|---|
| Active device | --flash-kv-vram-mb | --kv-vram-mb |
| General RAM | --flash-kv-ram-mb | --kv-ram-mb |
| Temporary GPU copies | --kv-prefetch-vram-mb | --kv-prefetch-vram-mb |
| Pinned copy ring | --kv-pinned-mb | --kv-pinned-mb |
| Pending read payloads | --kv-prefetch-ram-mb | --kv-prefetch-ram-mb |
| Device safety reserve | --kv-reserve-mb | --kv-reserve-mb |

The optional `--kv-prefetch-max-inflight` controls pending file reads (default 4). For a storage-bound long-context experiment try 32 with `--kv-prefetch pipeline`. This setting cannot bypass the payload budget, ring capacity or the underlying queue cap. See the paired depth experiment before selecting a value.

Ring halves are equal in size and capped by the smaller of pinned, temporary GPU and free memory after reserving active KV and headroom. Each layer can hold at most 32 copies. Pinned and temporary GPU limits default to 8 MiB each and the safety reserve defaults to 512 MiB. The main planner accounts for copy capacity before allocating weights and explicitly preserves the configured expert budget. Preview also accounts for the ring in the shared budget and reserves expert capacity before initialization. These controls bound the additional staging allocations. Primary transfer pools, temporary checksum buffers, driver allocations and other processes have separate costs. No performance isolation from PCIe contention is guaranteed.

## Reading the trace

`kv_event` fields are ID, layer, position, block start, prediction, file read start/end, pinned ready, upload start/end, demand, consumption, used, failed and late. Times are monotonic milliseconds. Zero denotes an absent stage. Device times use CUDA event elapsed time mapped to a host epoch at initialization, so very short cross-clock differences are approximate. Demand is recorded at block lookup. Consumption is the host observation of successful attention completion, not a timestamp of an individual GPU load. Ready resident blocks skip both transfers. Optional detailed history is capped at 65,536 rows. Aggregate counters continue.

- File service includes the backend lock, buffered file read and validation. SSD-to-pinned time additionally includes polling delay and CPU staging. Pinned-to-device time includes queueing. Lead is demand minus prediction or upload completion respectively.
- Late is determined at demand by completion status. Unused counts submitted hints without consumption. The legacy prefetch log and the lookahead counters use different completion criteria. Use the latter for Phase 5 onward.
- KV H2D includes primary block uploads and temporary copies over the entire request, divided by outputs for the normalized value. Expert uploads, queries and pointer tables are separate. D2H reported by the existing cache includes attention outputs. These counters measure application copy volume, not hardware bus traffic.


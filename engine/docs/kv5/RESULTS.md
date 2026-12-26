# Phase 5 measurements

**Decision** Keep lookahead opt-in. No adapted checkpoint was available for learned prediction. [Feasibility](FEASIBILITY.md) explains why that comparison is unavailable.

## Scope and method

Windows, i7-11800H, RTX 3050 Ti Laptop GPU (621.01), D drive NVMe. Native Qwen3-30B-A3B Q4_K_M, six threads. The preview decoder used full FlashWeight with 8 MiB staging and a 512 MiB weight cache. Each case used a fresh process and cache directory, one discarded warmup and three measured runs in seeded random order. Same 20 prompt tokens and five greedy outputs. Token IDs from the pre-change executable were 7281, 11, 10339, 279, 6672. Compare within each pair. OS file cache was not flushed, GPU power was not locked and a CPU build overlapped part of the first series. The final GPU exchange change and CPU logger fix followed that first series. Binary hashes are in the raw records.

Decode is four intervals from first to fifth token. Request time includes native setup, prompt and generation. Wall time includes process startup and shutdown. Memory is peak process working set and sampled whole-device VRAM, both MiB. Each cell is a median. KV budgets exclude weights, staging, allocator and runtime overhead.

| Preview path | Decode tok/s | ms/token | Request s | Wall s | RAM | GPU |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 1.388 | 721 | 12.92 | 13.52 | 1400 | 134 |
| FlashKV in RAM, 32 MiB | 1.437 | 696 | 13.81 | 14.35 | 1401 | 134 |
| 4 MiB RAM, SSD demand | 1.332 | 751 | 12.51 | 12.90 | 1399 | 134 |
| Same, existing prefetch | 1.197 | 836 | 12.03 | 12.31 | 1399 | 134 |
| Same, lookahead | 1.395 | 717 | 11.50 | 11.94 | 1399 | 134 |
| 32 MiB VRAM, lookahead | 1.536 | 651 | 13.36 | 13.67 | 1513 | 215 |
| GPU experts, 4 MiB VRAM, 32 MiB RAM, demand | 1.580 | 633 | 12.14 | 12.49 | 1327 | 917 |
| Same, lookahead | 1.655 | 604 | 12.43 | 12.72 | 1327 | 917 |

The first six rows have CPU experts. The second series gives experts 512 MiB of GPU cache. With KV in GPU memory alone all 184 candidates were resident, so no prefetch hit rate exists. Under the 4 MiB GPU limit with 32 MiB RAM, 184/184 transfers were consumed, none late or unused. Decode improved 4.8% but median request time rose 2.4%.

Each of the three SSD-only pressure cases read 416 logical blocks (26 MiB). Median per-run mean buffered file service times were 0.420, 0.614 and 0.429 ms/read for demand, existing prefetch and lookahead respectively. Effective logical rates were 148.8, 101.8 and 145.5 MiB/s using summed read durations. Physical NVMe traffic and hardware latency were unavailable. No physical throughput is inferred. All 184 SSD lookahead requests were consumed, 100% late and 0% unused. Median accumulated wait was 161 ms. A full RAM tier defers eviction until demand, so completed file reads can still require waiting for admission. Decode ranged from 1.21 to 1.71 tok/s for that policy. The median difference versus demand is smaller than this variation.

## Three-tier test

The final pair uses the GPU expert cache with 4 MiB VRAM and 1 MiB RAM for KV. The earlier [instrumentation run](../../benchmarks/kv5/tiers.jsonl) detected 184 successful SSD-to-RAM requests but zero speculative device transfers. Its original late counter missed GPU uploads at demand, so those records are excluded from the summary. The corrected build tracks required demand uploads separately from the legacy prefetch completion state.

| 1 MiB RAM + 4 MiB GPU KV | Decode tok/s | ms/token | Request s | Wall s | RAM MiB | GPU MiB | ms/read | Logical MiB/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Demand | 1.271 | 787 | 12.186 | 12.553 | 1326 | 917 | 0.468 | 133.5 |
| Lookahead | 1.477 | 677 | 11.677 | 11.943 | 1326 | 917 | 0.379 | 164.9 |

Decode was 16.2% higher and request time 4.2% lower in this short rerun. Both modes made 401 logical reads (25.06 MiB). The 184 staged blocks were all used in RAM, but none was ready in VRAM before demand. GPU late rate was 100%, unused rate 0%, and median summed wait 176 ms. Earlier staging did not reduce logical read volume. Variation in buffered read speed and the small sample prevent attributing the difference solely to lookahead.

## Correctness and reproducibility

- Release CTest passed [22 CPU tests](cpu-tests.txt) and [23 CUDA tests](cuda-tests.txt). The CPU build required guarding existing CUDA-only MoE diagnostic fields. CUDA linking still emits a runtime library conflict warning (LNK4098).

- Main TransformerEngine CPU smoke test, four-token blocks and three output tokens. Off and lookahead emitted identical bytes. All 276 planned blocks were already resident. This checks wiring, not disk performance or answer quality.
- The preview used 16-token blocks. Two-layer scheduling covered 46 targets over four decode steps with one completed block per target. Observed read-set precision and recall@32 were 184/184, a trivial exact-history result. It says nothing about learned sparse prediction or long-context quality. An isolated 40-block test checks truncation at 32. No learned accuracy or MFlashKV performance is available.
- The storage test injects duplicate, out-of-range, missing and throwing index results. It checks individual restored K and V values, complete and partial snapshot blocks, and rejection of a reused destination.
- Before changing defaults, repeat at longer prompt lengths with matched thermal conditions, confidence intervals, a larger decode window, multiple requests and per-process GPU telemetry. Validate an adapted model against its reference attention before enabling any learned selection.

Run from the engine directory with the existing model on D, Release binaries, Python and the comparison runner dependencies. Use new stems for each run. Raw logs include local file paths.

```powershell
python benchmarks/kv5/check_main.py
python benchmarks/kv5/bench.py basic2
python benchmarks/kv5/bench.py gpu2 hybrid
python benchmarks/kv5/bench.py storage2 tiers
python benchmarks/kv5/summary.py basic2 gpu2 storage2
```

[Summary CSV](../../benchmarks/kv5/summary.csv) · [First series](../../benchmarks/kv5/results.jsonl) · [GPU exchange](../../benchmarks/kv5/hybrid.jsonl) · [Three tiers](../../benchmarks/kv5/device.jsonl)

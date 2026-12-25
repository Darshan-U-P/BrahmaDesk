# BhramaFlashKV development changelog

## Baseline and implementation plan

Started on codex/native-models at 51f2bf5 with local edits including the engine entry point, build list and an untracked native decoder. Saved local status, tracked diff and original native CLI under build/afkv2. The existing CUDA build passed the three storage, async and prediction tests.

1. Add bounded timing and reuse estimates under the existing storage lock. Preserve fixed scheduling and exact selection.
2. Extend async queues with demand precedence and slack ordering. Defer disposal until worker or CUDA event completion.
3. Connect admission and instrumentation to both CLIs. Exercise failure and pressure cases in CPU and CUDA builds.
4. Compare six policies in paired hybrid runs using private cache directories and token traces. Keep historical data intact.

## Implementation record

| Files relative to the engine root | Change |
|---|---|
| storage/bhrama_flash_kv/adaptive.hpp (new) | Policy configuration, option validation, monotonic forecast times, deterministic slack comparator, moving averages, bounded block history, per-layer observations and horizon clamp. |
| core/kv_cache/kv_cache_storage.hpp | Append prediction settings to the existing FlashKV configuration. Preserve the fixed default. |
| storage/bhrama_flash_kv/flash_kv.hpp and flash_kv.cpp | Initialize and reset per-cache history and reserved candidates. Measure demand restoration, compute pressure limits, reconcile pending work, rank candidates, protect references, guard cold exchanges, cancel stale full-mode work and record observed deadlines. Use existing transfer events and demand retrieval. |
| storage/bhrama_flash_kv/async_io.hpp and async_io.cpp | Carry optional forecasts and dispatch sequence through the existing queues. Reserve demand capacity, rank eligible speculation, measure queue delays and read EMA, and mark queued cancellations under lock before waking waiters. |
| storage/bhrama_flash_kv/prefetch_engine.hpp and prefetch_engine.cpp | Serialize transitions, preserve logical identity across promotion, defer active cancellation, dispose of completed speculative buffers safely, initialize host data before attachment, reclaim terminal reservations, count waste and failures, and expose common structured output. |
| storage/bhrama_flash_kv/ssd_backend.hpp and ssd_backend.cpp | Count logical read calls, validated payload bytes, failures and locked service time. Retain file layout and checksums. Provide fixture access for deterministic worker gating. |
| BhramaEngine.cpp and core/native/cli.hpp | Parse the shared policy flags and print counters. Native benchmark mode records input and greedy IDs, stopping behavior and intervals. The native CLI was already untracked in this working tree. |
| tests/test_prefetch_engine.cpp | Add deterministic policy, queue, allocation, cancellation, concurrent restoration and CUDA lifetime coverage. |
| tests/native_hybrid.py | Extend the pre-existing untracked hybrid fixture with a six-mode EOS and printed-logit comparison on CPU and CUDA. |
| benchmarks/adaptive_compare.py and benchmarks/adaptive_summary.py (new) | Run the six-policy paired matrix, keep warmups, verify traces and compute the measured tables. |
| benchmarks/flash_adaptive_v2.jsonl (new) | Preserve all 72 final runs. Development pilots are excluded. |
| documentation/BhramaFlashKV_Adaptive_Prediction_Report.md and this changelog (new) | Record design, controls, test evidence, performance and limitations. |

## Validation decisions

The first pilot admitted no new-policy transfers under short-context VRAM saturation. Restored guarded cold-block exchange with headroom for host history. Rebuilt and measured all policies again. Both final suites passed. The results support keeping the new modes optional. No changes were required to attention kernels, the CUDA transfer manager, the eviction algorithm, the BFKV format or the desktop application. No model or historical archive was deleted. No commit or push was made.

# BhramaEngine 1.3 • technical review

**Status — optimization candidate.** The native engine is faster on the tested Qwen3 MoE workload. The candidate does not meet the entire unified performance specification. The strongest measured gain is in prompt and decode latency. The biggest remaining issue is repeated expert traffic.

## Evidence and navigation

- [Execution dependencies](Architecture_Map.md), [control](BhramaEngine_1_3_Baseline_Report.md), [profile](BhramaEngine_1_3_Profiling_Report.md) and [initial bottlenecks](BhramaEngine_1_3_Performance_Bottlenecks.md)
- [CPU](BhramaEngine_1_3_CPU_Backend_Report.md), [CUDA](BhramaEngine_1_3_CUDA_Backend_Report.md) and [online placement](BhramaEngine_1_3_Hybrid_Execution_Report.md)
- [FlashWeight and KV](BhramaEngine_1_3_FlashWeight_Report.md) and [real MoE validation](BhramaEngine_1_3_MoE_Optimization_Report.md)
- [Benchmark tables and methodology](BhramaEngine_1_3_Benchmark_Report.md) and [files and reproduction](BhramaEngine_1_3_Development_Changelog.md)

## What changed

The main changes reduce scalar unpack work, share weight decoding across prompt activations, avoid repeat KV lookups across heads, replace frequent linear cache searches, recycle inactive allocations and reduce the cost of Windows buffered reads. No new runtime dependency on llama.cpp was added. The planner learns latency per dependent chain and remains an explicit preview option. Scores, expert weights, model files and greedy selection are unchanged.

The historical full native median was 350.8 seconds per process. The measured 1.3 pair took 62.5 seconds native and 26.1 seconds with the separate upstream harness. This result includes setup and teardown. Native throughput was 3.33 prompt and 2.74 decode tokens/s using a 3072 MiB weight budget. The upstream reference reached 9.78 and 15.68. The 64 native token IDs matched the original native run. This comparison ran before the last CPU-only FlashKV guard. Its GPU configuration continues to enable both CUDA and FlashKV.

## Validation boundaries

CPU and CUDA Release builds succeeded with MSVC on Windows. CTest passed [20 CPU cases](../../build/v13/placement-cpu-test.log) and [24 CUDA cases](../../build/v13/placement-cuda-test.log). The additional dense routing check compares automatic attention against explicit CPU with zero transfers. Other cases cover compact synthetic MoE, streamed and direct references, quantized rows, KV tiers, prediction, transfer, budget handling and SmolVLM. The synthetic Qwen3 fixture exercises two full prompt tiles plus a trailing token. The largest recorded projection deviation across the candidate sweep was 0.00000418 or less. Compute Sanitizer memcheck reported zero errors in the projection and short MoE checks before the final CPU guard. These checks do not constitute race or leak verification on all paths. UBSan and TSan were unavailable in this Windows toolchain. The comparison and projection harness builds emitted a runtime library conflict warning (LNK4098). Release execution and tests succeeded. Resolve the warning before distribution.

## Remaining work

1. Investigate the higher weight upload volume and lower GPU hit rate with paired cache-policy ablations. Prioritize coalescing prompt requests by expert, preserving aggregation order and verifying logits against the reference.
2. Repeat full pairs across CPU and both GPU caps with a stable power profile and comparable cache conditions. The current long run is a single reproduction sample. GPU counters and system tracing privileges limited attribution. Dense GPU prompt throughput regressed in the paired small-model test.
3. Replace the sparse working-set heuristic only after measuring long contexts and memory pressure. Qualify mapped CPU, bounded streaming, dynamic and fixed policies independently before extending placement to the dense HTTP path. Test forced SSD spill and VRAM at 8K and beyond.
4. Evaluate cost-based worker participation and grouped GPU launches. The original persistent CPU scheduler remains. Long-term stability, ARM, non-MSVC SIMD, AVX-512 kernels, calibrated PCIe/storage selection and cross-platform performance are outside the verified results.
## Final build qualification

The CPU placement guard passed the complete [20-test AddressSanitizer suite](../../build/v13/placement-asan-test.log), including SmolVLM. The subsequent Q5_0 change passed the rebuilt [20-test CPU suite](../../build/v13/q5-phase14_cpu-test.log), [24-test CUDA suite](../../build/v13/q5-phase14_cuda-test.log) and [19-test AddressSanitizer run](../../build/v13/q5-asan-test.log). The last sanitizer run excluded the long Q8_0 vision case. The normal CPU and CUDA runs included it. The Q5_0 check compares an unaligned row against the independent scalar decoder and is included in all three runs.

The supplementary [Q5_0 gate investigation](BhramaEngine_1_3_CPU_Backend_Report.md) measured a 6.2× improvement in six-thread matrix-vector time. Model presets combine several quantization types. Inspecting the actual gate tensor, rather than choosing a kernel by the model's file name, exposed this bottleneck.

The final binary also passed [Compute Sanitizer on real MoE](../../build/v13/release-memcheck.log) with zero errors. The [final CLI prompt-order experiment](../../benchmarks/v13/full_order.jsonl) recorded 61.20 s tiled versus 71.39 s token-major, with the same 64 native IDs. This is separate from the paired external comparison. The final ten-run dense medians were 12.42 CPU and 77.98 GPU decode tok/s. GPU prompt rate requires follow-up. See the benchmark report for sampling and limitations.

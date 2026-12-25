# Qwen3 MoE • 1.3 candidate

## Execution

The model is Qwen_Qwen3-30B-A3B-Q4_K_M.gguf, 18,632,184,480 bytes. Its eight selected experts per layer are still evaluated in router order, with original weights and aggregation. Direct F32 router access avoids repeated element conversion. The decoder walks layers inside an eight-token prompt tile. Each token sees only earlier positions and itself. Each layer's independent attention output projections can share Q5_K row decoding, then the existing feed-forward chain runs per token. Decode still processes a single activation. The CLI switch `--reference-prefill` preserves the token-major control for testing.

Cache history ranks projections for reuse. The allocator reuses retired storage only after dependency completion. Online placement samples whole dependent expert chains. The policy and the weight predictor are separate. No change to top-K selection or speculative acceptance is required.

## Observations

The full candidate run served 73,728 expert calls. The measured GPU projection counters were 135,539 hits and 85,645 misses. The allocator recycled 59,931 buffers. Host lookup counters were 97 hits and 1,304 misses, or 6.92% of actual lookups. There were also 84,244 host admission bypasses. Counting those as cache hits would overstate reuse. Read requests numbered 87,220 including 70,116 repeated logical reads. Staging wait P50/P95 was 0.0405/0.0630 ms. Expert service P50/P95 was 0.180/1.511 ms. Expert projection load through submission took 0.331/0.557 ms. The latter excludes subsequent GPU completion.

The forecast counted 5,640 useful and 5,399 late cases against 7,782 accepted forecasts. These counters can overlap. Expert identity matched 29,972 of 73,344 predictions. These are scheduling diagnostics, not generated token prediction accuracy. The longer run generated the same 64 IDs as the original engine. llama.cpp diverged at the twelfth token on both old and new native comparisons. No equivalence claim extends beyond these fixtures.

The next bottleneck is repeated expert movement. Group equal expert IDs inside each prompt tile while retaining per-token aggregation order. Measure upload savings and ID parity before enabling it. The current path does not implement cross-token grouped expert GEMM, multi-GPU scheduling or a new routing algorithm.

[Full evidence](../../benchmarks/llamacpp_comparison/results/20261225_143027_053525/comparison_raw.jsonl) · [Storage](BhramaEngine_1_3_FlashWeight_Report.md)

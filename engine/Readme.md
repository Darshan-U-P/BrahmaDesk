# BhramaEngine

BhramaEngine runs dense Qwen2 and Qwen2.5 text generation in C++20 with optional CUDA offload. It reads single-file GGUF v2/v3 and uses its own tokenizer, sampling and HTTP server. No Python installation or external inference runtime is required.

## Native CPU preview

[Try additional text families and image input](docs/architecture_registry/NATIVE_CPU_PREVIEW.md) with the opt-in `--experimental-cpu` command. The guide separates real-checkpoint smoke tests from synthetic MoE and MLA tests. The default server and desktop continue to use the production registry.

## Build on Windows

Use Visual Studio 2022 with C++ tools and CMake 3.20 or newer. For CUDA, install the toolkit and Visual Studio integration. Check that configuration detects the CUDA compiler.

```powershell
cmake -S . -B build/phase14_cpu -A x64 -DCMAKE_CUDA_COMPILER=NOTFOUND
cmake --build build/phase14_cpu --config Release
ctest --test-dir build/phase14_cpu -C Release --output-on-failure

cmake -S . -B build/phase14_cuda -A x64
cmake --build build/phase14_cuda --config Release
ctest --test-dir build/phase14_cuda -C Release --output-on-failure
```

## Generate, inspect or serve

```powershell
$model = 'D:\model\Qwen2.5-0.5B-Instruct-Q4_K_M.gguf'
.\build\phase14_cpu\Release\BhramaEngine.exe --inspect-model $model
.\build\phase14_cpu\Release\BhramaEngine.exe -m $model --load-mode cpu -t 4 -c 512 -p "Hello" -n 32
.\build\phase14_cuda\Release\BhramaEngine.exe -m $model -ngl -1 --attention-backend auto --prefill-mode auto -p "Hello" -n 32
.\build\phase14_cpu\Release\BhramaEngine.exe -m $model --host 127.0.0.1 --port 8080
```

Omit the prompt to serve GET /health, GET /v1/models and POST /v1/chat/completions with JSON or streaming responses. The only task is generate. Use --dump-compatibility-json for the registry.

The CPU path uses a persistent worker pool with scalar and AVX2/FMA quantized kernels. CUDA uses persistent buffers, layer offload and batched prefill. Select attention with --attention-backend auto|cpu|cuda. FlashKV supports tiered storage and predictive prefetch. Use --flash-kv, --flash-kv-dir and --ssd-cache-dir for cache placement. Exact attention is the default. Sparse selection remains experimental.

## SSD weight streaming on Windows

For a single-file model larger than available memory, enable bounded host staging. This example uses two 16 MiB CPU buffers, up to 2 GiB of additional cached projections and a reusable 16 MiB CUDA tile.

```powershell
.\build\phase14_cuda\Release\BhramaEngine.exe -m "D:\model\Qwen2.5-72B-Instruct-Q4_K_M.gguf" --load-mode cpu+ram+ssd+gpu -ngl -1 --weight-stream-mb 32 --weight-cache-mb 2048 --weight-stream-cuda --flash-kv --flash-kv-dir D:\model\flashkv_stream --flash-kv-vram-mb 64 --flash-kv-ram-mb 128 -t 4 -c 128 -p "The capital of France is" -n 2
```

For CPU-only streaming use `--load-mode cpu --weight-stream-mb 32` and omit `--weight-stream-cuda`. The cache is optional. Dense decoding can read tens of gigabytes per token. See the [streaming report](docs/architecture_registry/WEIGHT_STREAMING.md) for memory accounting, expert loading, tests and limitations.

## Native execution policy

Only NativeValidated models passing metadata, tensor, and operator checks can run. Dense Qwen3 remains NativePartial because of a numerical mismatch. MoE models, DeepSeek, Gemma, Llama, Mistral and unknown architectures are Unsupported. Both statuses block generation and server startup. See [compatibility](COMPATIBILITY.md) and the [migration audit](docs/architecture_registry/NATIVE_ONLY_AUDIT.md). Earlier reports describe their original milestones.

## Phase 14 Step 1 report

The source audit found that native `LayerWeights` stores one dense gate/up/down FFN per layer. CPU inference has scalar and AVX2/FMA quantized row dot products with row-parallel GEMV. CUDA has custom quantized GEMV and a same-weight multi-row path; it does not yet expose grouped expert GEMM. The CUDA layer loader budgets dense projections and offloads a layer prefix, so it cannot safely be reused to account for every expert. BhramaFlashKV manages attention KV blocks, not model weights; expert residency needs separate ownership and lifetime rules.

The four MoE families also have different routing policies and block structure. The design keeps each policy and tensor map in an architecture adapter while sharing only validated dispatch, grouped projection, weighted aggregation, and memory primitives.

![Architecture-specific MoE routing comparison](docs/architecture_registry/images/phase14_architecture_routing.svg)

Read the full [Phase 14 audit](docs/architecture_registry/PHASE14_MOE_AUDIT.md), [technical design and milestone roadmap](docs/architecture_registry/PHASE14_MOE_DESIGN.md), and [test and benchmark plan](docs/architecture_registry/PHASE14_MOE_TEST_PLAN.md).

## Phase 14 Step 2 router foundation

The `core/moe/` CPU library provides validated routing configuration, FP32 router projection, stable softmax/sigmoid transforms, deterministic top-K (ties prefer lower expert IDs), per-token normalization and Qwen3-MoE/Mixtral routing policies. Release builds passed in CPU-only and CUDA-enabled configurations. CTest passed 11/11 in CPU-only and 14/14 in the CUDA-enabled configuration. The CUDA-enabled suite exercised the existing CUDA tests; **there is no CUDA MoE router kernel**.

This is a standalone mathematical reference, not a model execution path: the runtime does not yet map MoE GGUF tensors or use the router and dispatch plan to execute expert FFNs. Model execution is disabled for MoE. See the [Step 2 router report](docs/architecture_registry/PHASE14_MOE_STEP2_ROUTER.md) for APIs, policy details, hand-calculated numeric checks, build results, and limitations.

## Phase 14 Step 3 dispatcher

The CPU dispatcher converts token-major routes into a stable expert-major plan using count, prefix sum, and scatter. It preserves every token and original route-slot index exactly once, validates the complete mapping, and reuses caller-owned `O(E)` scratch. CPU-only Release CTest passed **12/12**; CUDA-enabled Release CTest passed **15/15**. The CUDA build compiles the same CPU dispatcher; no CUDA MoE code is present. No dispatch benchmark was run.

This is assignment grouping only. It does not execute expert matrices or integrate with model inference, and it does not promote Qwen3 MoE or Mixtral compatibility. See the [Step 3 dispatcher report](docs/architecture_registry/PHASE14_MOE_STEP3_DISPATCHER.md) for layout, validation rules, algorithm, test coverage, and limits.

## Phase 14 Step 4 CPU expert executor

The [FP32 reference executor](docs/architecture_registry/PHASE14_MOE_STEP4_EXECUTOR.md) runs grouped SwiGLU projections and combines outputs in source route order. It accepts caller-supplied matrices. GGUF expert binding and model inference remain unavailable. Final Release suites passed 14/14 CPU and 17/17 CUDA-enabled.

## Archived benchmark evidence

The benchmark charts are regenerated from archived JSON/CSV records by [`generate_phase14_images.py`](docs/architecture_registry/generate_phase14_images.py); the architecture diagram summarizes upstream specifications cited in the audit. Raw records and reports are linked under each benchmark chart. This is dense-model and attention evidence; **none is an MoE benchmark**.

### Matched CPU/CUDA decode comparison

![Five-run CPU and CUDA decode throughput from the archived Qwen2.5-3B test](docs/architecture_registry/images/phase14_decode_baseline.svg)

Qwen2.5-3B-Instruct Q4_K_M, Intel i7-11800H and RTX 3050 Ti, context 512, 64 generated tokens, temperature 0, 16-token warmup, five measured runs per mode. Modes were interleaved. GPU used automatic layer offload; FlashKV was disabled and attention used the CPU fallback. Means are decode tokens/s; bars show mean ± standard deviation.

| Mode | Mean decode tok/s | Median tok/s | Mean TTFT |
|---|---:|---:|---:|
| CPU, 8 threads | 5.608 | 5.527 | 7.736 s |
| CUDA, auto offload | 23.293 | 22.881 | 1.638 s |
| CPU, 12 threads | 5.583 | 5.552 | 7.731 s |

Evidence: [run report](benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/report.md), [five-run results CSV](benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/results.csv), and [run metadata and summary](benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/summary.json). This baseline covers dense inference only.

### Step 11 prompt-prefill comparison

![Progressive prompt-extension throughput for reference and batched prefill](docs/architecture_registry/images/phase14_prefill_baseline.svg)

Qwen2.5-3B-Instruct Q4_K_M, context capacity 8,256, temperature 0. The chart shows the first progressive prompt extension at each context point; later requests replayed the prefix. At 8K, the 64-row batch extension processed 4,141 new tokens at 24.70 tokens/s (167.62 s), versus 4.31 tokens/s (961.56 s) for the historical sequential reference. The 64-row decode mean at 8K was 2.74 tok/s versus 2.90 tok/s for the reference, so the prefill result is not a decode-speed claim. All 60 generated replay streams matched the stored historical hashes. Each context point had one extension measurement, not five independent cold prompts.

Evidence: [Step 11 report and methodology](benchmarks/step11_prefill_report.md), [raw summary CSV](benchmarks/step11_runs/summary.csv), and [raw run records](benchmarks/step11_runs/20261217_073219/rows.json).

### Step 12 speed and output-quality tradeoff

![Archived 8K sparse-attention decode rates with output-identity check](docs/architecture_registry/images/phase14_sparse_quality_tradeoff.svg)

At 8K, sparse attention increased measured decode throughput in this Qwen2.5-3B test, but every sparse setting changed the 12-token forced continuation relative to exact attention. Peak sampled whole-device VRAM was 2,854 MiB for all modes; this run did not show memory savings. Exact attention remains the quality control and sparse selection remains experimental.

Evidence: [Step 12 report](benchmarks/step12_sparse_kv_report.md), [per-length performance CSV](benchmarks/step12_runs/performance.csv), and [quality CSV](benchmarks/step12_runs/quality.csv).

## Architecture differences that shape the MoE design

Qwen3 MoE softmaxes router logits across experts, selects top-K, and has configuration-controlled selected-score normalization. Mixtral selects top-K from full softmax probabilities and renormalizes the selected weights. DeepSeek V2/V3 use their own group/correction/scaling rules and shared-expert branch; their MLA attention and latent KV cache are separate. GPT-OSS selects top four raw router logits and softmaxes the selected values, with separate sparse/local attention and tokenizer requirements. The detailed sources and implementation boundaries are recorded in the [audit](docs/architecture_registry/PHASE14_MOE_AUDIT.md).

## Recommended implementation order

1. Pin one Qwen3-MoE GGUF's metadata and expert tensor layout; add structural fixtures.
2. ✅ Implement architecture-specific FP32 router reference and deterministic top-K tests.
3. ✅ Add stable expert grouping and assignment validation. The standalone CPU expert reference is complete.
4. Resolve the Qwen3 dense numerical-parity gate, then integrate Qwen3-MoE CPU execution behind a static runtime seam.
5. Integrate the standalone bounded CPU expert projection cache into a validated MoE model path.
6. Implement and benchmark grouped CUDA expert execution; compare CPU, CUDA, and independent reference results on the same checkpoint.
7. Add Mixtral as its own policy/tensor adapter only after Qwen3 passes its gates.

DeepSeek MoE should follow a separate MLA phase. GPT-OSS requires additional attention and tokenizer work. Native Qwen3-MoE and Mixtral model inference are still unavailable.

The implementation roadmap lists proposed files, interfaces, math, CPU/CUDA work, memory bounds, correctness tests, and benchmarks for each milestone in [PHASE14_MOE_DESIGN.md](docs/architecture_registry/PHASE14_MOE_DESIGN.md). Acceptance gates and reproducible benchmark requirements are in [PHASE14_MOE_TEST_PLAN.md](docs/architecture_registry/PHASE14_MOE_TEST_PLAN.md).

[Experimental SSD expert streaming, CUDA, FlashKV and token prediction tests](docs/architecture_registry/HYBRID_EXPERTS.md)

"""Write technical and architecture documentation alongside a run."""
import json,sys
from pathlib import Path
D=Path(sys.argv[1]);m=json.loads((D/'manifest.json').read_text(encoding='utf8'))
technical=f"""# BhramaEngine vs llama.cpp — Technical Report

## Provenance

BhramaEngine source revision `{m['git_head']}` has uncommitted changes. The exact working tree status and executable hashes are recorded in manifest.json. The benchmark compiles the native engine implementation into a separate C++20 harness and links the Release CUDA libraries. The harness exercises the modified 1.3 native code. Both production Release configurations were rebuilt.

Official llama.cpp source was obtained from the upstream archive at commit `{m['llama_commit']}`. Its CUDA Release build uses Visual Studio 2022 x64, GGML_CUDA=ON, GGML_NATIVE=ON and CUDA architecture 86. The archive does not contain Git metadata, so the executable's embedded revision can reflect the enclosing repository. The archive commit above identifies the upstream source.

## Machine and model

The manifest contains the captured operating-system, GPU driver and CUDA toolkit reports. The machine has {m['logical_cpus']} logical CPUs and {m['ram_bytes']/(1<<30):.2f} GiB of reported system memory.

Both programs read the same checkpoint `{m['model']}`. Its size is {m['model_bytes']} bytes and SHA-256 is `{m['model_sha256']}`. The model was read only. The Qwen3-30B-A3B Q4_K_M checkpoint contains sparse expert weights. The benchmark does not substitute a different quantization.

## Build and execution

The engine CPU and CUDA configurations are in build/phase14_cpu and build/phase14_cuda. Both use the Release configuration. Build logs are build/comparison-cpu-rebuild.log and build/comparison-cuda-rebuild.log. The native harness is build/comparison-harness/Release/bhrama_comparison.exe. The upstream harness is build/llama-cuda/bin/Release/llama_harness.exe. Their hashes and each invocation are in the manifest and raw records.

The upstream build uses llama-completion and llama-bench from official source. The separate harness uses the upstream public API. Its CPU-oriented case disables GPU layer offload, KV offload and operation offload.

Both harnesses use six threads, a 256-token context, the same raw prompt and greedy decoding up to {m["output_tokens"]} tokens. The prompt is not wrapped in a chat template. No repetition penalty is applied. Actual token counts and generated IDs are recorded. Bhrama uses full FlashWeight mode, 512 MiB host weight cache, 8 MiB staging, exact FlashKV with 512 MiB host budget and 256 MiB device budget when GPU weights are enabled. KV prediction is enabled for GPU runs. CPU mode uses zero GPU weight and KV budget. Multi-token depth is one.

The maximum practical GPU configuration requests a 3072 MiB Bhrama weight budget. llama.cpp offloads model tensors while keeping expert tensors in the first 42 layers on CPU. The constrained case requests 2048 MiB for Bhrama and keeps expert tensors in the first 45 layers on CPU for llama.cpp. These are approximate placements, with actual model-buffer and cache values reported separately. The CPU case disables weight GPU offload in both harnesses. Device-wide VRAM also includes compute, KV and other applications.

## Method

The runner uses the {m.get("preset","full")} preset and seed 14012, {m['warmups']} warm-up pairs and {m['pairs']} measured pairs per configuration. Each pair randomizes engine order. Each run starts a fresh process and a fresh private KV directory. Warm-ups are excluded from summary statistics. The operating-system file cache is not flushed. Full runs hash the entire checkpoint. Quick runs may reuse a verified hash when path, size and modification time match. Filesystem cache state evolves during the experiment.

The quick preset uses a shorter prompt and eight output tokens. It is suitable for diagnostics and cannot replace the full workload or its ten measured pairs.

Prefill begins after model loading and context setup. Bhrama uses eight-token Qwen3 MoE prompt tiles with causal attention. llama.cpp uses a batch up to 256. Prefill ends before selection and TTFT includes selection. Decode throughput counts the subsequent token intervals. End-to-end wall time includes process startup, loading, inference, diagnostics and teardown. Bhrama's diagnostic counters add overhead and the harness is not byte-identical to the production executable.

The runner samples process working set, private bytes, system memory and GPU telemetry approximately every 0.25 seconds. GPU metrics are device-wide. Windows physical disk counters are device-wide where available. Process read bytes and Bhrama logical weight bytes are separate from physical device traffic. The run does not fix GPU power or flush caches. Sampled peaks can miss short spikes.

## Interpretation

Bhrama's reported GPU weight cache high-water mark excludes scratch and other allocations. llama.cpp's CUDA model buffer size includes GPU-resident tensors and is not a cache high-water mark. CPU-mapped buffers are not equivalent to private committed RAM. Bhrama reports file-read and transfer timings, but the upstream harness does not expose equivalent per-expert or weight transfer counters. Missing values remain unavailable.

The raw records retain errors and timings. Statistics use valid measured runs only. Paired ratios use matching pair numbers and the reported confidence interval uses a seeded bootstrap of the median when at least ten pairs exist. The interval describes this workload and machine.
"""
architecture="""# BhramaEngine vs llama.cpp — Architecture Comparison

## Execution paths

| Area | BhramaEngine | llama.cpp |
|---|---|---|
| Weight loading | GGUF metadata and bounded projection reads through WeightStream in the tested hybrid path. | GGUF loader assigns tensors to backend buffers, with CPU mapping available. |
| CPU execution | Native C++ decoder and quantized CPU kernels with a persistent worker pool. | GGML CPU backend and native-optimized kernels. |
| CUDA execution | Quantized projection kernels and a weight copy pipeline, with FlashKV attention when enabled. | GGML CUDA backend executes operations assigned by its scheduler. |
| GPU residency | Budgeted projection cache with admission, eviction and tiled fallback. | Tensor placement at load time, including explicit CPU expert overrides in this experiment. |
| MoE | Native router selects experts and the hybrid path loads selected projections. | Qwen3 MoE graph uses build_moe_ffn and expert tensors. |
| SSD | WeightStream reads logical file ranges as needed. OS caching affects physical traffic. | This experiment uses mapped CPU weights. It does not configure a comparable predictive weight-streaming cache. |
| KV cache | FlashKV block storage with exact selection and optional prediction. | Backend KV buffers managed by llama context. |
| Allocation | Explicit weight, staging and KV budgets with separate device allocations. | GGML model, compute and KV buffers managed by backend allocation. |
| Synchronization | Worker events, copy pipeline fences and result dependencies. | Backend scheduler and explicit synchronization in the harness at token boundaries. |
| Scheduling | Single-token native forward passes, including prompt processing. | Prompt batching followed by single-token decode in the harness. |

## Source references

BhramaEngine paths include core/native/decoder.hpp, core/native/hybrid.hpp, core/weights/weight_stream.hpp and storage/bhrama_flash_kv/flash_kv.hpp. The native CLI and configuration are in core/native/cli.hpp. The upstream paths at the pinned commit include src/models/qwen3moe.cpp, src/llama-model.cpp, src/llama-context.cpp and ggml/src/ggml-cuda. The harnesses are in benchmarks/llamacpp_comparison.

## Practical observations and verification

1. The checkpoint exceeds GPU memory. Check the logged model buffers and device-wide VRAM before increasing offload.
2. Expert selection changes which weights are needed. Compare expert hit rates across diverse prompts.
3. A small host cache can miss repeatedly. Increase it in a separate controlled run and compare read bytes.
4. A larger GPU cache leaves less room for KV. Test both at the intended context length.
5. Logical reads can be served by Windows memory. Compare device counters before claiming SSD traffic.
6. The same file can have different cache states. Alternate engine order and record warm-up runs.
7. Bhrama's GPU cache can evict projections. Track evictions alongside token latency.
8. Fixed placement avoids repeated weight uploads for resident tensors. Compare load time and steady-state decode separately.
9. CPU-mapped weights use working set and file cache. Examine private bytes and system memory together.
10. Pinned staging helps transfers but consumes nonpageable memory. Measure transfer time and pinned allocations.
11. More parallel I/O can compete with compute. Compare queue wait and CPU utilization under realistic load.
12. The copy pipeline can overlap work only when dependencies permit. Inspect overlap and weight-gap counters.
13. Averages can hide stalls. Compare token P95 and per-read P95.
14. Prompt batching changes prefill behavior. Compare prefill and decode independently.
15. Different tokenization changes the amount of work. Inspect actual input counts and output IDs.
16. Greedy decoding can diverge after small numerical differences. Inspect first divergence and decoded text.
17. Temperature changes can affect GPU clocks. Record power and temperature with each run.
18. A desktop can consume VRAM during the run. Check device-wide telemetry and repeat under normal desktop use.
19. Separate processes include loading costs. Use wall time for startup experience and decode time for steady-state speed.
20. Exact KV memory grows with context. Repeat at longer contexts before extrapolating this short test.
21. Instrumentation has a cost. Compare a future minimally instrumented run before attributing the entire gap to kernels.
22. Ten pairs give limited confidence. Repeat with additional prompts and sessions before generalizing.
"""
(D/'BhramaEngine_vs_llama_cpp_Technical_Report.md').write_text(technical,encoding='utf8')
(D/'BhramaEngine_vs_llama_cpp_Architecture_Comparison.md').write_text(architecture,encoding='utf8')

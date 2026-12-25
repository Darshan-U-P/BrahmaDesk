# BhramaEngine vs llama.cpp — Technical Report

## Provenance

BhramaEngine source revision `51f2bf5eab6d0ee7c6ba035a77150b3b3b053924` has uncommitted changes. The exact working tree status and executable hashes are recorded in manifest.json. The benchmark compiles the native engine implementation into a separate C++20 harness and links the Release CUDA libraries. The harness exercises the modified 1.3 native code. Both production Release configurations were rebuilt.

Official llama.cpp source was obtained from the upstream archive at commit `868803eb50d0c014f8c68a6ab94a877e90920416`. Its CUDA Release build uses Visual Studio 2022 x64, GGML_CUDA=ON, GGML_NATIVE=ON and CUDA architecture 86. The archive does not contain Git metadata, so the executable's embedded revision can reflect the enclosing repository. The archive commit above identifies the upstream source.

## Machine and model

The manifest contains the captured operating-system, GPU driver and CUDA toolkit reports. The machine has 16 logical CPUs and 31.74 GiB of reported system memory.

Both programs read the same checkpoint `D:\model\Qwen_Qwen3-30B-A3B-Q4_K_M.gguf`. Its size is 18632184480 bytes and SHA-256 is `a015794bfb1d69cb03dbb86b185fb2b9b339f757df5f8f9dd9ebdab8f6ed5d32`. The model was read only. The Qwen3-30B-A3B Q4_K_M checkpoint contains sparse expert weights. The benchmark does not substitute a different quantization.

## Build and execution

The engine CPU and CUDA configurations are in build/phase14_cpu and build/phase14_cuda. Both use the Release configuration. Build logs are build/comparison-cpu-rebuild.log and build/comparison-cuda-rebuild.log. The native harness is build/comparison-harness/Release/bhrama_comparison.exe. The upstream harness is build/llama-cuda/bin/Release/llama_harness.exe. Their hashes and each invocation are in the manifest and raw records.

The upstream build uses llama-completion and llama-bench from official source. The separate harness uses the upstream public API. Its CPU-oriented case disables GPU layer offload, KV offload and operation offload.

Both harnesses use six threads, a 256-token context, the same raw prompt and greedy decoding up to 8 tokens. The prompt is not wrapped in a chat template. No repetition penalty is applied. Actual token counts and generated IDs are recorded. Bhrama uses full FlashWeight mode, 512 MiB host weight cache, 8 MiB staging, exact FlashKV with 512 MiB host budget and 256 MiB device budget when GPU weights are enabled. KV prediction is enabled for GPU runs. CPU mode uses zero GPU weight and KV budget. Multi-token depth is one.

The maximum practical GPU configuration requests a 3072 MiB Bhrama weight budget. llama.cpp offloads model tensors while keeping expert tensors in the first 42 layers on CPU. The constrained case requests 2048 MiB for Bhrama and keeps expert tensors in the first 45 layers on CPU for llama.cpp. These are approximate placements, with actual model-buffer and cache values reported separately. The CPU case disables weight GPU offload in both harnesses. Device-wide VRAM also includes compute, KV and other applications.

## Method

The runner uses the quick preset and seed 14012, 1 warm-up pairs and 3 measured pairs per configuration. Each pair randomizes engine order. Each run starts a fresh process and a fresh private KV directory. Warm-ups are excluded from summary statistics. The operating-system file cache is not flushed. Full runs hash the entire checkpoint. Quick runs may reuse a verified hash when path, size and modification time match. Filesystem cache state evolves during the experiment.

The quick preset uses a shorter prompt and eight output tokens. It is suitable for diagnostics and cannot replace the full workload or its ten measured pairs.

Prefill begins after model loading and context setup. Bhrama uses eight-token Qwen3 MoE prompt tiles with causal attention. llama.cpp uses a batch up to 256. Prefill ends before selection and TTFT includes selection. Decode throughput counts the subsequent token intervals. End-to-end wall time includes process startup, loading, inference, diagnostics and teardown. Bhrama's diagnostic counters add overhead and the harness is not byte-identical to the production executable.

The runner samples process working set, private bytes, system memory and GPU telemetry approximately every 0.25 seconds. GPU metrics are device-wide. Windows physical disk counters are device-wide where available. Process read bytes and Bhrama logical weight bytes are separate from physical device traffic. The run does not fix GPU power or flush caches. Sampled peaks can miss short spikes.

## Interpretation

Bhrama's reported GPU weight cache high-water mark excludes scratch and other allocations. llama.cpp's CUDA model buffer size includes GPU-resident tensors and is not a cache high-water mark. CPU-mapped buffers are not equivalent to private committed RAM. Bhrama reports file-read and transfer timings, but the upstream harness does not expose equivalent per-expert or weight transfer counters. Missing values remain unavailable.

The raw records retain errors and timings. Statistics use valid measured runs only. Paired ratios use matching pair numbers and the reported confidence interval uses a seeded bootstrap of the median when at least ten pairs exist. The interval describes this workload and machine.

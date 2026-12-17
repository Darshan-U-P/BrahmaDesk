# BhramaEngine model support report

Phase 14 Step 4 | 17 December 2026 | Native CPU and optional CUDA

## Supported for text generation

| Family | Registry status | Real checkpoint evidence |
|---|---|---|
| Qwen2 dense | NativeValidated | Shares the Qwen2 loader. No separate original Qwen2 checkpoint test found. |
| Qwen2.5 dense | NativeValidated | 0.5B and 3B Instruct checkpoints below |

Only single-file GGUF v2/v3 with compatible metadata, separate standard Q/K/V projections, dense SwiGLU layers and supported tensor encodings can run. Split files, sliding windows and scaled RoPE are excluded. Chat template support is limited. A matching name or quantization preset alone cannot establish compatibility. Derivatives such as DeepSeek-R1-Distill-Qwen have no independent validation here.

## Blocked models

Dense Qwen3 is NativePartial. Earlier greedy generation differed from the reference. All remaining entries below are Unsupported. Both statuses block generation and server startup.

| Model family | Reason |
|---|---|
| Qwen2 MoE, Qwen3 MoE, Mixtral | Standalone CPU MoE components are available. The loader and inference loop lack integrated expert execution and checkpoint validation. |
| DeepSeek V2/V3 and full R1 | Missing multi-head latent attention, latent KV storage and integrated experts |
| GPT-OSS | Missing specialized attention and MoE execution |
| Llama | Tensor loading and tokenizer behavior have not been validated |
| Mistral | Missing native tensor mapping and sliding-window attention |
| Gemma | Missing tensor mapping and normalization |
| Gemma 2 | Missing alternating local/global attention and tensor mapping |
| Gemma 3 | Missing native model path and vision tower |
| Phi-3/4 and unregistered architectures | No validated architecture entry |
| Mamba and Mamba-2 | Missing state-space kernels and recurrent state management |
| RWKV | Missing time-mix, channel-mix and recurrent state |
| BERT and dedicated embedding or reranking models | Missing bidirectional encoder or task heads |
| T5 | Missing encoder-decoder execution and cross-attention |
| LLaVA, Qwen2-VL, Qwen3-VL | Missing vision encoding and visual token integration |
| Image, video, speech recognition and speech synthesis models | Only text generation is implemented |

No external runtime fallback exists. The executable cannot directly load Safetensors, PyTorch, ONNX, TensorRT or EXL2 checkpoints.

## Real LLM test records

| File | Evidence | Outcome |
|---|---|---|
| Qwen2.5-0.5B-Instruct-Q4_K_M.gguf | Migration smoke test | CPU and CUDA-enabled runs returned the same eight-token continuation. Isolated CPU generation also passed. |
| Qwen2.5-3B-Instruct-Q4_K_M.gguf | Earlier CPU/CUDA benchmarks and Step 12 exact-attention checks | Successful historical inference. No migration retest recorded. |
| Qwen3-0.6B-Q4_K_M.gguf | Phase 13 CPU greedy comparison and migration rejection test | Earlier output differed from reference. Current executable correctly refused generation. |

This report reviews existing records. No fresh inference benchmark was run. Synthetic router, dispatcher and expert tests do not count as real MoE checkpoint tests.

## Evidence and local inspection

See the [registry](../../core/architecture/architecture_registry.cpp), [migration audit](NATIVE_ONLY_AUDIT.md), [CPU executor report](PHASE14_MOE_STEP4_EXECUTOR.md), [Step 11 runs](../../benchmarks/step11_runs) and [Step 12 runs](../../benchmarks/step12_runs).

From the engine directory run:

    .\BhramaEngine.exe --inspect-model D:\model\Qwen2.5-0.5B-Instruct-Q4_K_M.gguf

Check the reported route. NONE blocks inference even when inspection succeeds.

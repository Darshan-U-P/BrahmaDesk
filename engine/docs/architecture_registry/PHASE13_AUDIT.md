# Phase 13 current architecture audit

Repository root is the engine working directory. The tree had no existing docs/ directory. At audit time the worktree already contained uncommitted Step 10–12 inference, attention, compatibility, benchmark and test changes. Those are pre-existing project work. This audit records the state before Phase 13 implementation.

## Entry points and model loading

BhramaEngine.cpp contains the Windows CLI and HTTP server in one executable. The main function parses -m/--model, --runtime, --task, backend, context, threading, prefill, FlashKV and selection settings. TransformerEngine::load maps or reads GGUF through GGUFFile, initializes the tokenizer, reads architecture-prefixed metadata, binds named tensors, validates current dense tensor shapes, prepares CPU caches, and uploads supported layers to CUDA. generate encodes the chat-template prompt, finds cached prefixes, calls prefill, then repeatedly calls the shared single-token forward path and sampler.

The GGUF metadata parser has a single key/value map and a GGUFFile::meta(key) accessor. Tensor descriptors live in a name-indexed map. A tensor descriptor carries rank, up to four dimensions, type, offset and a pointer into the mapped or loaded file. The CPU and CUDA dequantization code share the GGMLType enumeration. The native path currently understands formats 0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 15, 30 and 39. CUDA support is independently reported by bhrama_cuda::supports_ggml_type.

## Detection and native capability

Architecture detection is embedded in TransformerEngine::load. It reads general.architecture once into ModelConfig::arch and compares the raw value to exactly qwen2 or qwen3. There is no architecture enum, canonicalization, alias table, descriptor, immutable registry, architecture family, detection result, operator registry, or compatibility report API. Original spelling remains in cfg.arch and startup logging.

The architecture string also affects RoPE layout and HTTP chat formatting. That creates separate scattered architecture checks from model-loader eligibility. Other parsing and execution requirements are hardwired around separate Q/K/V projections, RMSNorm, standard GQA, RoPE, dense SwiGLU, the standard KV cache and final vocabulary projection. Adding a name to the eligibility check would therefore claim an execution route that does not exist.

The loader currently accepts only dense Qwen2/Qwen3 GGUFs. It rejects shard count above one, sliding-window metadata and any RoPE scaling metadata through the compatibility fallback. It checks tensor row types, data bounds, a set of core tensors and dimensions. The requirements and validation code are in the same loader. Validation is not independently queryable and it stops at the first failure. Its dense tensor shape rules assume the same naming and layout for both native architectures. The validator does not model experts, MLA, recurrent state, encoders, cross-attention or multimodal components.

## CPU, CUDA and inference components

CPU operations include row dequantization and dot products for the listed quant formats, norms, RoPE, standard causal attention, FFN and sampling. CUDA exposes GEMV/GEMM-like row projections, activation and normalization kernels, RoPE, standard CUDA attention, KV transfers and FlashKV integration. It has no general operator capability catalog that maps these kernels to semantic architecture requirements, and the current loader only asks CUDA whether individual weight types can be uploaded.

The validated native transformer is a shared dense code path with Qwen-specific RoPE selection and Qwen chat formatting. Qwen2/3 metadata can reach it when the loader's dense tensor assumptions hold. Phase 12 sparse attention is an opt-in native CUDA feature with exact attention as default. CPU and partial-placement attention stay exact. FlashKV, prefetch and native prompt batching integrate into this same native runtime.

The tokenizer is embedded in the engine and reads GGUF tokens, scores, merges and special token IDs. It identifies only the GPT-2 BPE case with a boolean. The HTTP prompt builder uses ChatML for Qwen2/Qwen3 and a generic role-tag format for other native architecture strings. It does not interpret arbitrary GGUF chat templates or Transformers processor chat templates.

## Native versus provider dispatch

The CLI's --runtime defaults to auto. Native loading is attempted for automatic GGUF text generation. A needs_compat boolean carries a reason when the architecture is unsupported, sharded, uses sliding attention or RoPE scaling, or contains an unsupported native weight type. On that outcome, automatic mode starts the Python launcher with the llama route. The Python runner delegates GGUF inference to an external llama.cpp executable. Other model formats, non-generation tasks and explicit non-native runtime choices are sent to the Python runner, which can select llama.cpp, Transformers, Diffusers, ONNX Runtime, TensorRT or ExLlamaV2 paths.

Explicit --runtime native avoids this fallback. Native-only tasks are limited to text generation. Native loading failure reports a string error. Automatic fallback depends on one boolean, rather than a structured plan and compatibility result. A missing provider runtime fails in the launcher. Existing provider routes are functional and must remain distinct in diagnostics.

Provider dependencies and launch behavior live in backends/compat/run.py and backends/compat/launch.hpp. This is a process handoff, not a shared in-process runtime API. Llama.cpp runs as a separate CLI or server process. Transformers and other Python routes are executed through the separately installed Python environment. The selected provider owns its tokenizer or processor, model execution, generation and result decoding. Those operations are not implemented by native BhramaEngine on provider routes.

## Implemented architecture features and evidence

| GGUF architecture or family | Current native path | Current provider path | Evidence before Phase 13 |
|---|---|---|---|
| Qwen2/Qwen2.5 dense | Shared dense C++/CUDA runtime, subject to loader restrictions | llama.cpp available | Qwen2.5-3B real checkpoint benchmarks are archived. Synthetic two-layer Qwen3 GGUF matched a tiny Transformers reference on CPU and CUDA. |
| Qwen3 dense | Shared dense C++/CUDA runtime for matching tensor layouts | llama.cpp, Transformers | Tiny Qwen3 GGUF numerical test. No downloaded Qwen3 production checkpoint validated. |
| Qwen3 MoE | None | llama.cpp, Transformers | Tiny Transformers route test only. |
| Gemma 2/3 | None | llama.cpp, Transformers | Tiny Transformers route test only. |
| Mixtral | None | llama.cpp, Transformers | Tiny Transformers route test only. |
| DeepSeek V2/V3 | None, including MLA | llama.cpp, Transformers | Tiny Transformers route test only. |
| GPT-OSS | None | Transformers, GGUF through llama.cpp where supported | Tiny Transformers route test only. |
| Mamba/Mamba-2, RWKV | None | Transformers | Tiny Transformers route test only. |
| BERT/T5 | None | Transformers | Tiny embedding, ranking and sequence-to-sequence tests. |
| LLaVA and speech models | None | Transformers or llama.cpp/GGUF variants where supported | Tiny LLaVA, Whisper and VITS provider tests. |
| Image/video diffusion | None | Diffusers | Small randomly initialized provider pipeline tests. |

Those provider tests prove that the adapter invoked the installed provider on toy checkpoints. They do not establish real-model, native, production-quality or device-capacity support for those families. The previous compatibility report's family names must not be used as native capability evidence.

## Gaps and compatibility risks

1. Raw string checks are duplicated across loader eligibility, RoPE and HTTP formatting. Alias strings are neither normalized nor recorded as detection warnings.
2. Unknown strings, missing metadata, conflicting metadata and unsupported layouts do not share a structured result.
3. The registry status is not currently represented. needs_compat cannot distinguish provider-only from unsupported, or metadata validity from execution capability.
4. Core metadata parsing uses defaults in several places. The loader checks some final dimensions but does not preserve a complete list of defaulted and missing fields.
5. Tensor validation covers the existing dense projection layout. It does not validate expert, MLA, recurrent, encoder/decoder or multimodal tensor groups.
6. CUDA weight-format availability is a low-level helper, not evidence that a complete architecture graph can execute on CUDA.
7. Automatic dispatch has a string failure reason plus one boolean. It does not produce one report listing detection, metadata, tensor, backend, missing operators, provider availability and route.
8. The compatibility manifest and logs do not currently exist as authoritative registry outputs.
9. The launcher is process-based and model loading APIs are not shared. Avoid making registry descriptors claim process providers are native implementations.
10. Existing native regressions require real-checkpoint Qwen2/Qwen3 evidence. The current real model is under the user's C: profile and must not be used for this phase. A Qwen2.5 regression model, if needed, must be downloaded directly to D:\model.
11. The many earlier uncommitted changes mean Phase 13 review and build results must be recorded separately. Do not reset, overwrite or reinterpret the frozen Steps 11/12 results.

## Extension direction

Keep one authoritative static descriptor registry and one operator catalog. Detection should preserve the input architecture string and resolve it without invoking a provider. Separate metadata and tensor diagnostics from route planning. Express architecture execution requirements and backend/operator state as evidence. A route is native only when a complete registered runtime implementation, required tensor layout and backend path are all available. Provider-only routing should name the provider and its process boundary. Unknown identifiers must remain unknown.

Treat NativeValidated as an explicit evidence state, not a synonym for a registered name. For this phase, the proven native baseline is the existing dense Qwen2/Qwen3 path, while provider-only architecture entries remain provider-only. Real-checkpoint validation is needed before widening that status. Preserve existing native forward code and provider binaries. Add the registry in increments, first establishing detection and reports, then validation and dispatch, with CPU-only builds remaining valid.


> Historical audit of the pre-migration runtime. See [native-only routing](NATIVE_ONLY_AUDIT.md) for the current policy.

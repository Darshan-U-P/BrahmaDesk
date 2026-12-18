# Native model compatibility

This table describes the default loader and HTTP server. The [experimental CPU CLI](docs/architecture_registry/NATIVE_CPU_PREVIEW.md) has a separate evidence table for additional models and SmolVLM image input.

BhramaEngine reads single-file GGUF v2/v3. Both automatic and explicit native selection use the same checks. External runtime delegation is disabled.

| Status | Architecture | Execution |
|---|---|---|
| NativeValidated | Dense Qwen2 and Qwen2.5 | Allowed after model checks |
| NativePartial | Dense Qwen3 | Rejected until real-checkpoint numerical parity is established |
| Unsupported | Qwen MoE, Mixtral, DeepSeek, GPT-OSS, Llama, Mistral, Gemma, encoders, recurrent and multimodal families, unknown IDs | Rejected |

The detector resolves aliases and reports missing or conflicting identifiers. The planner checks required metadata, head dimensions, dense layer shapes and all required CPU operators. Sliding windows, scaled RoPE and split files are unavailable. Inspection reports structural eligibility. Loading also checks payload ranges, quantization support and alignment. A quantization preset can include several tensor types. Every tensor must pass.

The registry [schema 2 manifest](docs/architecture_registry/compatibility.json) lists each architecture and its limitations. CUDA entries describe compiled operations. Actual placement depends on the GPU and memory budget. Inspect a file with a Release executable using the commands below.

```powershell
.\BhramaEngine.exe --inspect-model D:\model\Qwen2.5-0.5B-Instruct-Q4_K_M.gguf
.\BhramaEngine.exe --dump-compatibility-json
```

Inspection can succeed while reporting NONE. Generation or server startup then exits with an error. Only text generation is implemented. [Build and server instructions](Readme.md) cover CPU and CUDA.

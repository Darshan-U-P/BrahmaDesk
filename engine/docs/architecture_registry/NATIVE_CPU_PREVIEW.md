# Native CPU preview

BhramaEngine has a second, opt-in C++20 generation path for testing additional GGUF families. Use `--experimental-cpu` as the first argument. It runs inside the engine executable using its GGUF reader, CPU workers, quantization kernels and tokenizer. No external model runner is involved.

## Try it on Windows

From the engine directory after a Release build, use these PowerShell examples. Paths assume you already have the corresponding files.

```powershell
$exe = '.\build\phase14_cpu\Release\BhramaEngine.exe'
& $exe --experimental-cpu -m 'D:\model\Llama-3.2-1B-Instruct-Q4_K_M.gguf' -p 'The capital of France is' -n 12
& $exe --experimental-cpu -m 'D:\model\SmolVLM-256M-Instruct-Q8_0.gguf' --mmproj 'D:\model\mmproj-SmolVLM-256M-Instruct-f16.gguf' --image 'D:\photos\example.jpg' -p 'Describe this image.' -n 32
```

The [SmolVLM checkpoint and projector](https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF) are a pair. The Windows image path uses WIC to decode one image up to 64 megapixels. It resizes to one 512 × 512 RGB view. The native SigLIP encoder, pixel shuffle and Idefics3 projection produce 64 input embeddings. This gives a text answer to an image. There is no image generation, multi-image input, tiling or general support for arbitrary projectors.

## Evidence

| Tested GGUF | Smoke test observed |
| --- | --- |
| Llama 2 7B Chat Q2_K and Llama 3.2 1B Instruct Q4_K_M | Both continued the France prompt with Paris |
| Mistral 7B Instruct v0.3 Q2_K | Returned Paris using the GGUF llama layout |
| Gemma 2 2B IT Q4_K_M and Gemma 3 270M IT Q8_0 | Both included Paris in their first five generated tokens |
| Phi-3.5 Mini Instruct and Phi-4 Mini Instruct Q4_K_M | Both produced Paris using the phi3 layout |
| Mamba 130M HF Q8_0 | Continued “Once upon a time” with “, there was a man named” |
| SmolVLM 256M Instruct Q8_0 with F16 projector | Same question elicited the correct color for separate red and blue inputs |

These short checks establish loading and generation for specific files. They do not establish checkpoint-wide numerical parity, long-context quality or vendor chat-template fidelity.

### Synthetic tests only

| Family | Operations exercised with generated GGUF tensors |
| --- | --- |
| Qwen3 MoE and Mixtral | Router, stable top-K, dispatch, selected expert reads, weighted residual, split Mixtral projections |
| GPT-OSS | Attention sink, router bias, expert biases, capped gated activation |
| DeepSeek2 layout used by V2/V3/R1 variants | Low-rank expansion, grouped sigmoid routing with correction bias, shared expert |

Full checkpoints for these families have **not** been verified. The DeepSeek path expands the latent into ordinary KV heads and can use substantial memory. Checkpoint variants with different namespaces, routing, packing, positional scaling or tensor names may fail or produce incorrect output. Mamba-2, hybrid state-space architectures and other vision families remain outside this preview.

## Boundaries

- Greedy completion only. Text prompts use the built-in tokenizer without family chat templates. Supply exact token IDs with `--token-ids 1,2,3` instead of a text prompt to bypass tokenization. `--trace-logits` prints first-step scores to stderr.
- Context is capped at the lower of 8,192 and the model limit. Short LongRoPE factors are restricted to the original context. Sliding attention still retains prior KV rows in memory.
- For standard numbered split GGUF, open the first shard. All parts must be present locally. They are mapped individually on Windows. The split test uses synthetic weights.
- Only the single-file Qwen3 MoE and Mixtral separate expert projections use the explicit streamed expert reader. Other weights use ordinary GGUF access. No bounded total RAM guarantee.
- The registry, server and desktop retain their existing production checks. This preview uses CPU even in a CUDA-enabled build and has no FlashKV integration. It does not change the installed app.

## Repeat the tests

The C++ packed-dot test compares Q2_K and Q3_K with the original kernels. The optional Python and NumPy test compares ten small fixtures with independent FP64 calculations. Two-token fixtures deliberately simplify attention, so they do not verify full positional behavior. Configure the optional image test with the local weights directory. Tests do not download models.

```powershell
$py = python -c "import sys; print(sys.executable)"
cmake -S . -B build/phase14_cpu -DCMAKE_CUDA_COMPILER=NOTFOUND "-DPython3_EXECUTABLE=$py" -DBHRAMA_SMOLVLM_DIR=D:/model
cmake --build build/phase14_cpu --config Release
ctest --test-dir build/phase14_cpu -C Release --output-on-failure
```

Local Release runs with these tests enabled passed 18/18 CPU-only and 21/21 CUDA-enabled. Maximum absolute difference on the ten synthetic first-step logit comparisons was below 2.2 × 10⁻⁷. The image test also checks that malformed input fails.

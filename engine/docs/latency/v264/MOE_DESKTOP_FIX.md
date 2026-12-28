# MoE placement recovery in Brahma Desk

## Failure and correction

The v1.0.17 app launched a new model server during placement changes. The health endpoint responded, then a real completion failed. The adapter replaced the native HTTP 500 body with a generic legacy server error.

The failure depended on a previously written BCA1 file. This file stores normalization, attention bias and RoPE data. It does not contain MoE router tensors. On a cache hit, build_and_sync_caches returned before constructing the router matrix, optional bias and shared expert gate. The CUDA path had no layer 0 router and the CPU fixture reported an empty routing weight span. Reducing the GPU layer count also failed. The amount of free VRAM affected placement independently.

The engine now reconstructs these tensors directly from the validated GGUF before either cache path. Existing BCA1 files work without deletion. The allocator counts router weights and reserves space for routing scratch before admitting more layers. The smoke check keeps the selected settings and rolls back if generation fails. It has a 115-second generation timeout, separate from model verification and startup. Loopback traffic bypasses system proxies. Server errors preserve the HTTP status and bounded native error message. Streaming errors are detected even after partial output.

## Actual model check

Windows 11, i7-11800H, 32 GB RAM, RTX 3050 Ti Laptop 4 GB. Qwen3-30B-A3B Q4_K_M at 2,048 context, 15 threads, greedy 12-token limit, same saved disk cache. The native inspection selected Qwen3 MoE. The backend activated the two modes consecutively using a private registry and a copy of the earlier cache.

| Mode | Before | After | GPU layers | Activation time |
|---|---|---|---:|---:|
| CPU + RAM + SSD + GPU | Fresh cache completed | Warm hit, READY. | 0/48 | 57.5 s |
| CPU + RAM + GPU | Warm hit, HTTP 500, missing router at layer 0 | Warm hit, READY. | 20/48 | 71.8 s |

Both corrected runs emitted [45578, 13]. The times include startup, verification and generation. These are functional checks under GPU pressure, not a throughput comparison. Full GPU execution was not validated. The model library now reports the server's layer count alongside the selected placement. A zero count means no transformer layers offloaded. Older engines may omit counts.

## Model library and tools

The MoE filter includes compatible local Qwen2 and Qwen3 MoE files identified by native inspection, including renamed GGUFs. The five new single-file options are Qwen3-30B-A3B Q3_K_M and Q4_K_M, Instruct-2507 Q4_K_M, Thinking-2507 Q4_K_M and Coder-30B-A3B-Instruct Q4_K_M. File metadata, sizes and LFS digests were checked. Only the existing local Q4_K_M was used for inference. No model weights were downloaded. Reasoning and Code are discovery labels. They do not validate specialized templates or tool use.

SmolVLM and its projector handle photos separately. Stable Diffusion handles image creation. Chat → Tools → Make a GIF converts 2–24 supplied PNG, JPEG or WebP frames locally. This is an encoder, not a generative video model. No native vision or image-generation capability is claimed for the Qwen3 MoE text checkpoints.

## Validation

- Cold and warm Q8_0 fixture with byte-identical logits and tokens. CPU used zero GPU layers, CUDA used one. The same warm fixture failed before the fix.
- 23/23 CPU and 28/28 CUDA CTests passed.
- 105 backend checks passed. Three optional semantic tests needed unavailable MiniLM files.
- TypeScript, Vite, update shutdown and Playwright model filter checks passed. The GIF test decoded the exported animation and checked its second frame.
- The local unsigned preview retains the app's existing version number. No installer, tag, update feed or published release was changed.

The earlier [desktop performance study](REPORT.md) used a different build and available VRAM.

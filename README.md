<div align="center">

<img src="https://raw.githubusercontent.com/Darshan-U-P/BrahmaDesk/v1.0.14/desktop/src/assets/lotus-3d.webp" width="112" alt="Animated Brahma Desk lotus">

# Brahma Desk

**Chat with a local AI model, ask questions about files, and keep separate workspaces on your Windows PC.**

[![Download Windows x64](https://img.shields.io/badge/Download-Windows_x64-6959cc?style=for-the-badge)](https://github.com/Darshan-U-P/BrahmaDesk/releases/download/v1.0.14/BrahmaDesk-Setup-1.0.14-Early-Access.exe)
[![Early Access](https://img.shields.io/badge/Early_Access-v1.0.14-205a66?style=for-the-badge)](https://github.com/Darshan-U-P/BrahmaDesk/releases/tag/v1.0.14)

[Quick start](#quick-start) · [Working with files](#working-with-files) · [Engine benchmarks](#engine-benchmarks) · [Build from source](#build-from-source)

</div>

![Brahma Desk v1.0.11 opening screen with the profile switcher, Memory, Model Setup and the + tools menu](docs/readme/chat.png)

## Quick start

1. **Install Brahma Desk.** Download the [Windows x64 installer](https://github.com/Darshan-U-P/BrahmaDesk/releases/download/v1.0.14/BrahmaDesk-Setup-1.0.14-Early-Access.exe) and choose an installation folder. The Early Access installer is unsigned. [SHA-256 checksums](https://github.com/Darshan-U-P/BrahmaDesk/releases/download/v1.0.14/SHA256SUMS.txt) are available for verification.
2. **Open Model Setup.** Choose a folder for model files. Select a compatible local GGUF or download a model from the catalog. The installer includes the native engine. Model weights are separate.
3. **Start a chat.** Try **Qwen2.5 3B Instruct** for everyday questions or **Qwen2.5 0.5B** for a smaller download. Leave inference placement on **Automatic** for your first run, then validate the model and open **Chat**.

Already installed? Open **Update Center → Check for updates**. You choose when to download and install.

## Working with files

**Create a photo** via **＋ → Create image**. Install Stable Diffusion 1.5 (2.13 GB) from **Model Setup → Image** first. The separate local CPU runtime produces 512 × 512 PNGs. Generation can take several minutes.

**Ask about a photo** via **＋ → Ask about a photo**. Install both SmolVLM 256M and its vision projector. [See the image and model guide](docs/RELEASE_1.0.11.md).

Click **＋ → Attach file** beside the model picker or drop a document into the composer. Attach one file up to **5 MB**. Use **Replace** to switch documents or **×** to remove it.

| Attach | Try asking |
| --- | --- |
| Text-based PDF, DOCX, TXT or Markdown | “List the deadlines and quote the line that supports each one.” |
| CSV, JSON or log file | “Find the first error and explain what happened immediately before it.” |
| Python, JavaScript, TypeScript or C++ | “Trace the input through this function and suggest two edge cases to test.” |

Scanned PDFs need a text layer. For long documents, verify important details against the original because model context is limited.

### Profiles and memory

- **Keep work separate.** Switch profiles to keep conversations and saved memories organized by person or project.
- **Reuse context.** Type “Remember that I prefer examples in Python” or add a note in **Memory**. Review saved notes, chat memories, summaries and imported files there.
- **Choose what stays available.** Attaching a document to chat does not automatically add it to the Memory file library. Import it under **Memory → Files** for later retrieval.

Inference runs on your PC. Chat history and profile data are stored locally in SQLite. Model downloads connect to Hugging Face and update checks contact GitHub.

## Engine benchmarks

**BhramaEngine** runs the model locally. In a short-prompt test, CUDA with CPU attention generated **26.43 tokens/s** versus **6.24 tokens/s** on CPU alone. All 20 replies were byte-identical.

![Mean generation speed in tokens per second for four BhramaEngine configurations](docs/readme/decode.svg)

| Execution mode | Decode, tokens/s¹ | First token | Prompt, tokens/s | Peak VRAM² |
| --- | ---: | ---: | ---: | ---: |
| CPU only | 6.24 ± 0.29 | 7.00 s | 6.35 | 82 MiB |
| CUDA · contiguous cache · CPU attention | **26.43 ± 1.87** | **1.46 s** | **30.58** | 2,224 MiB |
| CUDA · FlashKV · CPU attention | 17.55 ± 1.00 | 1.88 s | 23.47 | 2,224 MiB |
| CUDA · FlashKV · GPU attention | 24.44 ± 0.13 | 1.71 s | 25.94 | 2,232 MiB |

¹ Mean ± standard deviation over five runs per mode on an Intel Core i7-11800H with eight CPU threads and a GeForce RTX 3050 Ti Laptop GPU (4 GiB). The model was **Qwen2.5-3B-Instruct Q4_K_M**. Each run used 44 uncached prompt tokens, 64 output tokens, a 512-token context and temperature zero. A warmup preceded measurement. Cache resets separated trials and model loading was excluded.

² VRAM samples include the desktop and other GPU activity. No SSD transfers occurred in this test.

[Method and results](https://github.com/Darshan-U-P/BrahmaDesk/blob/v1.0.14/engine/benchmarks/step9_gpu_resident_kv_report.md) · [Raw requests and measurements](https://github.com/Darshan-U-P/BrahmaDesk/tree/v1.0.14/engine/benchmarks/step9_runs/20261217_024416)

<details>
<summary><strong>Long prompts · How much does batched prefill help?</strong></summary>

Prefill is the time the engine spends reading new prompt tokens before it starts answering. At 8,192 tokens, processing an extension of 4,141 tokens took **167.62 seconds** with 64-row batches versus **961.56 seconds** sequentially. That is a **5.74×** improvement in prefill. Generation slowed slightly, from 2.90 to 2.74 tokens/s.

| Total context used | New tokens | Sequential prefill | Batched prefill | Batched first token |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 429 | 20.20 s | 5.49 s | 5.51 s |
| 2,048 | 1,069 | 93.29 s | 19.00 s | 19.20 s |
| 4,096 | 2,093 | 282.80 s | 51.93 s | 52.70 s |
| 8,192 | 4,141 | 961.56 s | 167.62 s | 170.52 s |

This separate experiment used the same model with 12 streamed output tokens, prefetch off and a 640 MiB KV budget. Each length had one extension followed by four cache hits. Prefill times reflect the single extension. Decode averages include all five requests. The sequential baseline came from an earlier run, and laptop thermals were uncontrolled.

[Prefill report](https://github.com/Darshan-U-P/BrahmaDesk/blob/v1.0.14/engine/benchmarks/step11_prefill_report.md) · [Measurements as CSV](https://github.com/Darshan-U-P/BrahmaDesk/blob/v1.0.14/engine/benchmarks/step11_runs/summary.csv)

</details>

These are historical engine experiments. Desktop performance varies with the model, hardware, context length and power settings.

## Native engine 2K inference results · V2.6.2

BrahmaDesk embeds **BhramaEngine** as its local inference runtime. The following research benchmark records a major improvement to full-model 2K prompt processing and a measurable decode improvement on Qwen3-30B-A3B Q4_K_M. This is an engine experiment, **not a claim that the current desktop release exposes Qwen3 MoE model support through its UI**.

| Metric | V2.6.1 baseline · 2 GiB | V2.6.2 optimized · 2.5 GiB | Change |
|---|---:|---:|---:|
| Prefill | 3.112 tok/s | **34.517 tok/s** | 11.1× throughput |
| Time to first token | 658.038 s | **59.333 s** | 91.0% lower |
| Decode | 2.987 tok/s | **4.244 tok/s** | 42.1% higher |
| P95 token interval | 368.893 ms | **299.613 ms** | 18.8% lower |
| Total runtime | 669.068 s | **67.439 s** | 89.9% lower |

![BhramaEngine V2.6.2 2K throughput benchmark](docs/readme/v262-throughput.svg)

![BhramaEngine V2.6.2 2K latency benchmark](docs/readme/v262-latency.svg)

**Evidence and limitations:** Ten measured runs followed one warmup; every run processed 2,048 input IDs and matched all 32 reference output IDs. CUDA Release CTest passed 26/26 and CPU Release CTest passed 22/22. The prompt repeats an eight-ID sequence 256 times, favoring expert reuse, and bypasses tokenization and chat-template serialization. It does not establish general-chat performance or 4K/8K behavior. The headline comparison changes expert cache budget from 2 GiB to 2.5 GiB; at a fixed 2.5 GiB budget the report records 89.8% lower TTFT, 25.1% higher decode throughput and 13.0% lower p95 interval. Native switches remain experimental/opt-in. Peak sampled whole-device VRAM was 3.424 GiB and GPU temperature reached 90 °C.

[Full V2.6.2 report and methodology](https://github.com/Darshan-U-P/BhramaEngine/blob/main/docs/kv26/V2.6.2_2K_REPORT.md) · [Raw runs and analysis](https://github.com/Darshan-U-P/BrahmaDesk/tree/main/engine/benchmarks/kv26)

The immediate development focus remains 2K decode optimization; longer contexts are deferred.

The V2.6.3 engine research report records a ten-run Qwen3-30B-A3B test using a repeated 2K prompt, with median decode of 5.823 tokens/s, 35.06 prompt tokens/s, 58.42-second TTFT and 3.424 GiB peak sampled VRAM. All 320 measured output token IDs matched the reference. This is a workload- and hardware-specific engine result, not a desktop feature or a performance promise; Qwen3 MoE is not supported through the complete desktop path. [Read the profiling report](engine/docs/kv26/V2.6.3_DECODE_PROFILING_REPORT.md).

## Model compatibility

The native runtime validates **dense Qwen2 and Qwen2.5** models in single-file GGUF v2/v3 format. Every tensor must pass the engine’s checks. The desktop also offers native CPU previews for specific Llama 2/3, Mistral, Phi-3.5/4 Mini, Gemma 2/3, Mamba and SmolVLM files. [See the checkpoint tests](engine/docs/architecture_registry/NATIVE_CPU_PREVIEW.md). Qwen3 and full MoE models remain blocked in the desktop. The 72B catalog entry is unverified for SSD streaming.

[Native compatibility guide](https://github.com/Darshan-U-P/BrahmaDesk/blob/v1.0.14/engine/COMPATIBILITY.md) · [Catalog definitions](https://github.com/Darshan-U-P/BrahmaDesk/blob/v1.0.14/backend/app/installer.py)

## Build from source

Use the [v1.0.14 source tree](https://github.com/Darshan-U-P/BrahmaDesk/tree/v1.0.14) to match this release. The Windows packaging scripts expect Visual Studio 2022 with C++ tools, CMake, the CUDA Toolkit with `nvcc`, Python 3.12, Node.js and npm.

```powershell
git clone --branch v1.0.14 --single-branch https://github.com/Darshan-U-P/BrahmaDesk.git
Set-Location BrahmaDesk\desktop
npm ci
npm run dist:win
```

The build downloads and verifies the pinned stable-diffusion.cpp CPU release, builds and stages BhramaEngine V2.6.3 with CUDA, compiles the React interface, packages the FastAPI backend and produces an NSIS installer in `desktop/release/v1.0.14/`.

[Desktop](https://github.com/Darshan-U-P/BrahmaDesk/tree/v1.0.14/desktop) · [Backend and tests](https://github.com/Darshan-U-P/BrahmaDesk/tree/v1.0.14/backend/app) · [Native engine](https://github.com/Darshan-U-P/BrahmaDesk/tree/v1.0.14/engine) · [Earlier developer notes](https://github.com/Darshan-U-P/BrahmaDesk/blob/8182b8481c5762fd8202cfbf5d63fbe2e38d1a8c/README.md)

---

[Report an issue](https://github.com/Darshan-U-P/BrahmaDesk/issues/new) with your app version, Windows version, model filename, inference mode and steps to reproduce. Remove personal data from logs and screenshots before sharing.

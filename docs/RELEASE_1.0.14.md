# Brahma Desk v1.0.14 Early Access

Windows x64 Early Access release powered by BhramaEngine V2.6.3.

## Engine research

The V2.6.3 profiling report records a Qwen3-30B-A3B Q4_K_M engine benchmark at 2K context: 5.823 decode tokens/s, 35.06 prefill tokens/s, 58.42 seconds TTFT and 3.424 GiB peak sampled VRAM. It is a ten-run repeated-prompt research result; the 320 measured output token IDs matched the V2.6.2 reference.

This result is specific to the documented model, prompt, hardware and test conditions. The GPU reached 91 °C peak (86.53 °C mean during the optimized runs). It is not a speed promise for other models or systems. Qwen3 MoE is not supported through the complete desktop path and is not advertised as a desktop feature.

See [the full profiling report](../engine/docs/kv26/V2.6.3_DECODE_PROFILING_REPORT.md) for the repeated-prompt limitation, run methodology, comparison, thermal and memory observations, and implementation details.

The unsigned Windows installer and SHA-256 checksums will be attached to the GitHub release. Model weights are separate downloads.

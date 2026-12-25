# Brahma Desk v1.0.12 Early Access

Windows x64 • Native engine update

- Faster CPU processing for Q5_0, Q5_K and Q6_K weights.
- CUDA prompt processing now shares Q5_0 weight decoding across up to eight tokens when batched prefill is active.
- CPU placement with automatic attention keeps FlashKV transfers off the GPU when no layers are offloaded.
- Updated weight streaming and GPU cache reuse. The desktop model catalog is unchanged. Grouped MoE execution is still under development.

Download **BrahmaDesk-Setup-1.0.12-Early-Access.exe** or use **Update Center → Check for updates**. Setup lets you choose the installation folder. Models are separate downloads.

This Early Access installer is unsigned. Verify its SHA-256 against SHA256SUMS.txt before running it.

# V2.5 hardware compatibility

## Tested configuration

- Windows, Visual Studio 2022 x64 Release, C++20 host, CUDA Toolkit 12.8, driver 621.01.
- Intel Core i7-11800H, 32 GB installed memory, GeForce RTX 3050 Ti Laptop GPU with 4 GB VRAM.
- Samsung MZVL4512HBLU-00BTW NVMe, ordinary file-backed FlashKV on D. No raw storage access, GPUDirect Storage or direct NVMe submission.
- Native Qwen3-30B-A3B Q4_K_M GGUF in D:/model. Tested with streamed experts. No model downloads or external inference runtime.

## Deployment limits

The CUDA build targets SM 75, 86 and 89. Only the local SM 86 machine was measured. Overlap depends on hardware copy engines and competing work. CUDA streams, events and pinned host memory are required for the optimized transfer path. CUDA execution tests skip without a working device. No AMD, Intel GPU, macOS or multi-GPU validation was performed.

If a ring cannot be allocated, the new copy path is disabled and ordinary FlashKV handling remains available. CPU-only builds do not compile or link the ring. A request explicitly requiring GPU attention still needs a CUDA build, valid geometry and enough active KV memory for a complete layer. Host pinning is limited separately from ordinary RAM. Startup allocation cannot predict later third-party GPU allocations. Avoid budgeting all free VRAM.

The measured GPU memory is sampled board usage including unrelated allocations. Working set is process peak resident memory. The NVIDIA driver and OS can cache and page resources independently. Filesystem timing does not measure physical storage traffic. Copy-byte totals exclude protocol overhead and are not PCIe hardware counters. The Windows build emitted LNK4098 runtime library conflict warnings. No changes to the existing runtime linkage were made.


# Development changelog • 1.3 candidate

The starting tree was already modified and contained untracked native code. This list describes the edits in this investigation. The earlier working tree inventory is in build/v13/status.txt. Build outputs and traces are local. No models were downloaded, removed or rewritten. No Git commit or push.

| Files relative to engine | Change |
|---|---|
| BhramaEngine.cpp | Dense completion timestamps and interval reporting via BHRAMA_METRICS |
| BhramaEngine_cuda.cu | Q5_K projection specialization |
| CMakeLists.txt | Production CPU target flags and optional BHRAMA_BENCH_KERNELS target |
| core/weights/gguf.hpp | Mapping timer, ISA checks, guarded row kernels, Q5_K and Q6_K unpack |
| core/weights/weight_stream.hpp | Buffered Windows tile reader and portable fallback |
| core/native/cli.hpp | CLI timing breakdown, placement options, budgets and reference prefill switch |
| core/native/decoder.hpp | Phase counters, tiled Qwen3 MoE prompt processing and shared KV reads |
| core/native/branches.hpp, tensors.hpp, packed_dot.hpp | Router and expert phases, contiguous scoring and batched CPU projection |
| core/native/hybrid.hpp, execution_planner.hpp | Indexed residency, bounded victim search, reuse, cache bypass and online placement |
| tests/test_native_packed.cpp, tests/test_flash_weight.cpp, tests/native_hybrid.py | Numerical parity, planner limits and streaming fixtures |
| benchmarks/llamacpp_comparison/bhrama_harness.cpp, llama_harness.cpp | Split TTFT and prompt measurements, use native tiled prefill |
| benchmarks/llamacpp_comparison/run.py, summarize.py, write_static.py | Monitoring, resume validation, statistics and report boundaries |
| benchmarks/v13/kernels.cpp, measure.py, summary.py, dense.py, dispatch.py, flash.py | Projection, hardware, application, numerical and timing experiments |
| docs/v13/ | Dependency map, baseline, profiling, bottlenecks and eight candidate reports |

## Reproduction

Configure an x64 Release CPU tree with `-DCMAKE_CUDA_COMPILER=NOTFOUND` and a separate CUDA tree with `-DBHRAMA_BENCH_KERNELS=ON`. Set Python3_EXECUTABLE to an interpreter with NumPy and BHRAMA_SMOLVLM_DIR to the local model directory for the optional integration tests. Build using `cmake --build build/phase14_cuda --config Release --parallel 4` and run `ctest --test-dir build/phase14_cuda -C Release --output-on-failure`. Substitute phase14_cpu for the CPU tree.

The comparison harness links the CUDA tree and a separate official llama.cpp tree. Pass LLAMA_SRC and LLAMA_BUILD when configuring benchmarks/llamacpp_comparison. The two harnesses run as independent processes. No external inference backend is linked to BhramaEngine.

Use `python benchmarks/v13/measure.py new_sample --cases mapped auto low cpu/1 cpu/4 cpu/8 2g --warmups 1 --rounds 1` and then `python benchmarks/v13/summary.py new_sample.jsonl`. The default ten rounds take substantially longer. Use a fresh output tag. The dense, dispatch and FlashWeight scripts use exclusive filenames, so archive earlier outputs before rerunning in a new result tree. The dense script also needs the preserved original build/v13/base.exe. The dispatch test needs a CPU build under build/v13/diag-cpu with BHRAMA_BUILD_CPU_DIAGNOSTICS=ON. Full and quick harness commands are in the [benchmark report](BhramaEngine_1_3_Benchmark_Report.md).

## CPU placement follow-up

BhramaEngine.cpp honors zero GPU layers for automatic attention. core/kv_cache/kv_cache_storage.hpp, storage/bhrama_flash_kv/flash_kv.cpp and core/native/decoder.hpp carry an explicit CUDA permission into FlashKV so that disabling GPU KV also skips transfer-engine initialization. The optional CMake BHRAMA_DENSE_TEST_MODEL file enables tests/dense_cpu_placement.py. benchmarks/v13/placement.py verifies actual offload counts and compares prompt order against the original output. Build and benchmark logs refer to their own source stage. Use the executable hashes to distinguish builds.
## Final Q5_0 change

core/weights/gguf.hpp now unpacks Q5_0 with a guarded vector kernel. tests/test_native_packed.cpp validates its raw values and dot product. Reproduce the gate sweep using `python benchmarks/v13/dispatch.py --tag new_dispatch`. Use `python benchmarks/v13/dense.py --candidate-only --rounds 10 --tag new_dense` for the current executable. The prompt order comparison is `python benchmarks/v13/measure.py new_order --full --cases max ref-max --rounds 1 --warmups 0`. The latter is a paired diagnostic without dedicated warm-up.

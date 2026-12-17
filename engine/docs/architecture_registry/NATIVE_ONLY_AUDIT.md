# Native-only migration audit

## Before removal

Repository search covered source, hidden project configuration, tracked build projects, scripts, tests, documentation and benchmark records. Local installed packages and Git internals are outside the shipped source.

* BhramaEngine.cpp had two handoffs. CLI runtime, file extension and task could select Python before loading. Loader architecture, tensor type or specialized layout failures set needs_compat and could start llama.cpp. The server inherited that decision.
* backends/compat/launch.hpp used CreateProcessW and a Windows job to run run.py. Its auto selector dispatched to llama.cpp CLI/server, Transformers, Diffusers, ONNX Runtime, TensorRT or ExLlamaV2. setup.ps1 provisioned binaries and Python packages. BHRAMA_RUNTIME_ROOT, BHRAMA_PYTHON, BHRAMA_LLAMA_DIR and .runtimes supported discovery. CMake and the tracked build_step8_cuda project embedded the root. build_engine.ps1 only builds and copies the native executable.
* core/architecture contained a third backend, a third mode, a delegation route, ProviderOnly descriptors, configuration/availability fields, selection logic, validator suggestions, report strings and JSON keys. tests/test_architecture_framework.cpp encoded these assumptions.
* tests/compat_smoke.py and compat_diffusion.py tested external adapters exclusively. compat_http.py combines server checks with external fixtures. compat_loader.py and compat_quant.py exercise native paths. test_bhrama_engine.py uses a synthetic Llama label. benchmarks/verify_routes.py mixed synthetic references and delegation probes. verify_long.py passed the removed option. compat_speed.py and verify_pair.py used the installation directory as scratch.
* Readme.md, COMPATIBILITY.md, BhramaEngine_Summary.md, registry/extension/testing guides, compatibility.json and architecture reports describe the previous policy. Historical Phase 13/14 records and benchmarks/verification retain provenance. The current guides and generated manifest supersede historical route descriptions.

## Decision

Remove the launcher, installer and adapter-only tests. Keep CPU and optional CUDA, require validated native status and successful detection, metadata, tensor and CPU operator checks. Preserve architecture recognition and standalone MoE components. Keep development checks separate from executable dependencies. Ignore local installations to avoid adding downloaded files to Git.

## Migration results

Removed both handoffs and the entire adapter directory. Unknown options fail, including the former runtime selector. Only generation is accepted. CPU and CUDA remain the two compute backends. Automatic and Native modes select Native or None. Schema 2 drops delegation fields. Only dense Qwen2 is NativeValidated. Qwen3 is NativePartial and all other registered families are Unsupported.

Windows Release validation passed 13/13 CPU and 16/16 CUDA-enabled after migration, then 14/14 and 17/17 with the Step 4 test. Architecture assertions now run in Release. The invalid implicit head-width fixture needed its explicit key length removed so the divisibility rule applied.

The CPU-only and CUDA-enabled executables returned the same eight-token continuation on Qwen2.5-0.5B-Instruct-Q4_K_M.gguf. A copy of the CPU executable in an isolated folder with empty PATH and only SystemRoot also generated successfully and refused Qwen3-0.6B-Q4_K_M.gguf with None. The synthetic generation and HTTP tests, real HTTP streaming and shutdown, malformed GGUF checks and nine architecture rejection probes passed. Eight packed formats passed CPU and GPU comparisons against independently expanded weights at absolute tolerance 1e-4 and relative tolerance 1e-5. This verifies the tested paths only.

Production C++, CUDA, CMake and build script search found no external launch interfaces or backend references. The CUDA executable import scan found no Python or process launch imports. Legacy option names remain in negative tests. Python is optional for development checks. The old local package directory remains ignored and verify_pair.py reads archived timing data there. The project root executable was refreshed from the CUDA build. Older build trees should be rebuilt before use.

## File inventory

Tracked changes relative to HEAD include the pending Step 3 edits in CMakeLists.txt and Readme.md. D indicates deletion. The migration also adds this audit. Step 4 adds core/moe/moe_executor_cpu.hpp and .cpp, tests/test_moe_expert_cpu.cpp and PHASE14_MOE_STEP4_EXECUTOR.md. Existing untracked Step 3 files were retained.

```
M	.gitignore
M	BhramaEngine.cpp
M	BhramaEngine_Summary.md
M	CMakeLists.txt
M	COMPATIBILITY.md
M	Readme.md
D	backends/compat/launch.hpp
D	backends/compat/run.py
D	backends/compat/setup.ps1
M	benchmarks/compat_speed.py
M	benchmarks/verify_long.py
M	benchmarks/verify_routes.py
M	build_step8_cuda/BhramaEngine.vcxproj
M	core/architecture/architecture_descriptor.hpp
M	core/architecture/architecture_registry.cpp
M	core/architecture/architecture_types.hpp
M	core/architecture/architecture_validator.cpp
M	core/architecture/model_compatibility.cpp
M	core/architecture/model_compatibility.hpp
M	core/architecture/operator_registry.cpp
M	docs/architecture_registry/ARCHITECTURE_EXTENSION_GUIDE.md
M	docs/architecture_registry/ARCHITECTURE_REGISTRY.md
M	docs/architecture_registry/COMPATIBILITY_SYSTEM.md
M	docs/architecture_registry/TESTING_GUIDE.md
M	docs/architecture_registry/compatibility.json
M	test_bhrama_engine.py
D	tests/compat_diffusion.py
M	tests/compat_http.py
M	tests/compat_loader.py
M	tests/compat_quant.py
D	tests/compat_smoke.py
M	tests/test_architecture_framework.cpp
```

Also updated `PHASE13_AUDIT.md` and `PHASE14_MOE_AUDIT.md` to mark historical behavior and retire the deleted launcher link.

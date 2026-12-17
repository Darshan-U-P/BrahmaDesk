# Architecture registry testing

## Unit tests

The cross-platform C++ test `test_architecture_framework` exercises descriptor integrity, identifier aliases, all registered target families, unknown/conflicting architecture metadata, required dimensions, expert counts, dense Qwen tensor shapes, operator status by backend, dispatch safety, and a statically registered extension.

Run the CPU test and full CPU suite from the engine directory:

```powershell
cmake --build build/phase14_cpu --config Release --target test_architecture_framework
ctest --test-dir build/phase14_cpu -C Release --output-on-failure
```

When the CUDA toolkit is installed, configure/build the CUDA tree and run its tests:

```powershell
cmake --build build/phase14_cuda --config Release
ctest --test-dir build/phase14_cuda -C Release --output-on-failure
```

CUDA operator status describes compiled support. Hardware-specific tests skip when a compatible GPU is not available; a skipped test is not a CUDA validation pass.

## Check a GGUF file

```powershell
.\build/phase14_cpu\Release\BhramaEngine.exe --inspect-model D:\model\Qwen2.5-0.5B-Instruct-Q4_K_M.gguf
.\build/phase14_cpu\Release\BhramaEngine.exe --dump-compatibility-json
```

`--inspect-model` reports structural eligibility without running inference.

## Real-checkpoint validation

Run CPU and CUDA (when available) inference using the same checkpoint, prompt, context, generation length, temperature, and cache settings as the stored baseline. Record checkpoint ID, quantization, full CLI arguments, device path, output tokens, and any numerical comparison. Keep the checkpoint under `D:\model` when downloading for these tests. Never promote an architecture based solely on synthetic fixtures or external output.

The existing Step 11/12 reports and raw measurements remain unchanged. Phase 13 did not edit their benchmark files. No performance claim is made from the architecture unit tests.

# BhramaEngine v2.6.5-dev latency profiling

This harness measures the normal BrahmaDesk backend to BhramaEngine HTTP/SSE path. It starts an isolated backend with a private data directory, samples CPU/RAM/GPU/VRAM, and stores native engine diagnostics separately from backend timing events.

## Build the CUDA engine on Windows

Run from the repository root in a Developer PowerShell for Visual Studio 2022:

```powershell
cmake -S .\engine -B .\engine\build\v265_cuda -A x64
cmake --build .\engine\build\v265_cuda --config Release
ctest --test-dir .\engine\build\v265_cuda -C Release --output-on-failure
```

The engine CMake file enables CUDA when the installed toolkit is detected. Check the CMake configure output and nvcc --version before assuming the executable is CUDA-enabled.

## Install the Python benchmark dependencies

From the repository root, use the same Python environment that will run the backend:

```powershell
python -m pip install -r .ackendequirements.txt pytest psutil
python -m pytest .ackendapp	ests	est_engine_llama_cpp_backend.py -q
```


## Run ten requests through the desktop backend path

From the engine directory, first run the baseline with no experimental MoE policy enabled:

```powershell
$python = (Get-Command python).Source
$model = "D:\model\Qwen3-30B-A3B-Q4_K_M.gguf"
$exe = ".\build\v265_cuda\Release\BhramaEngine.exe"

python .\benchmarks\latency\desktop.py v265-baseline --exe $exe --model $model --backend-python $python --profile --mode off --cases hello,repeat,code,chat,question,medium,math,sql,story,long --repeats 1 --threads 6 --tokens 8 --limit 300
```

This sends ten requests through one engine process: a short hello, an immediately repeated hello, code, chat, question, medium, arithmetic, SQL, story and a long-context prompt. Startup is measured once; the first request is the first-use sample, and the remaining requests measure warm-process behavior. The adjacent repeated hello helps expose exact prompt-prefix reuse. The benchmark uses six CPU threads to match the archived Qwen3-30B-A3B test. Each run gets a new, private test data directory under engine/build/latency/.

The benchmark creates:

- startup.json: backend launch, engine spawn, time-to-ready, PID, executable hash and settings.
- results.jsonl: API first-delta time, response completion, chunk arrivals and sampled resources for each request.
- engine.jsonl: native request trace, prompt/decode stage timings, generated token IDs and per-request expert-cache deltas.
- engine-server.log: BhramaEngine stdout/stderr, including dense, interval_ms and MOE_CACHE diagnostics.
- backend.jsonl: backend verification, process lifecycle, upstream first-chunk and completion timings.
- samples.json: sampled system CPU, engine CPU/RSS, system RAM, GPU utilization, VRAM and temperature.

## Produce CSV and summary report

Still from the engine directory:

```powershell
python .\benchmarks\latency\summarize.py .\build\latency\v265-baseline
```

Run the local summary-tool tests first with:

```powershell
python -m unittest discover -s .\benchmarks\latency -p "test_*.py" -v
```

This writes results.csv and summary.md. Use the same prompt order, token limit and settings for each comparison.

## Try the experimental CPU expert policies only after baseline

Create a separate run directory for each mode. Do not reuse a run name:

```powershell
python .\benchmarks\latency\desktop.py v265-mapped --exe $exe --model $model --backend-python $python --profile --mode mapped --cases hello,repeat,code,chat,question,medium,math,sql,story,long --repeats 1 --threads 6 --tokens 8 --limit 300

python .\benchmarks\latency\summarize.py .\build\latency\v265-mapped --baseline .\build\latency\v265-baseline
```

The mapped, grouped and full modes are experimental engine paths selected by BHRAMA_DESKTOP_LATENCY. The harness sets BHRAMA_HTTP_REUSE=1 for every mode so HTTP keep-alive is not a hidden difference between baseline and candidates. Start with mapped; measure correctness and latency before trying grouped or full.

## Important measurement rules

- Keep context at 2,048 and do not change the model, CUDA build, layer budget, thread count or generation settings between comparison runs. The harness defaults to six CPU threads; use the same --threads value in baseline and candidate runs.
- Run on AC power, close other GPU-heavy applications and let the laptop return to a similar temperature before each run.
- --repeats 2 means two repetitions of the selected prompt list in one long-lived engine process; it does not mean ten independent cold boots.
- Repeat the entire baseline command with a new run name if you need multiple independent cold-start samples.
- summary.py --baseline PATH compares exact generated token-ID arrays by request index. A missing trace is reported as unavailable; it is never treated as a pass.
- Do not interpret API chunk arrival intervals as token intervals. Native interval_ms data is used for token-level median/p95.
- The harness records timings, cache counters, token IDs and system metrics. It deliberately does not write prompt or response text to its own reports. Keep the resulting logs private because native diagnostic output may include model paths or other runtime details.
- No optimization is enabled by default. This phase adds observability; it does not claim a performance improvement.

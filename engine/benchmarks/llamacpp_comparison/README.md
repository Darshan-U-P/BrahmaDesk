# BhramaEngine and llama.cpp comparison

Run from the engine root with Python and psutil installed.

```powershell
python benchmarks/llamacpp_comparison/run.py
python benchmarks/llamacpp_comparison/run.py --preset full
```

The default quick preset uses a short prompt, eight output tokens, one warm-up
and three measured pairs per placement. It is intended for fast diagnostics.
The full preset uses the original approximately 128-token prompt, 64 output
tokens, two warm-ups and ten measured pairs. It can take hours on this machine.

Select a placement with `--configs max_gpu`, `--configs gpu_2g` or
`--configs cpu`. Use `--pairs` and `--warmups` to override repetition
counts. Each experiment has a unique results directory. To continue an
interrupted experiment, pass `--resume PATH` with the same preset and options.
The runner checks the checkpoint identity, executable hashes and settings
before continuing. Failed records remain visible.

Quick runs reuse the previously verified SHA-256 only when the model path,
size and modification time match. Full runs hash the checkpoint again.
The quick preset cannot establish performance for long prompts or the original
64-token generation workload. Run the full preset for that comparison.

Reports can be regenerated with `summarize.py RESULTS_DIRECTORY` and
`write_static.py RESULTS_DIRECTORY`.

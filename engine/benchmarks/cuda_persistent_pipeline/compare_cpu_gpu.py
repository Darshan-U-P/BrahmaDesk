#!/usr/bin/env python3
"""Matched five-run CPU 8/12-thread versus persistent CUDA pipeline comparison."""
from __future__ import annotations

import argparse, csv, importlib.util, json, statistics, subprocess, threading, time, uuid
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNNER_PATH = ROOT / "benchmarks" / "cpu_thread_sweep" / "strict_benchmark.py"
SPEC = importlib.util.spec_from_file_location("strict_benchmark", RUNNER_PATH)
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", type=Path, default=ROOT / "build_step8_cuda" / "Release" / "BhramaEngine.exe")
    ap.add_argument("--model", type=Path, default=bench.DEFAULT_MODEL)
    ap.add_argument("--output-root", type=Path, default=HERE / "runs")
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--warmup-tokens", type=int, default=16)
    ap.add_argument("--repetitions", type=int, default=5)
    args = ap.parse_args()
    if args.repetitions != 5:
        raise SystemExit("Use exactly five repetitions for a matched comparison.")
    runid = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    out = args.output_root / runid
    raw = out / "raw"
    raw.mkdir(parents=True)
    rows, configs, gpu_samples = [], {}, []
    stop_sample = threading.Event()
    def sample_gpu():
        while not stop_sample.is_set():
            p = subprocess.run(["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,temperature.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True)
            if p.returncode == 0:
                for line in p.stdout.splitlines():
                    fields = [x.strip() for x in line.split(",")]
                    if len(fields) == 5:
                        gpu_samples.append(fields)
            stop_sample.wait(.5)
    sampler = threading.Thread(target=sample_gpu, daemon=True)
    sampler.start()
    # Interleave modes to limit order, heat, and cache effects.
    order = [("cpu8",8),("gpu",0),("cpu12",12) ]
    try:
        for index, (label, threads) in enumerate(order, 1):
            prefix = f"{index:02d}_{label}"
            port = bench.free_port()
            if label == "gpu":
                command = [str(args.engine), "-m", str(args.model), "--host", "127.0.0.1", "--port", str(port), "-c", str(args.context), "-t", "8", "-ngl", "-1", "--load-mode", "auto", "--attention-backend", "auto"]
            else:
                command = [str(args.engine), "-m", str(args.model), "--host", "127.0.0.1", "--port", str(port), "-c", str(args.context), "-t", str(threads), "-ngl", "0", "--load-mode", "cpu", "--attention-backend", "cpu"]
            log = (raw / f"{prefix}_server.log").open("w", encoding="utf-8", errors="replace", buffering=1)
            proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, text=True)
            proc._benchmark_log_handle = log
            try:
                startup, port, _ = bench.wait_health(port, proc), port, None
                logtext = (raw / f"{prefix}_server.log").read_text(encoding="utf-8", errors="replace")
                if label == "gpu" and not __import__("re").search(r"gpu_layers=[1-9]\d*/\d+", logtext):
                    raise RuntimeError("GPU run did not report any resident GPU layers")
                if label != "gpu" and "gpu_layers=0/" not in logtext:
                    raise RuntimeError("CPU run did not report zero GPU layers")
                warm = bench.request_once(port, proc, raw, f"{prefix}_warmup", "Warmup request. " + bench.PROMPT, args.warmup_tokens)
                if warm["request_exit_code"] != 0:
                    raise RuntimeError(f"warmup failed: {warm['error']}")
                configs[prefix] = {"mode": label, "threads": threads or 8, "command": command, "startup_s": startup, "warmup": warm, "log": f"raw/{prefix}_server.log"}
                for rep in range(1, 6):
                    rid = f"{prefix}_r{rep}"
                    _, cpu_before = bench.process_stats(proc.pid)
                    result = bench.request_once(port, proc, raw, rid, bench.PROMPT, args.max_tokens)
                    row = bench.make_row(rid, threads or 8, rep, result, startup, warm.get("generation_s", 0), cpu_before)
                    row["mode"] = label
                    rows.append(row)
                    (raw / f"{rid}.metadata.json").write_text(json.dumps({**row, "prompt": bench.PROMPT}, indent=2), encoding="utf-8")
                    if rep < 5:
                        reset = bench.request_once(port, proc, raw, f"{prefix}_reset{rep}", f"Cache reset {rep}. Reply with one word.", 1)
                        if reset["request_exit_code"] != 0:
                            raise RuntimeError(f"cache reset failed: {reset['error']}")
                    print(f"[{index}/3] {label} repetition {rep}/5: {row['decode_tok_s']} tok/s", flush=True)
            except Exception as e:
                configs[prefix] = {"mode": label, "threads": threads or 8, "command": command, "error": f"{type(e).__name__}: {e}"}
                (raw / f"{prefix}_error.txt").write_text(configs[prefix]["error"], encoding="utf-8")
            finally:
                code, intentional = bench.stop_engine(proc)
                configs.setdefault(prefix, {}).update(server_exit_code=code, stopped_intentionally=intentional)
    finally:
        stop_sample.set(); sampler.join(timeout=3)
    fields = list(rows[0].keys()) if rows else []
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    gpu_fields = ["timestamp", "utilization_gpu_pct", "temperature_c", "memory_used_mib", "memory_total_mib"]
    with (out / "gpu_samples.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=gpu_fields); w.writeheader()
        for x in gpu_samples:
            try: w.writerow(dict(zip(gpu_fields, [x[0], *map(float, x[1:])])) )
            except ValueError: pass
    summary = {}
    for label in ("cpu8", "gpu", "cpu12"):
        good = [r for r in rows if r["mode"] == label and r["status"] == "success"]
        rates = [r["decode_tok_s"] for r in good]
        summary[label] = {"runs": len(good), "mean_tok_s": statistics.mean(rates) if rates else None,
                          "median_tok_s": statistics.median(rates) if rates else None,
                          "stdev_tok_s": statistics.stdev(rates) if len(rates)>1 else None,
                          "mean_ttft_s": statistics.mean(r["ttft_s"] for r in good) if good else None,
                          "mean_cpu_util_pct": statistics.mean(r["cpu_util_pct"] for r in good) if good else None,
                          "peak_ram_mib": max((r["peak_ram_mb"] or 0) for r in good) if good else None}
    metadata = {"run_id": runid, "created_utc": datetime.now(timezone.utc).isoformat(), "engine": str(args.engine), "model": str(args.model), "context": args.context, "max_tokens": args.max_tokens, "warmup_tokens": args.warmup_tokens, "repetitions": 5, "prompt": bench.PROMPT, "order": [x[0] for x in order], "flashkv": False, "attention": "CPU fallback expected: FlashKV disabled", "configurations": configs, "gpu_samples": len(gpu_samples), "gpu_peak_util_pct": max((float(x[1]) for x in gpu_samples if x[1].replace('.','',1).isdigit()), default=None), "gpu_peak_memory_mib": max((float(x[3]) for x in gpu_samples if x[3].replace('.','',1).isdigit()), default=None)}
    (out / "summary.json").write_text(json.dumps({"metadata": metadata, "summary": summary, "runs": rows}, indent=2), encoding="utf-8")
    report = ["# Matched CPU and persistent CUDA pipeline comparison", "", f"Run: `{runid}`", f"Model: `{args.model}`", f"Engine: `{args.engine}`", f"Context {args.context}; max generation {args.max_tokens}; temperature 0; five measured repetitions/configuration, with 16-token warmup and cache-reset requests.", "Configurations are interleaved CPU 8, GPU auto-offload, CPU 12. CUDA run uses automatic layer placement, FlashKV disabled, and CPU attention fallback to match the prior CPU mode.", "", "| Mode | Successful runs | Mean decode tok/s | Median tok/s | Mean TTFT | Mean process CPU | Peak process RAM |", "|---|---:|---:|---:|---:|---:|---:|"]
    for label, name in (("cpu8","CPU 8 threads"),("gpu","CUDA auto-offload"),("cpu12","CPU 12 threads")):
        s=summary[label]; report.append(f"| {name} | {s['runs']}/5 | {s['mean_tok_s'] or 0:.3f} | {s['median_tok_s'] or 0:.3f} | {s['mean_ttft_s'] or 0:.3f} s | {s['mean_cpu_util_pct'] or 0:.1f}% | {s['peak_ram_mib'] or 0:.1f} MiB |")
    report += ["", f"GPU telemetry: {metadata['gpu_samples']} samples at 0.5-second intervals; peak sampled utilization {metadata['gpu_peak_util_pct']}%; peak total VRAM used {metadata['gpu_peak_memory_mib']} MiB.", "GPU telemetry includes desktop/compositor use, not only this process. Per-process VRAM is not available through this WDDM counter.", "", "See `results.csv`, `gpu_samples.csv`, `summary.json`, and raw server/SSE logs for details."]
    (out / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Finished: {out}")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__": main()

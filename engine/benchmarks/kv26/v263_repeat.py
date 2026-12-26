"""Repeat the V2.6.1 best 2K configuration without changing its workload."""
import argparse
import json
import hashlib
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from v263_analyze import validate
from run_limit import MAX_SECONDS

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "benchmarks" / "kv26" / "v263_full_model_run.py"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--warmups", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=MAX_SECONDS, choices=range(1, MAX_SECONDS+1),
                    metavar=f"1..{MAX_SECONDS}")
    ap.add_argument("--expert-vram-mb", type=int, default=2048)
    ap.add_argument("--kv-mode", choices=["off", "on", "lookahead", "pipeline", "adaptive"], default="adaptive")
    ap.add_argument("--group-prefill-experts", action="store_true")
    ap.add_argument("--group-decode-experts", action="store_true")
    ap.add_argument("--mapped-decode-staging", action="store_true")
    ap.add_argument("--parallel-decode-router", action="store_true")
    ap.add_argument("--fast-logit-check", action="store_true")
    ap.add_argument("--cuda-prefill-projections", action="store_true")
    ap.add_argument("--parallel-prefill-router", action="store_true")
    ap.add_argument("--prompt-expert-residency", action="store_true")
    ap.add_argument("--shared-attention-softmax", action="store_true")
    ap.add_argument("--no-batch-prefill-attention", action="store_true")
    ap.add_argument("--fused-moe-gate-up", action="store_true")
    ap.add_argument("--batch-prefill-output-projection", action="store_true")
    ap.add_argument("--output-dir", type=Path)
    ap.add_argument("--stage-timing", choices=("all", "decode", "off"), default="all")
    args = ap.parse_args()
    if args.runs < 1 or args.warmups < 0 or args.timeout < 1:
        raise SystemExit("runs and timeout must be positive; warmups cannot be negative")

    reference = json.loads((RUNNER.parent / "v261_2k_2g.json").read_text(encoding="utf-8"))
    reference_ids = reference["token_ids"]
    if reference_ids != json.loads((RUNNER.parent/"v262_final/run_01.json").read_text(encoding="utf-8"))["token_ids"]:
        raise SystemExit("V2.6.2 reference mismatch")
    if not reference["valid"] or len(reference_ids) != 32:
        raise SystemExit("Invalid V2.6.1 reference trace")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir or ROOT / "benchmarks" / "kv26" / f"v263_repeat_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "created": stamp,
        "context": 2048,
        "output_tokens": 32,
        "mode": args.kv_mode,
        "stage_timing": args.stage_timing,
        "expert_vram_mb": args.expert_vram_mb,
        "batch_prefill_attention": not args.no_batch_prefill_attention,
        "group_prefill_experts": args.group_prefill_experts,
        "group_decode_experts": args.group_decode_experts,
        "mapped_decode_staging": args.mapped_decode_staging,
        "parallel_decode_router": args.parallel_decode_router,
        "fast_logit_check": args.fast_logit_check,
        "cuda_prefill_projections": args.cuda_prefill_projections,
        "parallel_prefill_router": args.parallel_prefill_router,
        "prompt_expert_residency": args.prompt_expert_residency,
        "shared_attention_softmax": args.shared_attention_softmax,
        "exe_sha256": hashlib.sha256((ROOT / "build/Release/BhramaEngine.exe").read_bytes()).hexdigest(),
        "reference": "v261_2k_2g.json",
        "fused_moe_gate_up": args.fused_moe_gate_up,
        "batch_prefill_output_projection": args.batch_prefill_output_projection,
        "weight_cache_mb": 256,
        "weight_stream_mb": 8,
        "warmups": args.warmups,
        "measured_runs": args.runs,
        "per_run_timeout_s": args.timeout,
        "model": r"D:\model\Qwen3-30B-A3B-Q4_K_M.gguf",
        "prompt_token_ids": [840, 20772, 1246, 264, 6366, 10533, 323, 70671],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    rows = []
    total = args.warmups + args.runs
    for index in range(total):
        warmup = index < args.warmups
        name = f"warmup_{index + 1:02d}" if warmup else f"run_{index - args.warmups + 1:02d}"
        dest = out_dir / f"{name}.json"
        command = [
            sys.executable, str(RUNNER), "2048", args.kv_mode, "--tokens", "32",
            "--kv-mb", "512", "--queue", "48", "--timeout", str(args.timeout),
            "--expert-vram-mb", str(args.expert_vram_mb), "--weight-cache-mb", "256",
            "--weight-stream-mb", "8", "--output", str(dest), "--stage-timing", args.stage_timing,
        ]
        if not args.no_batch_prefill_attention:
            command.append("--batch-prefill-attention")
        if args.group_decode_experts: command.append("--group-decode-experts")
        if args.mapped_decode_staging: command.append("--mapped-decode-staging")
        if args.parallel_decode_router: command.append("--parallel-decode-router")
        if args.fast_logit_check: command.append("--fast-logit-check")
        if args.group_prefill_experts:
            command.append("--group-prefill-experts")
        if args.cuda_prefill_projections:
            command.append("--cuda-prefill-projections")
        if args.parallel_prefill_router:
            command.append("--parallel-prefill-router")
        if args.prompt_expert_residency:
            command.append("--prompt-expert-residency")
        if args.shared_attention_softmax:
            command.append("--shared-attention-softmax")
        if args.fused_moe_gate_up:
            command.append("--fused-moe-gate-up")
        if args.batch_prefill_output_projection:
            command.append("--batch-prefill-output-projection")
        print(f"START {name} of {total}; 2K prompt; hard timeout {args.timeout}s", flush=True)
        log_path = out_dir / f"{name}.log"
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace", bufsize=1)
            assert proc.stdout is not None
            for line in proc.stdout:
                log.write(line)
                log.flush()
                if line.startswith("START ") or "running " in line or line.startswith("{"):
                    print(line.rstrip(), flush=True)
            code = proc.wait()
        if dest.exists():
            row = json.loads(dest.read_text(encoding="utf-8"))
        else:
            row = {"valid": False, "issue": f"runner exit {code} before output file", "wall_s": None}
        row["iteration"] = name
        row["warmup"] = warmup
        row["runner_exit_code"] = code
        if row.get("valid") and code == 0:
            row["token_id_parity"] = row.get("token_ids") == reference_ids
            try:
                validate(row, reference_ids, require_layer_profiles=args.stage_timing != "off")
            except ValueError as exc:
                row["valid"] = False
                row["issue"] = str(exc)
        elif code:
            row["valid"] = False
            row["issue"] = row.get("issue") or f"runner exit {code}"
        # The full traces live in individual JSON files. Keep progress bounded.
        row.pop("stderr", None)
        row.pop("layer_profiles", None)
        row.pop("decode_layer_snapshots", None)
        rows.append(row)
        state = "valid" if row.get("valid") else f"invalid: {row.get('issue')}"
        print(f"DONE {name}: {state}; wall={row.get('wall_s')}s", flush=True)
        progress = [{k:r.get(k) for k in ("iteration","warmup","valid","issue","wall_s","token_id_parity")}
                    for r in rows]
        (out_dir / "progress.json").write_text(json.dumps(progress, indent=2), encoding="utf-8")
        if not row.get("valid"):
            print("STOP: this run did not meet the full-model validation checks.", flush=True)
            break

    measured = [r for r in rows if not r.get("warmup") and r.get("valid")]
    def vals(path):
        result = []
        parent, _, key = path.partition(".")
        for row in measured:
            value = (row.get(parent) or {}).get(key) if key else row.get(parent)
            if isinstance(value, (int, float)):
                result.append(float(value))
        return result
    summary = {"manifest": manifest, "completed_rows": len(rows), "valid_measured_runs": len(measured),
               "token_id_parity_all_valid": len(rows) == total and all(r.get("token_id_parity", False) for r in rows),
               "metrics": {}}
    paths = ["stats.bench.ttft_s", "stats.bench.prefill_s", "stats.bench.decode_s",
             "decode_tokens_per_second",
             "token_interval_median_ms", "token_interval_p95_ms", "wall_s",
             "model_setup_ms",
             "peak_rss_bytes", "peak_device_vram_bytes", "peak_process_cpu_percent",
             "stats.weight.gpu_hit_ratio", "stats.stream.gpu_hits", "stats.weight.gpu_misses", "stats.weight.evicted",
             "stats.stream.gpu_upload", "stats.stream.cuda_kernels", "stats.pipeline.kv_h2d",
             "stats.kv_cache.d2h", "kernel_launch_counts.cuda_total_counted",
             "transfer_bytes.total_h2d", "transfer_bytes.total_d2h"]
    for path in paths:
        data = vals(path)
        if data:
            summary["metrics"][path] = {
                "n": len(data), "median": statistics.median(data),
                "mean": statistics.fmean(data),
                "stdev_sample": statistics.stdev(data) if len(data) > 1 else None,
                "min": min(data), "max": max(data),
            }
    process_cpu, gpu_util, gpu_vram, system_ram, gpu_temp, gpu_power = [], [], [], [], [], []
    for row in measured:
        samples = row.get("samples", [])
        process_cpu.extend(float(s.get("process_cpu_percent", 0)) for s in samples
                           if isinstance(s.get("process_cpu_percent"), (int, float)))
        gpu_util.extend(float(s.get("util", 0)) for s in samples
                        if isinstance(s.get("util"), (int, float)))
        gpu_vram.extend(float(s.get("vram_bytes", 0)) for s in samples
                        if isinstance(s.get("vram_bytes"), (int, float)))
        system_ram.extend(float(s.get("system_used", 0)) for s in samples
                          if isinstance(s.get("system_used"), (int, float)))
        gpu_temp.extend(float(s.get("temp_c", 0)) for s in samples
                        if isinstance(s.get("temp_c"), (int, float)))
        gpu_power.extend(float(s.get("power_w", 0)) for s in samples
                         if isinstance(s.get("power_w"), (int, float)))
    for name, data in (("process_cpu_sample_percent", process_cpu),
                       ("device_gpu_utilization_percent", gpu_util),
                       ("device_vram_sample_bytes", gpu_vram),
                       ("system_used_ram_sample_bytes", system_ram),
                       ("gpu_temperature_sample_c", gpu_temp),
                       ("gpu_power_sample_w", gpu_power)):
        if data:
            summary["metrics"][name] = {
                "samples": len(data), "mean": statistics.fmean(data),
                "median": statistics.median(data), "max": max(data),
                "stdev_sample": statistics.stdev(data) if len(data) > 1 else None,
            }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"output_dir": str(out_dir), "valid_measured_runs": len(measured),
                      "requested_runs": args.runs, "summary": summary["metrics"]}, indent=2), flush=True)
    return 0 if len(measured) == args.runs else 1


if __name__ == "__main__":
    raise SystemExit(main())

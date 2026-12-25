"""Local Windows validation. Does not fetch or modify model files."""
import argparse
import json
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("exe", type=Path)
parser.add_argument("model", type=Path)
args = parser.parse_args()
prompt = "The capital of France is"
modes = {
    "baseline": [],
    "hybrid": ["--expert-vram-mb", "640", "--weight-cache-mb", "128",
               "--weight-stream-mb", "4", "--mtp", "4", "--kv-ram-mb", "1", "--kv-vram-mb", "1"],
}
rows = []
for index in range(4):
    for mode in (list(modes) if index % 2 == 0 else list(reversed(modes))):
        with tempfile.TemporaryDirectory(dir="build") as cache:
            flags = modes[mode]
            cmd = [str(args.exe.resolve()), "--experimental-cpu", "-m", str(args.model),
                   "-t", "6", "-p", prompt, "-n", "16", *flags]
            if flags:
                cmd += ["--flash-kv-dir", cache]
            start = time.perf_counter()
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=True)
            elapsed = time.perf_counter() - start
            print(index, mode, elapsed, flush=True)
            rows.append(dict(index=index, mode=mode, seconds=elapsed, output=result.stdout,
                             counters=result.stderr, options=flags))
            assert result.stdout == rows[0]["output"] and result.stdout.strip()
report = dict(model=args.model.name, prompt=prompt, token_limit=16, threads=6,
              warmup_index=0, runs=rows)
for mode in modes:
    report[mode] = statistics.median(r["seconds"] for r in rows if r["index"] and r["mode"] == mode)
print(report["baseline"], report["hybrid"])
Path("benchmarks/hybrid_local.json").write_text(json.dumps(report, indent=2), encoding="utf8")

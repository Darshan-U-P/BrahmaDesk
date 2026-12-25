"""Synthetic packed expert pressure comparison. Run at engine root with a new JSONL path."""
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path("tests").resolve()))
from native_hybrid import fixture

with tempfile.TemporaryDirectory(dir="build/fw11") as folder, Path(sys.argv[1]).open("x") as log:
    for width in (256, 320, 512):
        path = Path(folder) / "packed.gguf"
        fixture(path, False, heads=False, quant=True, n=width)
        reference = None
        for version, mode in (("v11", "sync"), ("v10", "full"), ("v11", "full")):
            binary = Path("build/fw11") / (version+".exe")
            args = ["--experimental-cpu", "-m", str(path), "--token-ids", "0,1,1,0", "-n", "7",
                    "--trace-logits", "--weight-stream-mb", "1", "--weight-cache-mb", "1",
                    "--expert-vram-mb", "2", "--flash-weight", mode, "--bench-flash"]
            p = subprocess.run([binary, *args], capture_output=True, text=True, timeout=90)
            if p.returncode:
                raise RuntimeError(p.stderr)
            trace = (p.stdout, re.findall(r"^logits .*$", p.stderr, re.M))
            if reference is None:
                reference = trace
            assert trace[1] and trace == reference
            stats = {k:float(v) for k,v in re.findall(r"(\w+)=([0-9.e+-]+)", p.stderr)}
            assert stats["gpu_peak_cached"] + stats["scratch"] <= 2 << 20 and stats["cuda_kernels"]
            print(json.dumps(dict(width=width, version=version, mode=mode, flags=args, stats=stats,
                sha256=hashlib.sha256(binary.read_bytes()).hexdigest(), stderr=p.stderr, output=p.stdout)),
                file=log, flush=True)
            print(width, version, mode, *(int(stats[k]) for k in ("gpu_hits","evicted","gpu_upload")))

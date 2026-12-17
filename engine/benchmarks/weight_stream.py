"""Opt-in Windows native streaming smoke. No downloads or external model runtimes."""
import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time


class Memory(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("faults", ctypes.c_uint32)] + [
        (name, ctypes.c_size_t) for name in
        ("peak_ws", "ws", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "commit", "peak_commit")
    ]


def gpu_used():
    if not shutil.which("nvidia-smi"):
        return None
    result = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True)
    if not result.returncode and result.stdout.strip():
        return int(result.stdout.splitlines()[0])
    return None


def run(args):
    model = args.model.resolve(strict=True)
    command = [str(args.exe.resolve(strict=True)), "-m", str(model), "-c", "128", "-t", "4",
               "-p", args.prompt, "-n", str(args.tokens), "--load-mode", "cpu+ram+ssd+gpu",
               "-ngl", str(args.layers), "--weight-stream-mb", str(args.staging)]
    if args.cache:
        command += ["--weight-cache-mb", str(args.cache)]
    if args.cuda:
        command += ["--weight-stream-cuda"]
    if args.flash:
        command += ["--flash-kv", "--flash-kv-dir", str(model.parent / "flashkv_stream"),
                    "--flash-kv-vram-mb", "64", "--flash-kv-ram-mb", "128"]
    report = dict(command=command, model_bytes=model.stat().st_size)
    if args.sha256:
        with model.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != args.sha256.lower():
            raise ValueError("Checkpoint SHA-256 mismatch")
        report["sha256"] = digest
    memory = Memory()
    memory.size = ctypes.sizeof(memory)
    gpu = []
    with tempfile.TemporaryDirectory(dir=model.parent) as tmp:
        trace = Path(tmp) / "logits.bin"
        env = dict(os.environ, BHRAMA_EVAL_COUNT=str(args.tokens), BHRAMA_EVAL_LOGITS=str(trace))
        for key in ("BHRAMA_EVAL_TEXT", "BHRAMA_CHECK_PREFILL", "BHRAMA_METRICS"):
            env.pop(key, None)
        start = time.perf_counter()
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env) as p:
            handle = ctypes.c_void_p(int(p._handle))
            while True:
                used = gpu_used()
                if used is not None:
                    gpu.append(used)
                try:
                    stdout, stderr = p.communicate(timeout=1)
                    break
                except subprocess.TimeoutExpired:
                    continue
            if not ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(memory), memory.size):
                raise ctypes.WinError()
            report.update(exit_code=p.returncode, wall_seconds=time.perf_counter()-start,
                          peak_process_working_set=memory.peak_ws, peak_process_commit=memory.peak_commit,
                          device_used_mib_max=max(gpu, default=None), gpu_samples=len(gpu),
                          output=stdout.decode(errors="replace"), log=stderr.decode(errors="replace"))
        if trace.exists():
            data = trace.read_bytes()
            if data and len(data) % (4*args.tokens) == 0:
                width = len(data)//(4*args.tokens)-1
                vectors = struct.iter_unpack("<i%df" % width, data)
                report.update(vocab=width, logits_sha256=hashlib.sha256(data).hexdigest(),
                              finite_logits=width > 0 and all(math.isfinite(x) for row in vectors for x in row[1:]))
    print(json.dumps(report, indent=2))
    if (report["exit_code"] or not report.get("finite_logits") or
            "WEIGHT_STREAM" not in report["log"] or not report["output"].strip()):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--exe", type=Path, default=Path("build/phase14_cuda/Release/BhramaEngine.exe"))
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--tokens", type=int, default=2)
    parser.add_argument("--staging", type=int, default=32)
    parser.add_argument("--cache", type=int, default=0)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--flash", action="store_true")
    parser.add_argument("--sha256")
    args = parser.parse_args()
    if args.tokens < 1 or args.tokens > 127:
        parser.error("Choose 1 through 127 generated tokens")
    run(args)

"""Native streamed FFN comparison. Run from engine root, no downloads."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

exe = Path("build/phase14_cuda/Release/BhramaEngine.exe").resolve()
model = Path("D:/model/Llama-3.2-1B-Instruct-Q4_K_M.gguf")
modes = "sync pinned async both predict residency full".split()
reference = None
with Path(sys.argv[1]).open("x", encoding="utf8") as log:
    for pair in range(1 + int(sys.argv[2])):
        order = modes[pair:] + modes[:pair]
        for mode in (order[::-1] if pair % 2 else order):
            flags = ["--experimental-cpu", "-m", str(model), "-p", "The capital of France is",
                     "-n", "16", "-t", "6", "--weight-stream-mb", "4", "--weight-cache-mb", "128",
                     "--expert-vram-mb", "256", "--kv-ram-mb", "1", "--kv-vram-mb", "1", "--mtp", "1",
                     "--kv-prefetch", "on", "--bench-flash", "--flash-weight", mode]
            gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free,power.draw,temperature.gpu,utilization.gpu",
                                           "--format=csv,noheader,nounits"], text=True).strip()
            with tempfile.TemporaryDirectory(dir="build/fw1") as folder:
                start = time.perf_counter()
                result = subprocess.run([exe, *flags, "--flash-kv-dir", folder], capture_output=True,
                                        timeout=240, text=True)
                wall = time.perf_counter() - start
            err = result.stderr
            if result.returncode:
                raise RuntimeError(err)
            stats = {k:float(v) for k,v in re.findall(r"(\w+)=([0-9.e+-]+)",err)}
            trace = re.search(r"trace eos=.*",err)[0]
            intervals = list(map(float,re.search("interval_ms (.*)",err)[1].split()))
            if reference is None:
                reference = trace, result.stdout
            if reference != (trace, result.stdout) or len(intervals)!=15 or stats["generated"] != 16:
                raise RuntimeError((trace,result.stdout))
            if (not stats["event_path"] or not stats["cuda_kernels"] or stats["failed_reads"]
                or stats["scratch"] + stats["gpu_peak_cached"] > 256*2**20 or stats["host_cached"] > 128*2**20
                or stats["pinned"] + stats["pageable"] > 4*2**20):
                raise RuntimeError(err)
            speed = 15 / stats["decode_s"]
            print(json.dumps(dict(pair=pair, mode=mode, warmup=pair==0, gpu_before=gpu, flags=flags,
                                  decode_tps=speed, output=result.stdout, trace=trace, interval_ms=intervals,
                                  wall=wall, stats=stats)), file=log, flush=True)
            print(pair, mode, round(speed,3), stats["gpu_hits"], stats["overlap_ms"], gpu, flush=True)

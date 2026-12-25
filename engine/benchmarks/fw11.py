"""Run at engine root: python benchmarks/fw11.py archive.jsonl rounds sync full old-sync old-full"""
import ctypes as ct
import hashlib
import json
import random
import re
import statistics as st
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil

class Memory(ct.Structure):
    _fields_ = [(name,ct.c_ulonglong) for name in ("total","free","used")]

class Util(ct.Structure):
    _fields_ = [("gpu",ct.c_uint),("memory",ct.c_uint)]

def check(code):
    if code:
        raise RuntimeError(f"NVML status {code}")

nv=ct.CDLL("nvml.dll")
check(nv.nvmlInit_v2())
gpu=ct.c_void_p()
check(nv.nvmlDeviceGetHandleByIndex_v2(0,ct.byref(gpu)))

def telemetry():
    mem,util,temp,power=Memory(),Util(),ct.c_uint(),ct.c_uint()
    check(nv.nvmlDeviceGetMemoryInfo(gpu,ct.byref(mem)))
    check(nv.nvmlDeviceGetUtilizationRates(gpu,ct.byref(util)))
    check(nv.nvmlDeviceGetTemperature(gpu,0,ct.byref(temp)))
    check(nv.nvmlDeviceGetPowerUsage(gpu,ct.byref(power)))
    return [mem.used,util.gpu,temp.value,power.value/1000]

def run(label, model="Llama-3.2-1B-Instruct-Q4_K_M.gguf", count=16, kv=1):
    version,mode=("v10",label[4:]) if label.startswith("old-") else ("v11",label)
    exe=Path("build/fw11/"+version+".exe").resolve()
    digest=hashlib.sha256(exe.read_bytes()).hexdigest()
    args=["--experimental-cpu","-m","D:/model/"+model,
          "-p","The capital of France is","-n",str(count),"-t","6","--weight-stream-mb","4",
          "--weight-cache-mb","128","--expert-vram-mb","256","--kv-ram-mb",str(kv),
          "--kv-vram-mb",str(kv),"--mtp","1","--kv-prefetch","on","--bench-flash","--flash-weight",mode]
    before=telemetry()
    samples=[]
    with tempfile.TemporaryDirectory(dir="build/fw11") as folder:
        start=time.perf_counter()
        with subprocess.Popen([exe,*args,"--flash-kv-dir",folder],stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE,text=True) as p:
            process=psutil.Process(p.pid)
            while True:
                try:
                    t=process.cpu_times()
                    m=process.memory_info()
                    samples.append([time.perf_counter()-start,*telemetry(),m.rss,m.peak_wset,t.user+t.system])
                except psutil.NoSuchProcess:
                    pass
                try:
                    out,err=p.communicate(timeout=.2)
                    break
                except subprocess.TimeoutExpired:
                    if time.perf_counter()-start>240:
                        p.kill()
                        raise
            wall=time.perf_counter()-start
        if p.returncode: raise RuntimeError(err)
    stats={k:float(v) for k,v in re.findall(r"(\w+)=([0-9.e+-]+)",err)}
    trace=re.search("trace eos=.*",err)[0]
    intervals=list(map(float,re.search("interval_ms (.*)",err)[1].split()))
    if (len(intervals)!=count-1 or not stats["cuda_kernels"] or not stats["event_path"] or
        stats["failed_reads"] or stats["scratch"]+stats["gpu_peak_cached"]>256*2**20 or
        stats["host_cached"]>128*2**20 or stats["pageable"]+stats["pinned"]>4*2**20):
        raise RuntimeError(err)
    return dict(mode=label,sha256=digest,flags=args,wall=wall,decode_tps=(count-1)/stats["decode_s"],output=out,
                trace=trace,interval_ms=intervals,stats=stats,stderr=err,before=before,samples=samples)

seed=11073
rng=random.Random(seed)
Path("build/fw11").mkdir(exist_ok=True)
modes=sys.argv[3:]
reference=json.loads(Path("benchmarks/flashweight_1_0.jsonl").read_text().splitlines()[0])
with Path(sys.argv[1]).open("x",encoding="utf8") as log:
    if sys.argv[2]=="stress":
        for model,count,kv in [("llama-2-7b-chat.Q2_K.gguf",4,8),("Mistral-7B-Instruct-v0.3-Q2_K.gguf",4,8),
                               ("Llama-3.2-1B-Instruct-Q4_K_M.gguf",128,1)]:
            old=run("old-full",model,count,kv)
            new=run("full",model,count,kv)
            for row in (old,new):
                print(json.dumps(dict(model=model,count=count,**row)),file=log,flush=True)
                print(model,row["mode"],row["decode_tps"],flush=True)
            if any(old[k]!=new[k] for k in ("trace","output")):raise RuntimeError(model)
        nv.nvmlShutdown()
        sys.exit(0)
    for pair in range(int(sys.argv[2])+1):
        order=rng.sample(modes,len(modes))
        for label in order:
            row=run(label)
            if any(row[k]!=reference[k] for k in ("trace","output")):raise RuntimeError(row)
            print(json.dumps(dict(pair=pair,warmup=not pair,seed=seed,**row)),file=log,flush=True)
            print(pair,label,round(row["decode_tps"],3),row["stats"]["overlap_ms"],row["before"],flush=True)
nv.nvmlShutdown()

"""Paired extension of flash_compare.py. Run at engine root. Refuse to overwrite archives."""
import json, re, statistics, subprocess, tempfile, time, sys
from pathlib import Path
exe=Path("build/phase14_cuda/Release/BhramaEngine.exe").resolve()
model=Path("D:/model/Llama-3.2-1B-Instruct-Q4_K_M.gguf")
modes=["off","fixed","adaptive","deadline","combined","full"]
dest=Path(sys.argv[1])
pairs=int(sys.argv[2])
with dest.open("x", encoding="utf8") as log:
    for budget,n in [(640,16),(640,48),(256,32)]:
        reference=None
        for pair in range(pairs+1):
            order=modes[pair:]+modes[:pair]
            for mode in (order if pair%2==0 else order[::-1]):
                with tempfile.TemporaryDirectory(dir=exe.parents[2]) as cache:
                    flags=["--experimental-cpu","-m",str(model),"-p","The capital of France is",
                           "-n",str(n),"-t","6","--weight-stream-mb","4","--weight-cache-mb","128",
                           "--expert-vram-mb",str(budget),"--kv-ram-mb","1","--kv-vram-mb","1",
                           "--mtp","1","--kv-prefetch","off" if mode=="off" else "on","--bench-flash"]
                    if mode not in ("fixed","off"):
                        flags+=["--kv-policy",mode]
                    start=time.perf_counter()
                    with subprocess.Popen([exe,*flags,"--flash-kv-dir",cache],stdout=subprocess.PIPE,stderr=subprocess.PIPE) as p:
                        first=p.stdout.read(1)
                        ttft=time.perf_counter()-start
                        out,err=p.communicate(timeout=240)
                        wall=time.perf_counter()-start
                    output=(first+out).decode()
                    err=err.decode()
                    stats={k:float(v) for k,v in re.findall(r"(\w+)=([0-9.e+-]+)",err)}
                    if p.returncode or stats["generated"]!=n or not stats["restorations"] or not stats["cuda_kernels"]:
                        raise RuntimeError(err)
                    trace=re.search("trace eos=.*",err)[0]
                    intervals=list(map(float,re.search("interval_ms (.*)",err)[1].split()))
                    if reference is None:
                        reference=(trace,output)
                    if reference!=(trace,output) or len(intervals)!=n-1 or stats["failed_reads"] or stats["failed"]:
                        raise RuntimeError((err,output))
                    speed=(n-1)/stats["decode_s"]
                    row=dict(budget=budget,n=n,pair=pair,warmup=not pair,mode=mode,flags=flags,ttft=ttft,
                             wall=wall,decode_tps=speed,trace=trace,interval_ms=intervals,output=output,stats=stats)
                    print(json.dumps(row),file=log,flush=True)
                    print(budget,n,pair,mode,round(speed,3),stats["accepted"],stats["horizon_max"],flush=True)

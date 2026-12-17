"""One continuous native exact-attention run, no model reload between sizes."""
from pathlib import Path
import os, time, subprocess, json, hashlib, urllib.request
from cpu_thread_sweep import strict_benchmark as bench

out=Path("benchmarks/verification")/time.strftime("%Y%m%d_%H%M%S")
out.mkdir(parents=True)
print(out,flush=True)
port=bench.free_port()
exe=Path("BhramaEngine.exe").resolve()
args=[str(exe),"-m",str(bench.DEFAULT_MODEL),"--port",str(port),
      "-c","12352","-t","8","--attention-backend","cuda","--flash-kv","--flash-kv-dir",
      str(out/"cache"),"--flash-kv-vram-mb","896","--kv-prefetch","off","--kv-selection","exact",
      "--kv-selection-stats","--prefill-mode","auto","--prefill-stats","--prefill-chunk-size","64"]
log=out/"server.log"
rows=[]
def request(name,text,n):
    body=dict(model="qwen",messages=[dict(role="user",content=text)],temperature=0,max_tokens=n,stream=True)
    payload=json.dumps(body).encode()
    req=urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",payload,{"Content-Type":"application/json"})
    start=time.time()
    with urllib.request.urlopen(req,timeout=7200) as response:
        data=response.read()
    end=time.time()
    assert data.count(b'"content":')==n and b'[DONE]' in data
    lines=log.read_text().splitlines()
    def stats(tag):
        last=next(l for l in reversed(lines) if l.startswith(tag+' '))
        return {k:float(v) for k,v in (w.split('=') for w in last.split()[1:])}
    r=dict(name=name,start=start,end=end,request=hashlib.sha256(payload).hexdigest(),
           digest=hashlib.sha256(data).hexdigest(),n=n,**stats("METRICS"),**stats("SELECTION"),**stats("PREFILL"))
    assert r["skipped"]==0 and r["direct"]==36*(r["prompt"]+n)
    rows.append(r)
    (out/"rows.json").write_text(json.dumps(rows,indent=2))
    print(name,r["length"],r["prompt"],round(end-start,2),r["digest"][:8],flush=True)
    time.sleep(1.5)
    return r

with log.open("w") as server,(out/"gpu.csv").open("w") as gpu,(out/"process.csv").open("w") as mem:
    sampler=subprocess.Popen(["nvidia-smi","--query-gpu=timestamp,memory.used,temperature.gpu,power.draw,clocks.sm,pstate",
                              "--format=csv,noheader,nounits","-lms","250"],stdout=gpu)
    time.sleep(1)
    proc=subprocess.Popen(args,stdout=server,stderr=subprocess.STDOUT,env=dict(os.environ,BHRAMA_METRICS="1"))
    (out/"config.json").write_text(json.dumps(dict(pid=proc.pid,args=args,exe_sha256=hashlib.sha256(exe.read_bytes()).hexdigest()),indent=2))
    counter=None
    try:
        bench.wait_health(port,proc)
        assert "gpu_layers=36/36" in log.read_text()
        ps=r"""$ErrorActionPreference='Stop'
Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -Continuous -SampleInterval 1 | ForEach-Object {
 $v=$_.CounterSamples|Where-Object InstanceName -like 'pid_PIDNUMBER_*'|Measure-Object CookedValue -Sum
 Write-Output "$([DateTimeOffset]::Now.ToUnixTimeMilliseconds()),$($v.Sum)"
}""".replace("PIDNUMBER",str(proc.pid))
        counter=subprocess.Popen(["powershell.exe","-NoProfile","-Command",ps],stdout=mem,creationflags=subprocess.CREATE_NO_WINDOW)
        time.sleep(3)
        suffix="\n"+bench.PROMPT
        base=int(request("warm"," a"*4+suffix,8)["length"])-4
        for i,length in enumerate([4096,8192,10240,12288,8192,12288]):
            for j in range(5 if i in (1,2,3) else 2):
                row=request(f"{i}_{length}_{j}"," a"*(length-base)+suffix,12)
                assert row["length"]==length
    finally:
        bench.stop_engine(proc)
        time.sleep(3)
        for child in (counter,sampler):
            if child: bench.stop_engine(child)


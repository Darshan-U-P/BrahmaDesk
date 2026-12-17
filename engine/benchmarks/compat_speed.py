"""Compare native decode using EXE and optional LENGTHS, TRACE environment variables."""
import json, os, subprocess, sys, time, urllib.request, hashlib, statistics
from pathlib import Path
from cpu_thread_sweep import strict_benchmark as bench

out = Path("build/speed") / time.strftime("%Y%m%d_%H%M%S")
out.mkdir(parents=True)
print(out,flush=True)
rows=[]
for mode in sys.argv[1:] or ["batch"]:
    raw=out/mode
    raw.mkdir()
    port=bench.free_port()
    args=[os.environ.get("EXE","build/phase14_cuda/Release/BhramaEngine.exe"),"-m",str(bench.DEFAULT_MODEL),
          "--port",str(port),"-c","8256","-t","8","--load-mode","cpu" if mode=="cpu" else "auto",
          "--attention-backend","cpu" if mode in ("cpu","hybrid") else "cuda"]
    if mode not in ("cpu","hybrid"):
        args+=["--flash-kv","--flash-kv-dir",str(raw/"cache"),"--kv-prefetch-stats",
               "--flash-kv-vram-mb","6" if mode.startswith(("pressure","spill")) else "640",
               "--kv-prefetch","on" if mode.endswith("on") else "off"]
    if mode.startswith("spill"):
        args += ["--flash-kv-ram-mb","1","--flash-kv-vram-mb","1"]
    args+=["--prefill-mode","reference" if mode=="reference" else "auto","--prefill-stats",
           "--prefill-chunk-size","17" if mode=="chunk" else "64"]
    (raw/"args.json").write_text(json.dumps(args))
    log=raw/"server.log"
    with log.open("w") as server,(raw/"gpu.csv").open("w") as samples:
        sampler=subprocess.Popen(["nvidia-smi","--query-gpu=timestamp,memory.used,temperature.gpu",
                                  "--format=csv,noheader,nounits","-lms","500"],stdout=samples)
        proc=subprocess.Popen(args,stdout=server,stderr=subprocess.STDOUT,env=dict(os.environ,BHRAMA_METRICS="1",BHRAMA_EVAL_LOGITS=str(raw/"trace.bin"),BHRAMA_EVAL_COUNT="8" if os.getenv("TRACE") else "0"))
        try:
            bench.wait_health(port,proc)
            assert ("gpu_layers=0/36" if mode=="cpu" else "gpu_layers=36/36") in log.read_text()
            def request(name,prompt,n):
                body={"model":"qwen","messages":[{"role":"user","content":prompt}],
                      "temperature":0,"max_tokens":n,"stream":True}
                (raw/(name+".json")).write_text(json.dumps(body))
                req=urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
                times=[]
                start=time.perf_counter()
                path=raw/(name+".sse")
                with urllib.request.urlopen(req,timeout=14400) as response,path.open("wb") as f:
                    for line in response:
                        f.write(line)
                        if b'"content":' in line: times.append(time.perf_counter())
                end=time.perf_counter()
                assert len(times)==n and b"[DONE]" in path.read_bytes(),name
                lines=log.read_text().splitlines()
                def metrics(tag):
                    match=[l for l in lines if l.startswith(tag+" ")]
                    return {k:float(v) for k,v in (field.split("=") for field in match[-1].split()[1:])} if match else {}
                return dict(metrics("METRICS"),profile=metrics("PROFILE"),elapsed=end-start,batch=metrics("PREFILL"),prefetch=metrics("PREFETCH"),ttft=times[0]-start,
                            tps=(n-1)/(end-times[0]),ram=bench.process_stats(proc.pid)[0],
                            digest=hashlib.sha256(path.read_bytes()).hexdigest())
            suffix="\n"+bench.PROMPT
            base=request("warm"," a"*4+suffix,8)["length"]-4
            lengths = [128] if mode.startswith(("pressure","spill")) or mode=="cpu" else [128,512,1024,2048]
            if os.environ.get("LENGTHS"):
                lengths = list(map(int,os.environ["LENGTHS"].split(",")))
            for length in lengths:
                group=[]
                prompt=" a"*int(length-base)+suffix
                for rep in range(int(os.getenv("REPS","5"))):
                    r=request(f"{length}_{rep}",prompt,12)
                    assert r["length"]==length,r
                    if mode not in ("hybrid","cpu"): assert r["direct"]==36*(r["prompt"]+12),r
                    r.update(mode=mode,rep=rep)
                    rows.append(r)
                    group.append(r)
                    (out/"rows.json").write_text(json.dumps(rows,indent=2))
                    print(mode,length,rep,round(r["tps"],3),r["digest"][:9],flush=True)
                rates=[r["tps"] for r in group]
                group[0]["summary"]=dict(mean=statistics.mean(rates),median=statistics.median(rates),
                    variance=statistics.pvariance(rates),vram=max(float(x.split(",")[1]) for x in
                    (raw/"gpu.csv").read_text().splitlines() if x.count(",")==2))
                (out/"rows.json").write_text(json.dumps(rows,indent=2))
                if os.getenv("TRACE"):
                    request(f"{length}_trace",prompt,8)
                    (raw/"trace.bin").replace(raw/(str(length)+".bin"))
        finally:
            bench.stop_engine(proc)
            bench.stop_engine(sampler)

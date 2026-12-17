"""Prefill HTTP sweep. Run from engine root. Supply modes as positional arguments."""
import json, os, subprocess, sys, time, urllib.request, hashlib, statistics
from pathlib import Path
from cpu_thread_sweep import strict_benchmark as bench

# Small held-out prose probes. Each prompt asks for a passage-specific continuation.
probes=[
    ("Why do tides vary during a lunar month?",
     "The Moon and the Sun both exert gravitational forces on the oceans. When they line up with Earth, their effects reinforce one another, producing larger tidal ranges."),
    ("How does a public library lend a book?",
     "A reader brings the book and a library card to the desk. The librarian scans both barcodes and records the date when the book should be returned."),
    ("Describe a simple experiment to measure the rate of evaporation.",
     "Fill two identical shallow dishes with equal volumes of water. Place one dish in a sunny location and the other in the shade. Measure the remaining water each day."),
    ("How do honeybees tell other bees where to find food?",
     "A worker bee returns to the hive and performs a dance on the honeycomb. The direction and duration of each movement convey information about the location of the flowers.")]
out = Path("benchmarks/step12_runs") / time.strftime("%Y%m%d_%H%M%S")
out.mkdir(parents=True)
print(out,flush=True)
rows=[]
for mode in sys.argv[1:] or ["legacy","off","on","cpu","pressure_off","pressure_on"]:
    raw=out/mode
    raw.mkdir()
    port=bench.free_port()
    args=["build_step8_cuda/Release/BhramaEngine.exe","-m",str(bench.DEFAULT_MODEL),
          "--port",str(port),"-c","8256","-t","8","--load-mode","cpu" if mode=="cpu" else "auto",
          "--attention-backend","cpu" if mode in ("cpu","legacy") else "cuda"]
    if mode not in ("cpu","legacy"):
        args+=["--flash-kv","--flash-kv-dir",str(raw/"cache"),"--kv-prefetch-stats",
               "--flash-kv-vram-mb","6" if mode.startswith(("pressure","spill")) else "640",
               "--kv-prefetch","on" if mode.endswith("on") else "off"]
    if mode.startswith("spill"):
        args += ["--flash-kv-ram-mb","1","--flash-kv-vram-mb","1"]
    args+=["--prefill-mode","reference" if mode=="reference" else "auto","--prefill-stats",
           "--prefill-chunk-size","17" if mode=="chunk" else "64"]
    args+=["--kv-block-size",os.getenv("BLOCK","16")]
    if os.getenv("SELECT"):
        args+=["--kv-selection",os.environ["SELECT"],"--kv-selection-stats","--kv-selection-recent-window","16",
               "--kv-selection-percent",os.getenv("PERCENT","50")]
    env=dict(os.environ,BHRAMA_METRICS="1")
    if os.getenv("EVAL"):
        env.update(BHRAMA_EVAL_COUNT="24",BHRAMA_EVAL_LOGITS=str(raw/"trace.bin"),
                   BHRAMA_EVAL_TEXT="The operating system loads the program into memory and sets the instruction pointer to the entry point. The processor fetches the next instruction. It decodes the instruction and reads the operands from registers.")
    if os.getenv("PROBE"):
        question,continuation=probes[int(os.environ["PROBE"])]
        env.update(BHRAMA_EVAL_COUNT="24",BHRAMA_EVAL_LOGITS=str(raw/"trace.bin"),BHRAMA_EVAL_TEXT=continuation)
    (raw/"args.json").write_text(json.dumps(args))
    log=raw/"server.log"
    with log.open("w") as server,(raw/"gpu.csv").open("w") as samples:
        sampler=subprocess.Popen(["nvidia-smi","--query-gpu=timestamp,memory.used,temperature.gpu",
                                  "--format=csv,noheader,nounits","-lms","500"],stdout=samples)
        proc=subprocess.Popen(args,stdout=server,stderr=subprocess.STDOUT,env=env)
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
                assert (len(times)==n or name.startswith("task")) and b"[DONE]" in path.read_bytes(),name
                lines=log.read_text().splitlines()
                def metrics(tag):
                    match=[l for l in lines if l.startswith(tag+" ")]
                    return {k:float(v) for k,v in (field.split("=") for field in match[-1].split()[1:])} if match else {}
                return dict(metrics("METRICS"),selection=metrics("SELECTION"),profile=metrics("PROFILE"),elapsed=end-start,batch=metrics("PREFILL"),prefetch=metrics("PREFETCH"),ttft=times[0]-start,
                            tps=(len(times)-1)/(end-times[0]),ram=bench.process_stats(proc.pid)[0],
                            digest=hashlib.sha256(path.read_bytes()).hexdigest())
            if os.getenv("PROBE"):
                r=request("passage","Write a paragraph for a science and culture magazine for young readers. Assume the reader is curious but has no technical training. Avoid jargon and use familiar objects to explain new ideas. Start with a direct answer and follow with enough detail for a reader to understand how the process works. Use full sentences and a calm, factual tone. Do not include headings, lists or introductory remarks. Keep the paragraph focused on the following question. "+question,24)
                (raw/"probe.json").write_text(json.dumps(r,indent=2))
                continue
            if os.getenv("TASKS"):
                tasks=[
                    ("The archive code is LEMON. ", "Repeat the archive code. Output only the word.", "LEMON"),
                    ("The blue crate contains 37 apples. ", "How many apples are in the blue crate? Answer with digits only.", "37"),
                    ("Use standard arithmetic. ", "Calculate 17 plus 25. Give just the number.", "42"),
                    ("Remember that Ada moved to Lisbon. ", "Which city did Ada move to? Give only the name.", "Lisbon")]
                scores=[]
                for i,(fact,question,answer) in enumerate(tasks):
                    prompt=fact+"Data: "+" a"*460+"\n"+question
                    for j in range(2):
                        name=f"task{i}_{j}"
                        r=request(name,prompt,12)
                        lines=(raw/(name+".sse")).read_text(encoding="utf8").splitlines()
                        response="".join(json.loads(line[6:])["choices"][0]["delta"]["content"] for line in lines if '"content":' in line)
                        scores.append(dict(length=r["length"],expected=answer,output=response,match=response.strip().strip(".").casefold()==answer.casefold()))
                (raw/"tasks.json").write_text(json.dumps(scores,indent=2))
                print(mode,sum(r["match"] for r in scores),flush=True)
                continue
            suffix="\n"+bench.PROMPT
            base=48 if os.getenv("COLD") else request("warm"," a"*4+suffix,8)["length"]-4
            lengths = [128] if mode.startswith(("pressure","spill")) or mode=="cpu" else [128,512,1024,2048,4096,8192]
            if os.environ.get("STEP12_LENGTHS"):
                lengths = list(map(int,os.environ["STEP12_LENGTHS"].split(",")))
            for length in lengths:
                group=[]
                prompt=" a"*int(length-base)+suffix
                for rep in range(int(os.getenv("REPS","5"))):
                    r=request(f"{length}_{rep}",prompt,12)
                    assert r["length"]==length,r
                    if mode not in ("legacy","cpu"): assert r["direct"]==36*(r["prompt"]+12),r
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
                if os.getenv("EVAL"):
                    sample=request(f"{length}_teacher",prompt,24)
                    assert sample["length"]==length
                    (raw/"trace.bin").replace(raw/(str(length)+".bin"))
        finally:
            bench.stop_engine(proc)
            bench.stop_engine(sampler)

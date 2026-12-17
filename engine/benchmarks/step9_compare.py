"""Matched Windows benchmark. Run from the engine directory."""
import os
import subprocess
import json
import time
from pathlib import Path
from statistics import mean, median, stdev
from cpu_thread_sweep import strict_benchmark as bench

out = Path("benchmarks/step9_runs") / time.strftime("%Y%m%d_%H%M%S")
out.mkdir(parents=True)
print(out, flush=True)
rows = []
for mode in ("cpu8", "hybrid", "flash_cpu", "resident"):
    raw = out / mode
    raw.mkdir()
    port = bench.free_port()
    args = ["build_step8_cuda/Release/BhramaEngine.exe","-m",str(bench.DEFAULT_MODEL),
            "--host","127.0.0.1","--port",str(port),"-c","512","-t","8",
            "-ngl","0" if mode=="cpu8" else "-1","--load-mode","cpu" if mode=="cpu8" else "auto",
            "--attention-backend","cuda" if mode=="resident" else "cpu"]
    if mode in ("flash_cpu","resident"):
        args += ["--flash-kv","--flash-kv-dir",str(raw/"cache")]
    (raw/"args.json").write_text(json.dumps(args))
    log = raw/"server.log"
    with log.open("w") as server, (raw/"gpu.csv").open("w") as samples:
        sampler = subprocess.Popen(["nvidia-smi","--query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu",
                                    "--format=csv,noheader,nounits","-lms","250"],stdout=samples)
        proc = subprocess.Popen(args,stdout=server,stderr=subprocess.STDOUT,env=dict(os.environ,BHRAMA_METRICS="1"))
        try:
            startup = bench.wait_health(port,proc)
            assert ("gpu_layers=0/36" if mode=="cpu8" else "gpu_layers=36/36") in log.read_text()
            def request(name,prompt,n):
                result = bench.request_once(port,proc,raw,name,prompt,n)
                assert result["request_exit_code"]==0 and result["generated_tokens"]==n,result
                return result
            warm = request("warm","Warmup request. "+bench.PROMPT,16)
            for i in range(1,6):
                if i>1:
                    request(f"reset{i}",f"Cache reset {i-1}. Reply with one word.",1)
                _,cpu = bench.process_stats(proc.pid)
                result = request(f"run{i}",bench.PROMPT,64)
                row = bench.make_row(mode,8,i,result,startup,warm["generation_s"],cpu)
                lines = [l for l in log.read_text().splitlines() if l.startswith("METRICS ")]
                assert len(lines)==2*i,lines
                row.update({k:float(v) for k,v in (f.split("=") for f in lines[-1].split()[1:])})
                row["prompt_tps"] = row["prompt"]/row["prompt_s"]
                row["attention_ms_per_layer"] = row["attention_ms"]/(36*(row["prompt"]+64))
                if mode=="resident":
                    assert row["direct"]==36*(row["prompt"]+64)
                rows.append(row)
                bench.write_csv(out/"runs.csv",rows)
                (out/"metrics.json").write_text(json.dumps(rows,indent=2))
                print(mode,i,row["decode_tok_s"],row["direct"],flush=True)
        finally:
            bench.stop_engine(proc)
            bench.stop_engine(sampler)
    group = rows[-5:]
    gpu = [l.split(",") for l in (raw/"gpu.csv").read_text().splitlines() if l.count(",")==3]
    rates = [r["decode_tok_s"] for r in group]
    summary = {k:mean(r[k] for r in group) for k in ("decode_tok_s","ttft_s","prompt_tps","h2d","d2h",
               "attention_ms_per_layer","staging_ms","hits","lookups","reads","writes","direct")}
    summary.update(median=median(rates),sd=stdev(rates),ram=max(r["peak_ram_mb"] for r in group),
                   vram=max(float(g[1]) for g in gpu),gpu=max(float(g[2]) for g in gpu))
    (raw/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)

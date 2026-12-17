import json, statistics as st, csv, sys
from pathlib import Path
root=Path("benchmarks/step11_runs")
def load(p): return json.loads((p/"rows.json").read_text())
baseline=Path("benchmarks/step10_runs/20261217_042601")
old=load(baseline)
ref={int(r["length"]):r["digest"] for r in old if r["mode"]=="off"}
records=[]
def summarize(path,rows,name):
    for length in sorted(set(int(r["length"]) for r in rows)):
        group=[r for r in rows if r["length"]==length]
        first=group[0]
        mode=first["mode"]
        vram=0 if name.startswith("cold_") else max([float(x.split(",")[1]) for x in (path/mode/"gpu.csv").read_text().splitlines() if x.count(",")==2] or [0])
        if name.startswith("cold_"): vram=max(r["peak_gpu"] for r in group)
        data=dict(mode=name,length=length,n=len(group),match=sum(r["digest"]==ref[length] for r in group),
                  peak_ram=max(r["ram"] for r in group),run_peak_mib=vram)
        for key,f in dict(prompt=lambda r:r["prompt"],pps=lambda r:r["prompt"]/r["prompt_s"],
                          seconds=lambda r:r["prompt_s"],ttft=lambda r:r["ttft"],total=lambda r:r.get("elapsed",r["ttft"]+11/r["tps"]),
                          decode=lambda r:r["tps"],h2d=lambda r:r["h2d"],d2h=lambda r:r["d2h"],
                          write_ms=lambda r:r.get("batch",{}).get("kv_write_ms",""),
                          attn_kernel_ms=lambda r:r.get("batch",{}).get("attention_kernel_ms","")).items():
            data[key]=f(first)
            for label,g in [("all",group),("cached",[r for r in group if not r["prompt"]])]:
                if not g or key not in ("ttft","seconds","total","decode","pps") or (key=="pps" and any(not r["prompt"] for r in g)): continue
                vals=list(map(f,g))
                for fn in [st.mean,st.median,st.pstdev]:
                    data[label+"_"+key+"_"+fn.__name__]=fn(vals)
        records.append(data)
for mode in ["off","cpu"]:summarize(baseline,[r for r in old if r["mode"]==mode],"old_"+mode)
cold={}
for arg in sys.argv[1:]:
    path=root/arg
    rows=load(path)
    for mode in sorted(set(r["mode"] for r in rows)):
        subset=[r for r in rows if r["mode"]==mode]
        if subset[0]["prompt"]==subset[0]["length"]:
            for r in subset: r["peak_gpu"]=r["summary"]["vram"]
            cold.setdefault(mode,[]).extend(subset)
        else:summarize(path,subset,mode)
for mode,rows in cold.items():summarize(path,rows,"cold_"+mode)
with (root/"summary.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in records for k in r)))
    w.writeheader();w.writerows(records)
for r in records: print(r["mode"],r["length"],r["match"],*(round(r[k],3) for k in ("pps","seconds","ttft","all_decode_mean","run_peak_mib","peak_ram")))

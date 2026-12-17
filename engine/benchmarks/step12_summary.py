from pathlib import Path
import json, statistics as st, csv, numpy as np, sys
root=Path("benchmarks/step12_runs")
perf=[];quality=[]
def read(p): return json.loads(p.read_text())
def trace(path):
    m=np.fromfile(path,np.float32).reshape(24,151937)
    ids=m[:,0].view(np.int32)
    assert np.all(ids>=0) and np.isfinite(m).all()
    x=m[:,1:].astype(float)
    x-=x.max(1,keepdims=True)
    logs=x-np.log(np.exp(x).sum(1,keepdims=True))
    return m[:,1:],logs,ids
def pieces(path):
    return [json.loads(line[6:])["choices"][0]["delta"]["content"] for line in path.read_text(encoding="utf8").splitlines() if '"content":' in line]
ref=next(p.parent for p in sorted(root.glob("*/exact/8192.bin")))
for run in sorted(root.glob("2026*")):
    if run.name<ref.parent.name or not (run/"rows.json").exists(): continue
    rows=read(run/"rows.json")
    for mode in sorted(set(r["mode"] for r in rows)):
        path=run/mode
        for length in sorted(set(int(r["length"]) for r in rows if r["mode"]==mode)):
            group=[r for r in rows if r["mode"]==mode and r["length"]==length]
            if len(group)!=5: continue
            first=group[0]
            assert len(set(r["digest"] for r in group))==1
            record=dict(run=run.name,mode=mode,length=length,new=first["prompt"],pps=first["prompt"]/first["prompt_s"],
                        extension_s=first["prompt_s"],first_ttft=first["ttft"],first_total=first["elapsed"],
                        first_selection_ms=first["selection"]["selection_ms"],peak_mib=first["summary"]["vram"],
                        peak_ram=max(r["ram"] for r in group))
            for label,g in [("all",group),("hit",group[1:])]:
                for key in ["tps","ttft","elapsed","attention_ms","h2d","d2h","lookups","hits","skipped","blocks","kv_bytes","selection_ms","ssd_payload"]:
                    vals=[dict(r,**r["selection"])[key] for r in g]
                    for fn in [st.mean,st.median,st.pvariance]:
                        record[label+"_"+key+"_"+fn.__name__]=fn(vals)
            pf=group[-1]["prefetch"]
            record.update(prefetch_useful=pf["useful"],prefetch_queued=pf["queued"],prefetch_read=pf["read_bytes"],
                          cached_hit_rate=record["hit_hits_mean"]/max(1,record["hit_lookups_mean"]),
                          cached_ssd_bytes=record["hit_ssd_payload_mean"]+(pf["read_bytes"]-first["prefetch"]["read_bytes"])/4)
            perf.append(record)
            file=path/f"{length}.bin"
            if not file.exists(): continue
            x,a,ids=trace(ref/file.name);y,b,targets=trace(file)
            assert np.array_equal(ids,targets)
            e=abs(x-y)
            exact=pieces(ref/f"{length}_0.sse");out=pieces(path/f"{length}_0.sse")
            quality.append(dict(mode=mode,length=length,max=float(e.max()),mae=float(e.mean()),KL=float((np.exp(a)*(a-b)).sum(1).mean()),
                greedy=float((a[1:].argmax(1)==b[1:].argmax(1)).mean()),first_max=float(e[0].max()),
                ppl=float(np.exp(-b[np.arange(24),ids].mean())),pieces=sum(u==v for u,v in zip(exact,out)),identical=out==exact))
for name,table in [("performance",perf),("quality",quality)]:
    if table:
        with (root/(name+".csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]))
            w.writeheader();w.writerows(table)
probes=[]
for mode in ["exact","recent","importance","hybrid","hybrid25"]:
    losses=[]
    for i in range(4):
        paths=sorted(root.glob(f"*/probe{i}{mode}/trace.bin"))
        if not paths: continue
        p=paths[-1]
        _,logp,ids=trace(p)
        target=trace(sorted(root.glob(f"*/probe{i}exact/trace.bin"))[-1])[2]
        assert np.array_equal(ids,target)
        loss=-logp[np.arange(24),ids]
        losses.extend(loss)
        probes.append(dict(mode=mode,probe=i,length=read(p.parent/"probe.json")["length"],ppl=float(np.exp(loss.mean()))))
    if losses: print(mode,len(losses),round(float(np.exp(np.mean(losses))),3))
(root/"probes.json").write_text(json.dumps(probes,indent=2))

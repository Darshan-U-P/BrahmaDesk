"""Summarize only complete, matched desktop requests. Keep failures visible."""
import argparse
import csv
import json
import math
import statistics as stats
from pathlib import Path

GIB = 1024**3


def records(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s]


def save(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k:round(v,6) if isinstance(v,float) else v for k,v in row.items()})


def nearest95(values):
    return sorted(values)[math.ceil(.95*len(values))-1]


def collect(path):
    start = json.loads((path/"startup.json").read_text())
    events = iter(records(path/"engine.jsonl"))
    load = next(events)
    assert load["gpu_layers"] == 20 and start["tokens"] > 0
    for r in records(path/"results.jsonl"):
        q = next(events)
        assert r["pid"] == start["pid"] and q["input"] == q["prompt_tokens"] <= 2048
        uncached = q["input"]-q["prefix"]
        row = dict(series=path.name, case=r["case"], status=r["status"], **q, uncached=uncached,
                   ready_s=start["ready_s"], before_spawn_s=start["launch_s"], **load,
                   elapsed_s=r["wall_s"], ttft_s=r["ttft_s"], system_cpu_pct=r["system_cpu_pct"],
                   engine_cpu_pct=r["engine_cpu_pct"], gpu_pct=r["gpu_pct"],
                   device_gib=r["vram_bytes"]/GIB, rss_gib=r["rss_bytes"]/GIB,
                   system_gib=r["system_ram_bytes"]/GIB, peak_c=r["gpu_c"])
        if r["status"]!="ok":
            yield row
            continue
        m = next(events)
        ids = m.pop("ids")
        assert ids and len(ids)==len(r["arrivals"])==start["tokens"], r["case"]
        for stage in ["prompt","decode"]:
            row.update({stage+"_"+k+"_ms":v for k,v in m.pop(stage).items()})
        row.update(m)
        intervals = [1000*(b-a) for a,b in zip(r["arrivals"], r["arrivals"][1:])]
        lookups=m["hits"]+m["misses"]
        row.update(tokens=len(ids), ids=" ".join(map(str,ids)), hit_pct=100*m["hits"]/lookups if lookups else None,
                   prefill_tps=1000*uncached/m["prefill_ms"] if uncached else None,
                   decode_s=(m["last_ms"]-m["first_ms"])/1000, tail_ms=m["total_ms"]-m["last_ms"],
                   host_ttft_overhead_ms=r["ttft_s"]*1000-m["first_ms"],
                   decode_tps=(len(ids)-1)*1000/(m["last_ms"]-m["first_ms"]) if len(ids)>1 else None,
                   interval_median_ms=stats.median(intervals) if intervals else None,
                   interval_p95_ms=nearest95(intervals) if intervals else None,
                   arrivals_s=" ".join(f"{x:.6f}" for x in r["arrivals"]))
        yield row
    assert next(events, None) is None


def summary(rows):
    good = [r for r in rows if r["status"]=="ok"]
    if not good: return
    print(rows[0]["series"],"complete",len(good),"of",len(rows))
    for key in ("ttft_s","elapsed_s","prefill_tps","decode_tps","interval_median_ms","interval_p95_ms",
                "engine_cpu_pct","system_cpu_pct","gpu_pct","host_ttft_overhead_ms","tail_ms","tokenize_ms"):
        vals = [r[key] for r in good if r[key] is not None]
        if vals: print(key,round(stats.median(vals),4),round(stats.stdev(vals),4) if len(vals)>1 else "-")
    for key in ("device_gib","rss_gib","system_gib","peak_c"):
        print("peak",key,round(max(r[key] for r in good),4))
    total = lambda key: sum(r[key] for r in good)
    print("hits misses evictions",total("hits"),total("misses"),total("evictions"),
          "rate",100*total("hits")/(total("hits")+total("misses")))
    print("prefetches",total("prefetched"),"H2D GiB",total("expert_h2d")/GIB,
          "copy s",total("expert_copy_ms")/1000,"kernel calls",total("kernels"))
    print("first / warm",good[0]["ttft_s"],stats.median(r["ttft_s"] for r in good[1:]) if len(good)>1 else "-")
    print("prefill s",total("prefill_ms")/1000)
    for key in ("attention","routing","cpu_experts","gpu_experts","output","weight_read","cache_wait","cpu_compute"):
        ms = total("prompt_"+key+"_ms")
        print(key,round(ms/1000,3),round(ms*100/total("prefill_ms"),2))


def ui(path):
    backend=records(path/"backend.jsonl")
    trace=records(path/"engine.jsonl")
    val=lambda name:[r["ms"] for r in backend if r["stage"]==name]
    for i,r in enumerate(records(path/"ui.jsonl")):
        e=trace[2+2*i]
        yield dict(series=path.name, turn=i+1, verify_ms=val("verify")[0],
                   setup_ms=val("request_setup")[i], dispatch_ms=val("dispatch")[i],
                   first_upstream_ms=val("first_upstream")[i],
                   first_backend_ms=val("first_downstream")[i], persisted_ms=val("persisted")[i],
                   click_to_fetch_ms=r["fetch"], headers_ms=r["headers"], chunk_ms=r["chunks"][0],
                   dom_ms=r["renders"][0], frame_ms=r["frame"], end_ms=r["end"],
                   render_lag_ms=r["renders"][0]-r["chunks"][0],renders=len(r["renders"]),
                   engine_ms=e["first_ms"],ids=" ".join(map(str,e["ids"])))


def compare(reference, trial):
    for a,b in zip(reference,trial,strict=True):
        for key in ("case","input","prefix","status","tokens","ids"):
            if a.get(key) != b.get(key):
                raise ValueError(f"{b['series']} {b['case']}: unmatched {key}")


def combined(path, reference):
    rows=list(collect(path))
    compare(reference, rows)
    spans=records(path/"backend.jsonl")
    for stage in ("dispatch","request_setup","first_upstream","first_downstream","persisted"):
        values=[v["ms"] for v in spans if v["stage"]==stage]
        for row,value in zip(rows,values,strict=True):
            row[stage+"_ms"]=value
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("runs",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    before,after=(list(collect(args.runs/n)) for n in ("baseline","candidate"))
    compare(before,after)
    save(args.out/"desktop.csv",before+after)
    summary(before)
    summary(after)
    if (args.runs/"ui264/ui.jsonl").is_file():
        a,b=(list(ui(args.runs/n)) for n in ("ui263","ui264"))
        assert len(a)==len(b)==3 and [r["ids"] for r in a]==[r["ids"] for r in b]
        save(args.out/"renderer.csv",a+b)
    if (args.runs/"combined/results.jsonl").is_file():
        rows=combined(args.runs/"combined", [r for r in before if r["status"]=="ok"])
        save(args.out/"combined.csv",rows)
        summary(rows)
    controls=[]
    for name in ("stage_mapped","stage_grouped","stage_full","response263","response264"):
        if (args.runs/name/"results.jsonl").is_file():
            rows=list(collect(args.runs/name))
            if name.startswith("stage"):
                compare(before[:5], rows)
            controls.extend(rows)
    compare([r for r in controls if r["series"]=="response263"],
            [r for r in controls if r["series"]=="response264"])
    if controls: save(args.out/"controls.csv",controls)


if __name__=="__main__":
    main()

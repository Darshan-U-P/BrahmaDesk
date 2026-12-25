"""Regenerate the 1.1 report from completed runs, without a GPU."""
from pathlib import Path
from statistics import median, mean, stdev, quantiles
import json

lines = []
def write(text=""):
    lines.append(text)

def table(header):
    write("| "+header+" |")
    write("|"+"---|"*(header.count("|")+1))

def row(*values):
    write("| "+" | ".join(f"{v:.3f}" if isinstance(v,float) else str(v) for v in values)+" |")

def load(name):
    return [json.loads(s) for s in Path(f"benchmarks/fw11_{name}.jsonl").read_text().splitlines()]

def summarize(name,title,labels,n):
    data=load(name)
    assert len(data)==(n+1)*len(labels.split())
    for r in data:
        assert r["warmup"] == (r["pair"]==0)
        assert len(r["interval_ms"])==15 and r["stats"]["failed_reads"]==0
    write("## "+title+"\n")
    groups={}
    for label in labels.split():
        g=sorted((r for r in data if r["mode"]==label and not r["warmup"]),key=lambda r:r["pair"])
        assert [r["pair"] for r in g]==list(range(1,n+1))
        assert len({r["sha256"] for r in g})==1
        groups[label]=g
    assert len({(r["trace"],r["output"]) for r in data})==1
    table("Mode | Pairs | Median tok/s | Mean | SD | Token P50 ms | P90 | P95 | Wall s | Prefill s")
    for label,g in groups.items():
        t=[r["decode_tps"] for r in g]
        lat=[v for r in g for v in r["interval_ms"]]
        q=quantiles(lat,n=100,method="inclusive")
        row(label,n,median(t),mean(t),stdev(t),median(lat),q[89],q[94],
            median(r["wall"] for r in g),median(r["stats"]["prefill_s"] for r in g))
    write()
    for old,new in [("old-full","full"),("old-sync","sync"),("old-sync","old-full"),("sync","full")]:
        if old not in groups or new not in groups:continue
        deltas=[100*(b["decode_tps"]/a["decode_tps"]-1) for a,b in zip(groups[old],groups[new])]
        write(f"{new} relative to {old} had a median paired change of **{median(deltas):+.2f}%**, ranging from {min(deltas):+.2f}% to {max(deltas):+.2f}%. It was faster in {sum(d>0 for d in deltas)} of {n} pairs.\n")
    for description,keys in [
        ("H2D ms | GEMV ms | Adjacent overlap ms | Host fence ms | Stalls | Read wait ms | Read ops | Logical MiB | Upload MiB | Copies",
         "copy_ms gemv_ms overlap_ms fence_ms stalls io_wait_ms read_ops bytes gpu_upload copies"),
        ("GPU hits | GPU misses | GPU evictions | RAM hits | Cached GPU MiB | Staging peak % | Pinned MiB | Accepted | Useful % | Late | Cancelled | Deferred",
         "gpu_hits gpu_misses evicted ram_hits gpu_peak_cached staging_peak pinned weight_accepted weight_accuracy weight_late weight_cancelled deferred")]:
        table("Mode | "+description)
        for label,g in groups.items():
            def metric(key):
                if key not in g[0]["stats"] or key=="weight_accuracy" and not any(r["stats"]["weight_accepted"] for r in g):
                    return "—"
                v=median(r["stats"][key] for r in g)
                if key in ("bytes","gpu_upload","gpu_peak_cached","pinned"):return v/2**20
                if key=="staging_peak":return 100*v/2**22
                if key=="weight_accuracy":return 100*v
                return int(v) if int(v)==v else v
            row(label,*map(metric,keys.split()))
        write()
    table("Mode | Peak device MiB | Peak working set MiB | CPU % | GPU % | Mean °C | Peak °C | Mean W")
    for label,g in groups.items():
        s=[v for r in g for v in r["samples"]]
        row(label,max(v[1] for v in s)/2**20,max(v[6] for v in s)/2**20,
            mean(100*r["samples"][-1][7]/(16*r["samples"][-1][0]) for r in g),
            mean(v[2] for v in s),mean(v[3] for v in s),max(v[3] for v in s),mean(v[4] for v in s))
    write()

write("""# BhramaFlashWeight 1.1 benchmark report

The Windows test machine used an i7-11800H with 16 logical CPUs, 32 GB RAM and an RTX 3050 Ti Laptop GPU with driver 621.01. Each run started a new native process with an empty private FlashKV directory. Windows file caching, clocks, background activity and GPU power were uncontrolled. The historical 0.600 and 0.921 tok/s and 17.23 ms overlap are context only.

All short trials used Llama 3.2 1B Instruct Q4_K_M, the prompt “The capital of France is”, five input tokens, 16 greedy output tokens, MTP 1 and six threads. FFN budgets were 256 MiB GPU including scratch, 128 MiB host cache and 4 MiB staging. FlashKV used 1 MiB per tier with prefetch enabled. Each group excluded round zero for every mode. Within each round Python shuffled the mode order with seed 11073. The driver checked output text, token IDs, EOS, weight caps, CUDA execution, event timing and KV read failures. The old- prefix identifies the saved pre-edit 1.0 binary.

Throughput uses 15 inter-token intervals divided by decode time. Token percentiles pool measured intervals with inclusive linear interpolation. SD is sample standard deviation across runs. Wall time covers process creation through exit. Prefill uses the engine timer through first emission. Timing and counter columns are per-run medians except where labelled. H2D and GEMV cover streamed FFN projections over the entire invocation. Adjacent overlap sums CUDA event interval intersections with the preceding GEMV. It does not measure SM occupancy. Logical reads can hit the OS cache. Useful indicates a matching first-tile request even when late. Deferred hints never entered the queue.

NVML device-wide samples and psutil process samples were collected approximately every 200 ms. Peaks are sampled maxima, including the process peak working-set counter. CPU is mean process time through the last sample divided by elapsed time and 16. GPU utilization, temperature and power means are sample-weighted. Other GPU clients affect these numbers. Brief peaks may be missed.
""")
write("""## Interpretation of the archived runs

**Final full-mode result** — Median throughput changed from 7.008 to 7.147 tok/s (+2.0% comparing medians). The median of the ten paired changes was +1.83%, with six wins. P95 dropped from 174.28 to 168.47 ms. Host event wait fell from 108.44 to 6.32 ms and adjacent overlap rose from 33.45 to 54.04 ms. Median read wait remained about 1.23 seconds per process. These results support reduced synchronization overhead. Variation across pairs is larger than the typical throughput gain.

The last change affects expert admission only. The final comparison uses the revised executable and a fresh control in the same session. The initial pairs, seven-mode sweep, stress and fallback comparisons precede that adjustment. All tables use distinct archives. The dedicated fallback retest had median rates of 2.097 and 2.087 tok/s for old and new respectively, with a median within-pair change of +0.23%. These small shifts in both directions do not establish a systematic fallback regression.

In the initial ten pairs before the expert admission adjustment the ratio of the two throughput medians was about +0.4%. Taking the median of the ten individual percentage changes instead yields +5.90%. Different runs occupy the middle of each distribution. Six wins and four losses provide weak evidence for an overall throughput gain. The consistent result is less waiting on CUDA events and more adjacent overlap. The fixed-cache pilot and the initial paired build both show this effect.

Median logical reads fell by 78.375 MiB and uploads by 28.493 MiB per process. However, median host read wait rose from 1,809.5 to 1,911.8 ms. The largest loss occurred in pair 5, where read wait grew from 1,735 to 2,125 ms and H2D time from 648 to 806 ms. Pair 6 moved in the opposite direction. These counters include prefill and overlap, so they cannot be summed or attributed to physical SSD speed. Pooled P95 fell, while the worst individual interval grew from about 341 to 360 ms. Median prefill grew by 54 ms. No runs were removed.

The seven-mode sweep used different operating conditions. Pinned and async alone did not beat synchronous in this sample. All four nonresident alternatives and sync incurred 935 median GPU evictions, while residency and full incurred zero. Both versions of full already avoided whole-matrix churn. The small difference between residency and full in this sweep does not justify another buffer. The three-round fallback result prompted a separate ten-round retest. Compare only within a group.
""")
summarize("baseline","Pre-edit baseline","old-sync old-full",10)
summarize("pilot","Pilot with fixed-cache fence removal and fewer event records","old-full full",3)
summarize("candidate","Intermediate cache and scheduling pilot","old-full full",3)
summarize("paired","Initial paired comparison","old-full full",10)
summarize("final","Final paired comparison after the expert pressure adjustment","old-full full",10)
summarize("fallback","Dedicated fallback retest in a later session","old-sync sync",10)
summarize("modes","Mode sweep and fallback check","old-sync sync pinned async both predict residency full",3)
write("## Session capacity and concurrent activity\n")
write("Nominal reservations cover the session's configured subsystems. Unused capacity need not be allocated. The simultaneous lease count records a submission while the other subsystem still held a transfer lease. Retired events can lag hardware completion.\n")
table("Full 1.1 | Reserved pageable MiB | Reserved pinned MiB | Reserved device MiB | Peak KV tickets | Peak weight tickets | Concurrent claims | FFN cache + scratch MiB")
for label,group in [("Final ten-pair median",[r for r in load("final") if not r["warmup"] and r["mode"]=="full"])] + [(r["model"],[r]) for r in load("stress") if r["mode"]=="full"]:
    def med(key):
        return median(r["stats"][key] for r in group)
    row(label,med("reserved_pageable")/2**20,med("reserved_pinned")/2**20,med("reserved_device")/2**20,
        med("kv_peak_tx"),med("weight_peak_tx"),med("concurrent_leases"),(med("gpu_peak_cached")+med("scratch"))/2**20)
write()
write("## Synthetic packed MoE under cache pressure\n")
write("Two layers, four experts per layer, top two routes, Q8 weights and the same four input IDs and seven generated tokens per configuration. The 2 MiB GPU partition includes scratch. The synchronous reference uses one scratch slot and full mode uses two. Compare full modes to assess placement. Output and all printed logits must agree. These are counts from a synthetic workload, without a throughput claim.\n")
table("Width | Version | Mode | GPU hits | Evictions | Uploaded KiB | Protected bypass | Route matches | Predictions")
experts=load("pressure")
assert len(experts)==9
for width in (256,320,512):
    sample=[r for r in experts if r["width"]==width]
    assert len(sample)==3 and len({r["output"] for r in sample})==1
    assert len({r["stderr"].split("logits ")[1].splitlines()[0] for r in sample})==1
for r in experts:
    v=r["stats"]
    row(r["width"],r["version"],r["mode"],int(v["gpu_hits"]),int(v["evicted"]),v["gpu_upload"]/1024,
        int(v["protected_bypass"]) if "protected_bypass" in v else "—",int(v["matched"]),int(v["predicted"]))
write()
write("The initial 1.1 policy in fw11_experts.jsonl recorded 60 hits and 42 evictions at width 320. At width 512 it recorded zero hits and 117 evictions. Raising the replacement threshold in proportion to the incoming matrix’s share of capacity improved both cases. The table uses fw11_pressure.jsonl, including fresh runs of 1.0. Its legacy speculative loader produces variable counts. All printed first-step logits and generated text matched the synchronous reference.\n")
write("## Additional checkpoints and sustained decode\n")
table("Local checkpoint | Mode | Output tokens | tok/s | Wall s | Logical MiB | Upload MiB | GPU peak cache MiB | KV restorations")
stress=load("stress")
assert len(stress)==6
for a,b in zip(stress[::2],stress[1::2]):
    assert a["output"]==b["output"] and a["trace"]==b["trace"] and a["model"]==b["model"]
    for r in [a,b]:
        s=r["stats"]
        row(r["model"],r["mode"],r["count"],r["decode_tps"],r["wall"],s["bytes"]/2**20,
            s["gpu_upload"]/2**20,s["gpu_peak_cached"]/2**20,int(s["restorations"]))
write("""
Each stress case ran once per binary in fixed order with matching traces and output. Both 7B trials used 8 MiB per KV tier. The 128-token run used 1 MiB per tier. These check execution and consistency only. See the [technical report](BhramaFlashWeight_1_1_Technical_Report.md) for reproduction instructions and limitations.
""")
Path("documentation/BhramaFlashWeight_1_1_Benchmark_Report.md").write_text("\n".join(lines),encoding="utf8")

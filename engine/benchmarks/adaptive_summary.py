"""Render measured rows only. Supply the JSONL path and expected number of measured rounds."""
from collections import defaultdict
import json
import math
import statistics as st
import sys
from pathlib import Path

modes = ["off", "fixed", "adaptive", "deadline", "combined", "full"]
rounds = int(sys.argv[2])
groups = defaultdict(dict)
refs = {}
for line in Path(sys.argv[1]).read_text(encoding="utf8").splitlines():
    row = json.loads(line)
    config = row["budget"], row["n"]
    key = config, row["mode"]
    pair = row["pair"]
    assert pair not in groups[key] and row["warmup"] == (pair == 0)
    groups[key][pair] = row
    ref = row["output"], row["trace"]
    assert refs.setdefault(config, ref) == ref
    s = row["stats"]
    assert s["input"] == 5 and s["generated"] == row["n"] and not s["eos"]
    assert s["logical_reads"] * 65536 == s["logical_bytes"] and s["cuda_kernels"]
    assert not any(s[k] for k in ("failed_reads","failed","ram_failures","device_failures","transfer_failures"))
    assert len(row["interval_ms"]) == row["n"] - 1
    assert abs(sum(row["interval_ms"]) / 1000 - s["decode_s"]) < .001

def table(head):
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))

def ratio(a, b):
    return f"{100*a/b:.1f}%" if b else "—"

def show(*values):
    print("| " + " | ".join(map(str, values)) + " |")

for config in [(640,16),(640,48),(256,32)]:
    rows = {}
    for mode in modes:
        g = groups[config, mode]
        assert sorted(g) == list(range(rounds+1)), (config,mode,len(g))
        rows[mode] = [g[i] for i in range(1,rounds+1)]
    print(f"\n### {config[0]} MiB weight budget · {config[1]} tokens\n")
    table(["Mode","Median","Mean","SD","vs off","vs fixed","Wins vs fixed","P50 ms","P95 ms","First byte s","Wall s"])
    def speeds(m):
        return [r["decode_tps"] for r in rows[m]]
    for mode, data in rows.items():
        speed = speeds(mode)
        med = st.median(speed)
        intervals = sorted(x for r in data for x in r["interval_ms"])
        deltas = [f"{100*(med/st.median(speeds(b))-1):+.2f}%" for b in modes[:2]]
        wins = sum(a>b for a,b in zip(speed,speeds("fixed")))
        show(mode, f"{med:.3f}",f"{st.mean(speed):.3f}",f"{st.stdev(speed):.3f}",*deltas,
             f"{wins}/{rounds}" if mode!="fixed" else "—",
             *(f"{intervals[math.ceil(len(intervals)*q)-1]:.2f}" for q in (.5,.95)),
             *(f"{st.median(r[k] for r in data):.3f}" for k in ("ttft","wall")))
    print()
    table(["Mode","Read bytes Σ","Spec reads Σ","Accepted Σ","Useful","Late","Wasted B Σ","Cancelled Σ","Demand ms","Read ms","Queue ms"])
    for mode, data in rows.items():
        def total(k):
            return int(sum(r["stats"][k] for r in data))
        def median(k):
            return st.median(r["stats"][k] for r in data)
        show(mode, total("logical_bytes"),total("reads"),total("accepted"),
             ratio(total("useful"),total("accepted")),ratio(total("late"),total("accepted")),
             total("wasted_bytes"),total("cancelled"),
             *(f"{median(k):.2f}" for k in ["demand_ms","read_ms","queue_ms"]))
    print()
    table(["Mode","H mean / max","Confidence","Pressure Σ","Est / observed / timed Σ","Peak queue","Staging KiB","RAM / VRAM KiB","Weight peak MiB"])
    for mode, data in rows.items():
        def peak(k):
            return max(r["stats"][k] for r in data)
        show(mode,f'{st.mean(r["stats"]["horizon"] for r in data):.2f} / {peak("horizon_max"):.0f}',
             f'{st.mean(r["stats"]["confidence"] for r in data):.2f}',total("pressure"),
             " / ".join(str(total(k)) for k in ["estimated_misses","observed_misses","timed"]),
             int(peak("queue_peak")),int(peak("stage_peak")/1024),
             " / ".join(str(int(median(k)/1024)) for k in ["ram","vram"]),
             f'{peak("gpu_peak_cached")/2**20:.1f}')

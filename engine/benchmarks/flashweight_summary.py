"""Check and summarize a complete paired FlashWeight archive."""
from pathlib import Path
from statistics import median, mean, stdev
from math import ceil
import sys
import json

data = [json.loads(line) for line in Path(sys.argv[1]).read_text(encoding="utf8").splitlines()]
modes = "sync pinned async both predict residency full".split()
rounds = int(sys.argv[2])
assert len(data)==(rounds+1)*len(modes)
assert len({(r["trace"], r["output"]) for r in data})==1
assert len({tuple(r["flags"][:-1]) for r in data})==1
groups = {}
for mode in modes:
    runs = [r for r in data if r["mode"]==mode]
    assert [r["pair"] for r in runs]==list(range(rounds+1))
    for r in runs:
        s = r["stats"]
        assert r["warmup"] == (r["pair"]==0)
        assert s["input"]==5 and s["generated"]==16 and not s["eos"] and s["event_path"]
        assert s["pinned"]==(0 if mode in ("sync","async") else 4*2**20)
        assert s["requested"]==s["bytes"] and s["gpu_hits"]+s["gpu_misses"]==960
        assert s["gpu_peak_cached"]+s["scratch"]<=256*2**20 and s["host_cached"]<=128*2**20
        assert s["overlap_ms"]<=min(s["copy_ms"],s["gemv_ms"])+.01
        assert abs(sum(r["interval_ms"])/1000-s["decode_s"])<.01
        assert s["weight_useful"]+s["weight_unused"]==s["weight_accepted"]
    groups[mode] = runs[1:]

def row(*cells):
    print("| " + " | ".join(map(str, cells)) + " |")

def table(titles):
    print()
    row("Mode", *titles)
    print("|" + "---|"*(1+len(titles)))

def values(m, key):
    return [r["stats"][key] for r in groups[m]]

def med(m, key):
    return median(values(m,key))

def speed(m):
    return [r["decode_tps"] for r in groups[m]]

def rates(m, k):
    return f'{100*med(m,k):.2f}%'

base = speed("sync")
table(["Median tok/s","Mean","Sample SD","vs sync","Paired wins","P50 ms","P95 ms","Wall s"])
for m in modes:
    x = speed(m)
    it = sorted(i for r in groups[m] for i in r["interval_ms"])
    row(m, *(f"{n:.3f}" for n in (median(x),mean(x),stdev(x))),
        f"{100*(median(x)/median(base)-1):+.2f}%",
        f"{sum(a>b for a,b in zip(x,base))}/{rounds}" if m!="sync" else "—",
        *(f"{it[ceil(q*len(it))-1]:.2f}" for q in (.5,.95)),
        f'{median(r["wall"] for r in groups[m]):.2f}')
table(["Read bytes","Read calls","Repeated","H2D bytes","H2D calls","GPU hits","Hit ratio","Evictions","RAM hits"])
for m in modes:
    row(m, *(int(med(m,k)) for k in ("bytes","read_ops","repeated","gpu_upload","copies","gpu_hits")),
        rates(m,"gpu_hit_ratio"), int(med(m,"evicted")), int(med(m,"ram_hits")))
table(["Read service","Queue","Reader wait","Host overlap","H2D","GEMV","GPU overlap","Stream wait","Host fence"])
for m in modes:
    row(m, *(f"{med(m,k):.2f}" for k in ("io_ms","io_queue_ms","io_wait_ms","callback_overlap_ms","copy_ms",
                                         "gemv_ms","overlap_ms","weight_gap_ms","fence_ms")))
table(["Pinned","Pageable","Staging peak","RAM cache","Device scratch","GPU cache peak","GPU weight peak","Slot reuse"])
for m in modes:
    row(m, *(f"{max(values(m,k))/2**20:.2f}" for k in ("pinned","pageable","staging_peak","host_cached",
                                                        "scratch","gpu_peak_cached")),
        f'{max(a+b for a,b in zip(values(m,"scratch"),values(m,"gpu_peak_cached")))/2**20:.2f}',
        int(med(m,"slot_reuse")))
table(["Attempts","Accepted","Useful","Late","Unused","Cancelled","Duplicate hints","Next tiles","Late tiles"])
for m in modes[4:]:
    row(m, *(int(med(m,k)) for k in ("weight_attempts","weight_accepted","weight_useful","weight_late",
                                     "weight_unused","weight_cancelled","duplicates_suppressed",
                                     "predicted_tiles","tiles_late")))
print("\nPre-launch telemetry across measured trials\n")
for i, name in enumerate(["Free VRAM (MiB)","Board power (W)","GPU temperature (°C)","GPU use (%)"]):
    series = [float(r["gpu_before"].split(",")[i]) for r in data if not r["warmup"]]
    print(f"- {name} ranged from {min(series):g} to {max(series):g}.")

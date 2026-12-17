"""Aggregate only completed groups. Input is one or more fresh run directories."""
import json, statistics, sys
from pathlib import Path

sets = {}
for name in sys.argv[1:]:
    data = json.loads((Path(name)/"rows.json").read_text())
    for row in data:
        sets.setdefault((row["mode"],int(row["length"])),[]).append(row)
print("| Mode | Prompt | Decode mean | Median | Sample variance | Extension TTFT s | New tokens | Prompt tok/s | Repeat TTFT ms | Peak RAM MiB | Peak GPU MiB |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
digests={}
for (mode,n),rows in sets.items():
    if len(rows)!=5: continue
    a=rows[0]
    assert all(r["digest"]==digests.setdefault(n,r["digest"]) for r in rows),(mode,n)
    rates=[r["tps"] for r in rows]
    print(f"|{mode}|{n}|{statistics.mean(rates):.3f}|{statistics.median(rates):.3f}|{statistics.variance(rates):.5f}|"
          f'{a["ttft"]:.3f}|{a["prompt"]:.0f}|{a["prompt"]/a["prompt_s"]:.3f}|'
          f'{1000*statistics.mean(r["ttft"] for r in rows[1:]):.2f}|{max(r["ram"] for r in rows):.1f}|{a["summary"]["vram"]:.0f}|')
print()
print("| Mode | Prompt | Mean H2D bytes | Mean D2H bytes | Mean KV setup ms | Ordinary hits % | Async SSD reads | Useful | Wasted | KV H2D ms |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for (mode,n),rows in sets.items():
    if len(rows)!=5: continue
    def avg(key): return statistics.mean(r[key] for r in rows)
    p=rows[-1]["prefetch"]
    hit=f'{100*avg("hits")/avg("lookups"):.3f}' if avg("lookups") else "n/a"
    print(f'|{mode}|{n}|{avg("h2d"):.1f}|{avg("d2h"):.1f}|{avg("staging_ms"):.3f}|{hit}|'
          f'{p.get("reads",0):.0f}|{p.get("useful",0):.0f}|{p.get("wasted",0):.0f}|{p.get("all_kv_h2d_ms",0):.3f}|')

"""Aggregate warm 128-token pairs. All stage and traffic totals are per request."""
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path


def collect(root):
    reference = None
    paired = {}
    for layers in (20, 32):
        for diagnostic in (False, True):
            for variant in ("base", "reuse"):
                folder = root / (f"through268-{layers}-{variant}" + ("-diag" if diagnostic else ""))
                cfg = json.loads((folder / "startup.json").read_text())
                assert cfg["mode"] == "grouped" and cfg["q4_sums"] and cfg["threads"] == 6
                assert cfg["reuse_expert_buffers"] == (variant == "reuse")
                assert cfg["counts_only"] != diagnostic and cfg["tokens"] == 128
                log = (folder / "engine-server.log").read_text()
                intervals = [list(map(float, s.split()[1:])) for s in log.splitlines()
                             if s.startswith("interval_ms ")]
                traffic = re.findall(r"METRICS length=.*? h2d=(\d+) d2h=(\d+)", log)
                records = [json.loads(s) for s in (folder / "engine.jsonl").read_text().splitlines()]
                assert records[0]["gpu_layers"] == layers
                events = [r for r in records if "ids" in r]
                with (folder / "results.csv").open() as stream:
                    rows = list(csv.DictReader(stream))
                assert len(rows) == len(events) == len(traffic) == len(intervals) == (2 if diagnostic else 4)
                for i, (r, e, ts) in enumerate(zip(rows, events, intervals)):
                    assert r["status"] == "ok" and len(e["ids"]) == 128 and len(ts) == 127
                    reference = reference or e["ids"]
                    assert reference == e["ids"], (folder, i)
                    if not i:
                        continue
                    assert int(r["uncached_prompt_tokens"]) == 0
                    key = (layers, diagnostic, i)
                    counts = [e[k] for k in ("hits", "misses", "evictions", "expert_h2d")]
                    assert paired.setdefault(key, counts) == counts, (folder, i, counts)
                    assert (e.get("reused", 0) > 0) == (variant == "reuse")
                    row = dict(layers=layers, variant=variant, diagnostic=int(diagnostic), pair=i,
                               decode_tps=127000/(e["last_ms"]-e["first_ms"]),
                               median_ms=statistics.median(ts), p95_ms=sorted(ts)[math.ceil(.95*127)-1])
                    for field in ("api_ttft_s engine_rss_peak_mib system_ram_peak_mib vram_peak_mib "
                                  "engine_cpu_pct gpu_util_pct gpu_temperature_c expert_cache_hit_pct "
                                  "token_ids_sha256").split():
                        row[field] = r[field]
                    row.update(e["decode"])
                    for field in "hits misses evictions expert_h2d expert_copy_ms kernels cache_bytes".split():
                        row[field] = e[field]
                    row.update(reused=e.get("reused", 0), activation_kv_h2d=traffic[i][0],
                               activation_kv_d2h=traffic[i][1])
                    for field in "cuda_upload_ms cuda_download_ms cuda_kernel_ms cuda_wait_ms".split():
                        row[field] = e[field] if diagnostic else ""
                    yield row


if __name__ == "__main__":
    data = list(collect(Path(sys.argv[1])))
    writer = csv.DictWriter(sys.stdout, fieldnames=data[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)

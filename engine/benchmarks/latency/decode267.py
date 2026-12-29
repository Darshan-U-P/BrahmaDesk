"""Check deterministic warm runs and summarize interval-only decode throughput."""
import csv
import json
import re
import statistics as stats
import sys
from pathlib import Path


def collect(root):
    reference = None
    binary = None
    for mode in ("mapped", "grouped"):
        for enabled in (0, 1):
            path = root / f"d267-{mode}{enabled}"
            config = json.loads((path / "startup.json").read_text())
            binary = binary or config["sha256"]
            assert config["sha256"] == binary and config["threads"] == 6
            assert config["counts_only"] and config["q4_sums"] == enabled and config["mode"] == mode
            traces = [json.loads(x) for x in (path / "engine.jsonl").read_text().splitlines()]
            data = [x for x in traces if "ids" in x]
            log = (path / "engine-server.log").read_text()
            kv = re.findall(r"METRICS length=.*? h2d=(\d+) d2h=(\d+).*?staging_ms=([\d.]+) attention_ms=([\d.]+)", log)
            intervals = [list(map(float, line.split()[1:])) for line in log.splitlines() if line.startswith("interval_ms ")]
            with (path / "results.csv").open() as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == len(data) == len(kv) == len(intervals) == 4
            for i, (row, trace, times) in enumerate(zip(rows, data, intervals)):
                assert row["status"] == "ok" and len(trace["ids"]) == 64 and len(times) == 63
                reference = reference or trace["ids"]
                assert trace["ids"] == reference, (mode, enabled, i)
                if not i:
                    continue
                assert int(row["uncached_prompt_tokens"]) == 0
                result = dict(mode=mode, sums=enabled, pair=i,
                              decode_tps=63000/(trace["last_ms"]-trace["first_ms"]),
                              median_ms=stats.median(times), p95_ms=sorted(times)[59])
                for key in ("api_ttft_s engine_rss_peak_mib system_ram_peak_mib vram_peak_mib "
                            "engine_cpu_pct gpu_util_pct gpu_temperature_c expert_cache_hit_pct "
                            "engine_hits engine_misses engine_evictions token_ids_sha256").split():
                    result[key] = row[key]
                result.update(trace["decode"])
                for key in ("expert_h2d expert_copy_ms cuda_h2d_calls cuda_d2h_calls kernels").split():
                    result[key.replace("_calls", "_bytes")] = trace[key]
                result.update(zip(("activation_plus_kv_h2d","activation_plus_kv_d2h","kv_staging_ms","attention_wall_ms"),kv[i]))
                yield result


if __name__ == "__main__":
    records = list(collect(Path(sys.argv[1])))
    writer = csv.DictWriter(sys.stdout, fieldnames=records[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)

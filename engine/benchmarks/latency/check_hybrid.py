"""Validate a 256/512/1024 desktop comparison and write a compact CSV."""
import csv
import json
import re
import sys
from pathlib import Path


def collect(paths):
    reference = {}
    for batch, path in zip((1, 2, 4), paths, strict=True):
        startup = json.loads((path / "startup.json").read_text())
        assert startup["mode"] == ("mapped" if batch == 1 else f"hybrid{batch}")
        assert startup["threads"] == 6 and startup["tokens"] == 8
        trace = [json.loads(line) for line in (path / "engine.jsonl").read_text().splitlines()]
        inputs = [t for t in trace if "prompt_tokens" in t]
        completed = [t for t in trace if "ids" in t]
        chunks = re.findall(r"PREFILL chunks=(\d+) max_batch=(\d+) retries=(\d+)",
                            (path / "engine-server.log").read_text())
        with (path / "results.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(inputs) == len(rows) == 3
        for i, row in enumerate(rows):
            n = inputs[i]["prompt_tokens"]
            assert n == (256, 512, 1024)[i]
            fresh = n - inputs[i]["prefix"]
            record = dict(batch=batch, tokens=n, uncached=fresh, status=row["status"])
            for key in ("wall_s api_ttft_s engine_prefill_s decode_tokens_per_s prompt_attention_ms "
                        "prompt_cpu_experts_ms prompt_gpu_experts_ms prompt_routing_ms "
                        "cuda_kernel_ms cuda_upload_ms cuda_download_ms cuda_wait_ms expert_copy_ms "
                        "engine_rss_peak_mib vram_peak_mib").split():
                record[key] = row[key]
            record.update(prefill_tps="", prompt_cpu_compute_ms="", logical_prompt_kv_mib="",
                          chunks="", retries="", parity="", token_hash="")
            if row["status"] == "ok":
                t = completed[i]
                assert len(t["ids"]) == 8 and json.loads(row["token_ids"]) == t["ids"]
                if batch == 1:
                    reference[n] = (inputs[i]["prefix"], t["ids"])
                elif n in reference:
                    assert reference[n] == (inputs[i]["prefix"], t["ids"]), (batch, n)
                if batch > 1:
                    count, largest, retries = map(int, chunks[i])
                    assert largest == batch and not retries and count == (fresh+batch-1)//batch
                    record.update(chunks=count, retries=retries)
                record.update(prefill_tps=round(fresh/float(row["engine_prefill_s"]), 3),
                              prompt_cpu_compute_ms=t["prompt"]["cpu_compute"],
                              logical_prompt_kv_mib=n*48*4*128*2*4/1048576,
                              parity="reference" if batch == 1 else "match" if n in reference else "unpaired",
                              token_hash=row["token_ids_sha256"])
            else:
                assert row["status"] == "timeout" and i == 2
            yield record


if __name__ == "__main__":
    results = list(collect(map(Path, sys.argv[1:])))
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)

"""Audit full 2K traces against the saved V2.6.1 run, including warmups.

Usage: python benchmarks/kv26/v262_analyze.py <series directories...>
Reads individual traces. Never trusts the old repeat summaries or mixes warmups.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics as st

HERE = Path(__file__).resolve().parent
PATTERN = [840, 20772, 1246, 264, 6366, 10533, 323, 70671]
PROMPT = PATTERN * 256
GIB = 2**30


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate(row, reference):
    if (not row["valid"] or row["exit_code"] or row["actual_prefill_tokens"] != 2048
            or row["stats"]["bench.input"] != 2048 or row["stats"]["bench.generated"] != 32
            or len(row["layer_profiles"]) != 48 or len(row["token_intervals_ms"]) != 31
            or len(reference) != 32 or row["token_ids"] != reference):
        raise ValueError("incomplete or divergent generation")
    if [int(layer["layer"]) for layer in row["layer_profiles"]] != list(range(48)):
        raise ValueError("missing, reordered or duplicate transformer layer")
    if not 0 < row["wall_s"] <= row["config"]["timeout_s"]:
        raise ValueError("engine deadline exceeded")
    trace = next((line for line in row["stderr"].splitlines() if line.startswith("trace ")), "")
    if " input_ids " not in trace or " greedy_ids " not in trace:
        raise ValueError("missing prompt or generation trace")
    prompt, greedy = trace.split(" input_ids ")[1].split(" greedy_ids ")
    if list(map(int, prompt.split())) != PROMPT or list(map(int, greedy.split())) != reference:
        raise ValueError("prompt or greedy trace mismatch")
    intervals = row["token_intervals_ms"]
    if (not all(math.isfinite(x) and x > 0 for x in intervals)
            or not math.isclose(sum(intervals), row["stats"]["bench.decode_s"] * 1000, abs_tol=.25)):
        raise ValueError("decode timing boundaries inconsistent")
    if "expert_decode.rows" in row["stats"]:
        steps = row["expert_steps"]
        if [s["index"] for s in steps] != list(range(1, 32)):
            raise ValueError("incomplete decode telemetry")
        counters = dict(hits="stream.gpu_hits", misses="weight.gpu_misses",
                        evictions="weight.evicted", h2d="stream.gpu_upload", kernels="stream.cuda_kernels")
        stats = row["stats"]
        if stats["expert_prefill.rows"] != 2048*48*8 or stats["expert_decode.rows"] != 31*48*8:
            raise ValueError("unexpected number of expert assignments")
        for key, total in counters.items():
            if sum(s[key] for s in steps) != stats["expert_decode." + key]:
                raise ValueError(f"inconsistent per-step {key}")
            if stats["expert_prefill." + key] + stats["expert_decode." + key] != stats[total]:
                raise ValueError(f"inconsistent prefill and decode {key}")


def metrics(row):
    s = row["stats"]
    intervals = row["token_intervals_ms"]
    samples = row["samples"]
    def mean(key):
        data = [p[key] for p in samples if p.get(key) is not None]
        return st.fmean(data) if data else None
    def layer_sum(key):
        return sum(float(p[key]) for p in row["layer_profiles"])
    # The fixed workload uses Qwen3-30B-A3B dimensions and exact causal attention.
    batch = 8 if row["config"]["batch_prefill_attention"] else 1
    ends = list(range(batch, 2049, batch)) + list(range(2049, 2080))
    calls = len(ends) * 48
    if layer_sum("cuda_attention_calls") != calls:
        raise ValueError("unexpected attention call count")
    pointers = sum(math.ceil(t / 16) for t in ends) * 48 * 8
    query = 2079 * 48 * 4096 * 4
    assignments = 2079 * 48 * 8
    if "expert_prefill.rows" in s and s["expert_prefill.rows"] + s["expert_decode.rows"] != assignments:
        raise ValueError("missing expert assignments")
    activation = assignments * 2048 * 4
    # Legacy kv_cache.d2h counted one output per call. It already includes
    # that portion of attention. pipeline.kv_h2d counts KV payload only.
    storage_down = int(s["kv_cache.d2h"]) - (query if "kv_cache.h2d" in s else calls * 4096 * 4)
    if storage_down < 0:
        raise ValueError("invalid storage transfer volume")
    if "kv_cache.h2d" in s and s["kv_cache.h2d"] != s["pipeline.kv_h2d"] + pointers + query:
        raise ValueError("KV H2D accounting mismatch")
    physical = row.get("systemwide_physical_disk_delta", {})
    return dict(
        setup_ms=s["phases.setup_ms"], map_ms=s["phases.map_ms"], metadata_ms=s["phases.metadata_ms"],
        prefill_s=s["bench.prefill_s"], prefill_tps=2048/s["bench.prefill_s"],
        ttft_s=s["bench.ttft_s"], decode_s=s["bench.decode_s"], decode_tps=31/s["bench.decode_s"],
        interval_ms=st.median(intervals), p95_ms=sorted(intervals)[29], wall_s=row["wall_s"],
        cpu_percent=mean("process_cpu_percent"), gpu_percent=mean("util"), gpu_w=mean("power_w"),
        temp_c=mean("temp_c"), max_temp_c=max((p["temp_c"] for p in samples if p.get("temp_c") is not None), default=None),
        all_disks_read_bytes=sum(d["read_bytes"] for d in physical.values()) if physical else None,
        rss_gib=row["peak_rss_bytes"]/GIB,
        device_gib=row["peak_device_vram_bytes"]/GIB, system_gib=max(p["system_used"] for p in samples)/GIB,
        cache_gib=s["stream.gpu_peak_cached"]/GIB, hits=s["stream.gpu_hits"], misses=s["weight.gpu_misses"],
        hit_percent=100*s["weight.gpu_hit_ratio"], evictions=s["weight.evicted"],
        weight_h2d=s["stream.gpu_upload"], kv_h2d=s["pipeline.kv_h2d"], kv_d2h=storage_down,
        h2d=s["stream.gpu_upload"]+activation+query+pointers+s["pipeline.kv_h2d"]+s.get("projection.h2d",0),
        d2h=activation+query+storage_down+s.get("projection.d2h",0),
        kernels=s["stream.cuda_kernels"]+calls*2+s.get("projection.kernels",0),
        expert_kernels=s["stream.cuda_kernels"], attention_kernels=calls*2,
        logical_weight_bytes=s["weight.requested"], weight_wait_s=s["weight.io_wait_ms"]/1000,
        expert_s=s["phases.expert_group_ms"]/1000, download_s=s["phases.download_wait_ms"]/1000,
        router_s=s["phases.router_ms"]/1000, attention_s=s["phases.attention_ms"]/1000,
        attn_kernel_s=layer_sum("cuda_kernel_ms")/1000, attn_qkv_s=layer_sum("qkv_ms")/1000,
        attn_out_s=layer_sum("attn_output_ms")/1000, kv_attention_s=s["phases.kv_attention_ms"]/1000,
        kv_hits=s["kv_cache.primary_hits"], kv_lookups=s["kv_cache.lookups"],
        kv_vram=s["flash.vram"], kv_ram=s["flash.ram"], kv_ssd=s["flash.ssd"],
        kv_reads=s["kv_io.kv_reads"], kv_evictions=s["flash.evictions"],
        kv_submitted=s.get("lookahead.submitted"), kv_resident=s.get("lookahead.resident"),
        kv_late=s.get("lookahead.late"), kv_unused=s.get("lookahead.unused"),
        **{k:v for k,v in s.items() if k.startswith(("expert_decode.", "expert_prefill.", "decode_profile."))})


def summarize(values):
    return dict(n=len(values), median=st.median(values), min=min(values), max=max(values),
                sd=st.stdev(values) if len(values) > 1 else None)


def analyze(directory, reference, steps, layers):
    manifest = read(directory / "manifest.json")
    if (manifest["context"] != 2048 or manifest["output_tokens"] != 32
            or manifest["prompt_token_ids"] != PATTERN
            or manifest["model"] != r"D:\model\Qwen3-30B-A3B-Q4_K_M.gguf"):
        raise ValueError(f"unexpected workload in {directory}")
    rows = []
    profiles = []
    for prefix, count in [("warmup", manifest["warmups"]), ("run", manifest["measured_runs"])]:
        for i in range(1, count+1):
            path = directory / f"{prefix}_{i:02}.json"
            raw = read(path)
            validate(raw, reference)
            if raw["mode"] != manifest["mode"] or any(
                raw["config"].get(k, False) != manifest.get(k, False) for k in (
                    "expert_vram_mb", "batch_prefill_attention", "group_prefill_experts",
                    "batch_prefill_output_projection", "fused_moe_gate_up", "cuda_prefill_projections",
                    "weight_stream_mb", "weight_cache_mb", "parallel_prefill_router", "prompt_expert_residency",
                    "shared_attention_softmax")):
                raise ValueError(f"manifest mismatch in {path}")
            rows.append(dict(series=directory.name, file=path.name, warmup=prefix == "warmup",
                             parity=True, **metrics(raw)))
            if prefix == "run":
                profiles.append(raw["layer_profiles"])
            for step in raw.get("expert_steps", []):
                steps.append(dict(series=directory.name, file=path.name, warmup=prefix == "warmup",
                                  interval_ms=raw["token_intervals_ms"][step["index"]-1], **step))
    measured = [r for r in rows if not r["warmup"]]
    for index, group in enumerate(zip(*profiles)):
        medians = {k: st.median(float(record[k]) for record in group)
                   for k in group[0] if k != "layer"}
        layers.append(dict(series=directory.name, layer=index, measured_runs=len(group), **medians))
    stats = {k:summarize([r[k] for r in measured]) for k in measured[0]
             if all(type(r.get(k)) in (int, float) for r in measured)}
    return rows, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", nargs="+", type=Path)
    args = parser.parse_args()
    baseline = read(HERE / "v261_2k_2g.json")
    validate(baseline, baseline["token_ids"])
    rows, summaries, steps, layers = [], {}, [], []
    for directory in args.series:
        records, result = analyze(directory, baseline["token_ids"], steps, layers)
        rows.extend(records)
        summaries[directory.name] = result
        print(directory.name, len(records), "including warmups, all IDs matched.",
              *(f"{k}={result[k]['median']:.3f}" for k in ("ttft_s","decode_tps","p95_ms")))
    for name, records in (("runs",rows),("steps",steps),("layers",layers)):
        if not records:
            continue
        fields = list(dict.fromkeys(k for row in records for k in row))
        with (HERE / f"v262_{name}.csv").open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fields)
            writer.writeheader()
            writer.writerows(records)
    (HERE / "v262_metrics.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

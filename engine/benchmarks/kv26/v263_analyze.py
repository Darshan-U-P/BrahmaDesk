"""Audit full 2K traces against the saved V2.6.2 run, including warmups.

Usage: python benchmarks/kv26/v263_analyze.py <series directories...>
Reads individual traces. Never trusts the old repeat summaries or mixes warmups.
"""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import statistics as st

HERE = Path(__file__).resolve().parent
PATTERN = [840, 20772, 1246, 264, 6366, 10533, 323, 70671]
PROMPT = PATTERN * 256
GIB = 2**30
EXPERIMENTS = ("group_decode_experts", "parallel_decode_router", "fast_logit_check", "mapped_decode_staging")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate(row, reference, require_layer_profiles=True, expected_prompt=PROMPT):
    if (not row["valid"] or row["exit_code"] or row["actual_prefill_tokens"] != 2048
            or row["stats"]["bench.input"] != 2048 or row["stats"]["bench.generated"] != 32
            or len(row["token_intervals_ms"]) != 31
            or len(reference) != 32 or row["token_ids"] != reference):
        raise ValueError("incomplete or divergent generation")
    if [int(layer["layer"]) for layer in row["layer_profiles"]] != (list(range(48)) if require_layer_profiles else []):
        raise ValueError("missing, reordered or duplicate transformer layer")
    snapshots = row.get("decode_layer_snapshots", [])
    expected = [(s, l) for s in range(31) for l in range(48)] if row.get("stage_timing_scope") == "decode" else []
    if [(int(x.get("step", -1)), int(x.get("layer", -1))) for x in snapshots] != expected:
        raise ValueError("missing or reordered decode snapshots")
    if not 0 < row["wall_s"] <= row["config"]["timeout_s"]:
        raise ValueError("engine deadline exceeded")
    trace = next((line for line in row["stderr"].splitlines() if line.startswith("trace ")), "")
    if " input_ids " not in trace or " greedy_ids " not in trace:
        raise ValueError("missing prompt or generation trace")
    prompt, greedy = trace.split(" input_ids ")[1].split(" greedy_ids ")
    if list(map(int, prompt.split())) != expected_prompt or list(map(int, greedy.split())) != reference:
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


def differences(snapshots):
    """Convert cumulative counters to individual forward-pass measurements."""
    previous = {}
    for row in snapshots:
        step, layer = int(row["step"]), int(row["layer"])
        values = {k: float(v) for k, v in row.items() if k not in ("step", "layer", "route")}
        delta = {k: v-previous.get(layer, {}).get(k, 0) for k, v in values.items()}
        if any(not math.isfinite(v) or v < -1e-5 for v in delta.values()):
            raise ValueError("decreasing or invalid cumulative counter")
        previous[layer] = values
        if "route" in row:
            ids = [int(i) for i in row["route"].strip(",").split(",")]
            if len(set(ids)) != 8 or len(ids) != 8 or min(ids) < 0 or max(ids) >= 128:
                raise ValueError("unexpected expert routing")
            delta["route"] = row["route"]
        yield dict(step=step, layer=layer, **delta)


def summarize(data):
    return {k: dict(n=len(xs), median=st.median(xs), min=min(xs), max=max(xs),
                    mean=st.fmean(xs), sd=st.stdev(xs) if len(xs)>1 else None)
            for k in data[0] if all(type(r.get(k)) in (int,float) for r in data)
            for xs in [[r[k] for r in data]]}


def check_workload(row, references, routes):
    """Keep an independent unoptimized output and ordered routing trace per prompt."""
    workload = row.get("workload", "repeat")
    optimized = any(row["config"].get(k) for k in EXPERIMENTS)
    if optimized and workload not in references:
        raise ValueError(f"supply the unoptimized {workload} control before optimized runs")
    expected = references.setdefault(workload, row["token_ids"])
    if row["token_ids"] != expected:
        raise ValueError(f"token mismatch for {workload}")
    snapshots = row.get("decode_layer_snapshots", [])
    if not any("route" in item for item in snapshots):
        return None
    selected = [item["route"] for item in snapshots]
    if not optimized:
        routes.setdefault(workload, selected)
    if workload not in routes:
        return None
    if selected != routes[workload]:
        raise ValueError(f"ordered route mismatch for {workload}")
    return True


def check_config(row):
    """Verify the executed command before using schedule-specific byte counts."""
    args = row["command"]
    for flag, value in {
        "-m": r"D:\model\Qwen3-30B-A3B-Q4_K_M.gguf", "-n": "32", "-t": "6",
        "--weight-stream-mb": "8", "--expert-vram-mb": "2560", "--weight-cache-mb": "256",
        "--flash-weight": "full", "--kv-ram-mb": "512", "--kv-vram-mb": "512",
        "--kv-block-size": "16", "--kv-prefetch": "adaptive", "--kv-prefetch-max-inflight": "48",
    }.items():
        if args.count(flag) != 1 or args[args.index(flag)+1:args.index(flag)+2] != [value]:
            raise ValueError(f"workload changed at {flag}")
    for flag in ("batch_prefill_attention", "group_prefill_experts", "cuda_prefill_projections",
                 "parallel_prefill_router", "prompt_expert_residency", "shared_attention_softmax", *EXPERIMENTS):
        expected = row["config"].get(flag,False) if flag in EXPERIMENTS else True
        if args.count("--"+flag.replace("_","-")) != int(expected):
            raise ValueError(f"configuration does not match command at {flag}")
    if "--fused-moe-gate-up" in args or "--batch-prefill-output-projection" in args:
        raise ValueError("unexpected projection schedule")


def audit(path, row, references, routes, outputs, series):
    from v263_full_model_run import fields, prompt_ids
    mode = row.get("stage_timing_scope", "prefill_and_decode")
    workload = row.get("workload", "repeat")
    repeated = workload == "repeat"
    route_match = check_workload(row, references, routes)
    validate(row, references[workload], mode != "disabled", prompt_ids(workload,2048))
    cfg = row["config"]
    check_config(row)
    if (cfg["timeout_s"] > 120 or cfg["expert_vram_mb"] != 2560 or not cfg["batch_prefill_attention"]
            or row["mode"] != "adaptive" or not all(cfg[k] for k in ("group_prefill_experts",
            "cuda_prefill_projections","parallel_prefill_router","prompt_expert_residency","shared_attention_softmax"))):
        raise ValueError(f"wrong starting configuration in {path}")
    meta = dict(series=series, file=path.name, scope=mode, workload=workload,
                warmup=path.stem.startswith("warmup"), reference_parity=True if repeated else None,
                reference_workload=workload, workload_parity=True, route_parity=route_match)
    stats, samples = row["stats"], row["samples"]
    # Exact schedule of the validated 48-layer, block-size 16 workload. The
    # combined KV counters include query, pointer table and attention results.
    # Each cold stream batch or resident group uploads one hidden vector.
    total_inputs = stats["expert_prefill.rows"] + stats["expert_decode.batches"]
    total_results = stats["expert_prefill.rows"] + stats["expert_decode.rows"]
    h2d = stats["stream.gpu_upload"] + stats["kv_cache.h2d"] + stats["projection.h2d"] + total_inputs*8192
    d2h = stats["kv_cache.d2h"] + stats["projection.d2h"] + total_results*8192
    counts = stats["stream.cuda_kernels"] + 2*(256+31)*48 + stats["projection.kernels"]
    if row.get("transfer_bytes") and (row["transfer_bytes"]["total_h2d"] != h2d or
            row["transfer_bytes"]["total_d2h"] != d2h or row["kernel_launch_counts"]["cuda_total_counted"] != counts):
        raise ValueError(f"transfer or launch accounting mismatch in {path}")
    def avg(k):
        a = [p[k] for p in samples if p.get(k) is not None]
        return st.fmean(a) if a else None
    run = dict(**meta, wall_s=row["wall_s"], ttft_s=stats["bench.ttft_s"],
               model_setup_ms=row["model_setup_ms"], prefill_s=stats["bench.prefill_s"],
               decode_s=stats["bench.decode_s"], peak_cached_bytes=stats["stream.gpu_peak_cached"],
               **{k:cfg.get(k,False) for k in EXPERIMENTS},
               total_h2d=h2d, total_d2h=d2h, total_launches=counts, logical_reader_bytes=stats["weight.requested"],
               peak_wset_gib=max(s["peak_wset"] for s in samples)/GIB,
               decode_hit_pct=100*stats["expert_decode.hits"]/(31*48*8*3),
               kv_h2d=stats["pipeline.kv_h2d"], kv_d2h=stats["kv_cache.d2h"]-2079*48*4096*4,
               prefill_tps=2048/stats["bench.prefill_s"], decode_tps=31/stats["bench.decode_s"],
               median_ms=st.median(row["token_intervals_ms"]), p95_ms=sorted(row["token_intervals_ms"])[29],
               peak_ram_gib=row["peak_rss_bytes"]/GIB, peak_device_gib=row["peak_device_vram_bytes"]/GIB,
               peak_temp=max((p["temp_c"] for p in samples if p.get("temp_c") is not None),default=None),
               **{k:avg(k) for k in ("sm_mhz","memory_mhz","power_w","util","temp_c","process_cpu_percent")},
               **{k:v for k,v in stats.items() if k.startswith(("expert_decode.","decode_profile.","flash.","kv_io."))})
    layers = list(differences(row.get("decode_layer_snapshots",[])))
    details = [fields(line) for line in row["stderr"].splitlines() if line.startswith("decode_token ")]
    if details and [int(x["step"]) for x in details] != list(range(31)):
        raise ValueError("incomplete token timer series")
    for step, interval in enumerate(row["token_intervals_ms"]):
        subset = layers[step*48:step*48+48]
        expert = row["expert_steps"][step]
        token = dict(**meta, step=step, position=2048+step, generated_id=row["token_ids"][step+1],
                     interval_ms=interval, **{k:v for k,v in expert.items() if k!="index"})
        if subset:
            for k in subset[0]:
                if k not in ("step","layer","route","hits","misses"):
                    token[k] = sum(x[k] for x in subset)
            if "route" in subset[0]:
                for k, k2 in (("hits","hits"),("misses","misses"),("launches","kernels"),
                              ("evicted","evictions"),("weight_h2d","h2d")):
                    if sum(x[k] for x in subset) != expert[k2]:
                        raise ValueError(f"layer vs token {k} discrepancy")
                token["distinct_local_ids"] = len({int(i) for x in subset for i in x["route"].strip(",").split(",")})
            for item in subset:
                outputs["layers"].append({**meta, **item})
                outputs["cuda"].append({**meta, **{k:v for k,v in item.items() if k in (
                    "step","layer","score_ms","cuda_kernel_ms","softmax_cycles","aggregation_cycles",
                    "attn_wait_ms","attn_launch_ms","h2d_ms","d2h_ms","gemv_event_ms","copy_event_ms",
                    "gemv_gap_ms","expert_launch_ms","launches","fence_ms","weight_h2d")}})
        if details:
            token.update({k:float(v) for k,v in details[step].items() if k!="step"})
            if "score_ms" in token:
                token["value_softmax_ms"]=token["cuda_kernel_ms"]-token["score_ms"]
                token["kv_logical_bytes"]=2*48*(2049+step)*512*4
                token["kv_payload_gbs"]=token["kv_logical_bytes"]/(token["cuda_kernel_ms"]*1e6)
                token["nonrouter_expert_ms"]=token["expert_ms"]-token["router_ms"]-token["dispatch_ms"]
                token["cuda_launches"]=token["kernels"]+2*48
                # One device-to-host transfer per grouped or individual
                # result, even though the returned vectors retain every row.
                token["expert_downloads"]=token["kernels"]//4
                token["expert_input_bytes"]=token["expert_downloads"]*8192
                token["expert_result_bytes"]=48*8*8192
        outputs["tokens"].append(token)
    outputs["runs"].append(run)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", nargs="+", type=Path)
    args = parser.parse_args()
    reference = read(HERE/"v262_final/run_01.json")["token_ids"]
    if reference != read(HERE/"v261_2k_2g.json")["token_ids"]:
        raise ValueError("reference mismatch")
    references, routes = {"repeat":reference}, {}
    outputs = {k:[] for k in ("runs","layers","tokens","cuda","experts")}
    summary = {}
    for directory in args.series:
        if directory.is_dir():
            m=read(directory/"manifest.json")
            if (m["context"]!=2048 or m["output_tokens"]!=32 or m["prompt_token_ids"]!=PATTERN
                    or m["model"]!=r"D:\model\Qwen3-30B-A3B-Q4_K_M.gguf"):
                raise ValueError(f"workload changed in {directory}")
            paths=[directory/f"{p}_{i+1:02}.json" for p,n in (
                ("warmup",m["warmups"]),("run",m["measured_runs"])) for i in range(n)]
        else:
            paths=[directory]
        series=directory.stem
        measured=[]
        for path in paths:
            raw=read(path)
            if directory.is_dir():
                if m.get("stage_timing","all")!=raw.get("stage_timing_requested","all") or any(
                        raw["config"].get(k,False)!=m.get(k,False) for k in ("weight_stream_mb",
                        "weight_cache_mb","group_decode_experts","parallel_decode_router","fast_logit_check",
                        "mapped_decode_staging")):
                    raise ValueError(f"configuration changed in {path}")
            record=audit(path,raw,references,routes,outputs,series)
            if not record["warmup"]:
                measured.append(record)
        tokens=[r for r in outputs["tokens"] if r["series"]==series and not r["warmup"]]
        summary[series]={"runs":summarize(measured),"tokens":summarize(tokens)}
        print(series, len(measured), "measured", round(summary[series]["runs"]["decode_tps"]["median"],3),"tok/s")
    outputs["experts"] = [{k:v for k,v in r.items() if k in ("series","file","scope","workload","warmup",
        "step","interval_ms","hits","misses","evictions","h2d","expert_input_bytes","expert_result_bytes",
        "distinct_local_ids","selected","expert_downloads","kernels")} for r in outputs["tokens"]]
    grouped = defaultdict(list)
    for item in outputs["layers"]:
        if not item["warmup"]:
            grouped[item["series"],item["layer"]].append(item)
    outputs["layer_means"] = [
        dict(series=name, layer=layer, steps=len(rows),
             **{k:s["mean"] for k,s in summarize(rows).items() if k not in ("step","layer")})
        for (name,layer),rows in grouped.items()]
    for key,data in outputs.items():
        if not data: continue
        with (HERE/f"v263_{key}.csv").open("w", encoding="utf-8", newline="") as f:
            writer=csv.DictWriter(f, list(dict.fromkeys(k for r in data for k in r)))
            writer.writeheader()
            writer.writerows(data)
    (HERE/"v263_metrics.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()

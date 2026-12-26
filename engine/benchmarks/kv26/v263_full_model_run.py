"""Run and retain one true full-model long-context generation measurement."""
import argparse, json, math, re, statistics, tempfile
from pathlib import Path

from run_limit import MAX_SECONDS, run, run_engine

ROOT = Path(__file__).resolve().parents[2]

MODEL = Path(r"D:\model\Qwen3-30B-A3B-Q4_K_M.gguf")
EXE = ROOT / "build" / "Release" / "BhramaEngine.exe"
PATTERN = [840, 20772, 1246, 264, 6366, 10533, 323, 70671]

def prompt_ids(workload, count):
    if workload == "repeat":
        return (PATTERN * math.ceil(count / len(PATTERN)))[:count]
    # Two deterministic synthetic sequences, each using the GGUF's single
    # printable byte IDs. These are route-diversity probes, not prose scores.
    if workload == "numbers":
        text = "".join(f"{i}+{i%37}={i+i%37}\n" for i in range(1, count+1))
    elif workload == "code":
        text = "".join(f"v{i}=(v{i-1}*{i%7+1})%97;\n" for i in range(1, count+1))
    else:
        raise ValueError(workload)
    return [198 if c == "\n" else ord(c)-33 for c in text[:count]]

class DecodeGPU(run.GPU):
    def sample(self, process_pid=None):
        result = super().sample(process_pid)
        if not self.error:
            for domain, field in ((1, "sm_mhz"), (2, "memory_mhz")):
                clock = run.C.c_uint()
                if self.n.nvmlDeviceGetClockInfo(self.h, domain, run.C.byref(clock)) == 0:
                    result[field] = clock.value
        return result

def fields(line):
    return {k: v for k, v in re.findall(r"([A-Za-z0-9_]+)=([^\s]+)", line)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("context", type=int)
    ap.add_argument("mode", choices=["off", "on", "lookahead", "pipeline", "adaptive"])
    ap.add_argument("--tokens", type=int, default=11)
    ap.add_argument("--kv-mb", type=int, default=512)
    ap.add_argument("--queue", type=int, default=16)
    ap.add_argument("--timeout", type=int, default=MAX_SECONDS)
    ap.add_argument("--expert-vram-mb", type=int, default=256)
    ap.add_argument("--weight-cache-mb", type=int, default=256)
    ap.add_argument("--weight-stream-mb", type=int, default=8)
    ap.add_argument("--batch-prefill-attention", action="store_true")
    ap.add_argument("--group-prefill-experts", action="store_true")
    ap.add_argument("--group-decode-experts", action="store_true")
    ap.add_argument("--mapped-decode-staging", action="store_true")
    ap.add_argument("--parallel-decode-router", action="store_true")
    ap.add_argument("--fast-logit-check", action="store_true")
    ap.add_argument("--cuda-prefill-projections", action="store_true")
    ap.add_argument("--parallel-prefill-router", action="store_true")
    ap.add_argument("--prompt-expert-residency", action="store_true")
    ap.add_argument("--shared-attention-softmax", action="store_true")
    ap.add_argument("--batch-prefill-output-projection", action="store_true")
    ap.add_argument("--fused-moe-gate-up", action="store_true")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--stage-timing", choices=("all", "decode", "off"), default="all")
    ap.add_argument("--workload", choices=("repeat", "numbers", "code"), default="repeat")
    a = ap.parse_args()
    if not 1 <= a.timeout <= MAX_SECONDS:
        ap.error(f"timeout must be between 1 and {MAX_SECONDS} seconds")
    if not MODEL.is_file() or not EXE.is_file():
        raise SystemExit(f"missing model or executable: {MODEL} / {EXE}")
    ids = prompt_ids(a.workload, a.context)
    scratch = ROOT / "build" / "kv26"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as temp:
        temp = Path(temp)
        ids_file = temp / "prompt.ids"
        ids_file.write_text(",".join(map(str, ids)), encoding="ascii")
        kv_dir = temp / "kv"
        queue = 48 if a.mode == "adaptive" else a.queue
        argv = [str(EXE), "--experimental-cpu", "-m", str(MODEL),
                "--token-ids-file", str(ids_file), "-n", str(a.tokens), "-t", "6",
                "--weight-stream-mb", str(a.weight_stream_mb), "--expert-vram-mb", str(a.expert_vram_mb),
                "--weight-cache-mb", str(a.weight_cache_mb), "--flash-weight", "full",
                "--bench-flash", "--flash-kv-dir", str(kv_dir),
                "--kv-ram-mb", "512", "--kv-vram-mb", str(a.kv_mb),
                "--kv-block-size", "16", "--kv-prefetch", a.mode,
                "--kv-prefetch-max-inflight", str(queue), "--kv-pinned-mb", "16",
                "--kv-prefetch-vram-mb", "8", "--kv-prefetch-ram-mb", "256",
                "--kv-reserve-mb", "128"]
        if a.stage_timing == "off": argv.append("--bench-no-stage-timing")
        if a.group_decode_experts: argv.append("--group-decode-experts")
        if a.mapped_decode_staging: argv.append("--mapped-decode-staging")
        if a.parallel_decode_router: argv.append("--parallel-decode-router")
        if a.fast_logit_check: argv.append("--fast-logit-check")
        if a.stage_timing == "decode": argv.append("--bench-decode-stage-timing")
        if a.batch_prefill_attention:
            argv.append("--batch-prefill-attention")
        if a.group_prefill_experts:
            argv.append("--group-prefill-experts")
        if a.cuda_prefill_projections:
            argv.append("--cuda-prefill-projections")
        if a.parallel_prefill_router:
            argv.append("--parallel-prefill-router")
        if a.prompt_expert_residency:
            argv.append("--prompt-expert-residency")
        if a.shared_attention_softmax:
            argv.append("--shared-attention-softmax")
        if a.batch_prefill_output_projection:
            argv.append("--batch-prefill-output-projection")
        if a.fused_moe_gate_up:
            argv.append("--fused-moe-gate-up")
        print(f"START context={a.context} mode={a.mode} tokens={a.tokens} kv_mib={a.kv_mb} queue={queue}", flush=True)
        row = run_engine(argv, DecodeGPU(), a.tokens, a.timeout)

    lines = row["stderr"].splitlines()
    stage_scope = next((line.split(maxsplit=1)[1] for line in lines if line.startswith("stage_timing_scope ")), None)
    expected_scope = {"all": "prefill_and_decode", "decode": "decode", "off": "disabled"}[a.stage_timing]
    stats = {}
    layer_profiles = []
    decode_layer_snapshots = []
    expert_steps = []
    prefill_count = {}
    for line in lines:
        if line.startswith("expert_step "):
            expert_steps.append({k:int(v) for k,v in fields(line).items()})
        elif line.startswith("layer_profile "):
            layer_profiles.append(fields(line))
        elif line.startswith("decode_layer_snapshot_cumulative "):
            decode_layer_snapshots.append(fields(line))

        elif line.startswith("prefill_count "):
            prefill_count = fields(line)
        elif line.startswith(("phases ", "pipeline ", "lookahead ", "kv_io ", "prediction ", "flash ", "kv_cache ", "weight ", "stream ", "bench ", "ssd_file ", "expert_prefill ", "expert_decode ", "decode_profile ", "projection ")):
            name = line.split(maxsplit=1)[0]
            for k, v in fields(line).items():
                try: stats[name + "." + k] = float(v)
                except ValueError: pass
    trace = next((x for x in lines if x.startswith("trace ")), "")
    actual_ids = trace.partition(" input_ids ")[2].partition(" greedy_ids")[0]
    prompt_matches = actual_ids.split() == list(map(str, ids))
    greedy = re.search(r"\bgreedy_ids(?:\s+(.+))?$", trace)
    token_ids = list(map(int, greedy.group(1).split())) if greedy and greedy.group(1) else []
    interval_line = next((x for x in lines if x.startswith("interval_ms ")), "")
    intervals = list(map(float, interval_line.split()[1:])) if interval_line else []
    bench = int(stats.get("bench.generated", -1)) == a.tokens
    processed = int(float(prefill_count.get("processed", -1))) if prefill_count else -1
    valid = (row["exit_code"] == 0 and row["wall_s"] <= a.timeout and bench and len(token_ids) == a.tokens and prompt_matches and
             len(intervals) == a.tokens - 1 and processed == a.context and
             int(stats.get("bench.input", -1)) == a.context)
    valid = valid and stage_scope == expected_scope
    issue = None if valid else (row["issue"] or "missing complete token trace, prefill count, or benchmark counters")
    samples = row["samples"]
    ordered = sorted(intervals)
    p95 = ordered[max(0, math.ceil(.95 * len(ordered)) - 1)] if ordered else None
    process_read_peak = max((x.get("process_read_bytes", 0) for x in samples), default=0)
    process_vram_samples = [x["process_vram_bytes"] for x in samples if isinstance(x.get("process_vram_bytes"),int)]
    projection_calls = sum(int(float(x.get("expert_projection_calls", 0))) for x in layer_profiles)
    attention_calls = sum(int(float(x.get("cuda_attention_calls", 0))) for x in layer_profiles)
    expert_assignments = int(stats["expert_prefill.rows"] + stats["expert_decode.rows"]) if (
        "expert_prefill.rows" in stats and "expert_decode.rows" in stats
    ) else (projection_calls // 3 if projection_calls % 3 == 0 else None)
    # Qwen3-30B-A3B's measured GGUF dimensions are width=2048, Q width=4096,
    # 48 layers, block size=16. These are byte-accounting derivations from the
    # executed transfer paths, separate from process I/O and physical disk I/O.
    hidden_width, query_width, block_tokens = 2048, 4096, 16
    attention_layers = len(layer_profiles)
    if a.batch_prefill_attention:
        attention_batch = 8
    else:
        attention_batch = 1
    expected_attention_calls_per_layer = math.ceil(a.context / attention_batch) + max(0, a.tokens - 1)
    expected_attention_calls = attention_layers * expected_attention_calls_per_layer
    query_rows = a.context + max(0, a.tokens - 1)
    query_transfer = query_width * 4 * query_rows * attention_layers
    pointer_table_bytes_per_layer = 0
    for end in range(attention_batch, a.context + attention_batch, attention_batch):
        context_end = min(end, a.context)
        pointer_table_bytes_per_layer += math.ceil(context_end / block_tokens) * 8
        if end >= a.context:
            break
    for context_end in range(a.context + 1, a.context + a.tokens):
        pointer_table_bytes_per_layer += math.ceil(context_end / block_tokens) * 8
    attention_pointer_bytes = pointer_table_bytes_per_layer * attention_layers
    expert_activation_bytes = (expert_assignments * hidden_width * 4
                               if expert_assignments is not None else None)
    weight_h2d_bytes = int(stats.get("stream.gpu_upload", 0))
    kv_h2d_bytes = int(stats.get("pipeline.kv_h2d", 0))
    # The combined cache counter includes attention output. Legacy builds only
    # counted one row per call. Do not add that contribution twice.
    included = query_transfer if "kv_cache.h2d" in stats else attention_calls * query_width * 4
    kv_d2h_bytes = int(stats["kv_cache.d2h"]) - included if "kv_cache.d2h" in stats else None
    cuda_expert_launches = int(stats.get("stream.cuda_kernels", 0))
    cuda_attention_launches = 2 * attention_calls
    transfer_bytes = {
        "expert_weight_h2d": weight_h2d_bytes,
        "expert_input_h2d": (expert_activation_bytes - hidden_width*4*(
            stats.get("expert_decode.grouped_rows",0)-stats.get("expert_decode.grouped_calls",0))
            if expert_activation_bytes is not None else None),
        "expert_result_d2h": expert_activation_bytes,
        "attention_query_h2d": query_transfer,
        "attention_output_d2h": query_transfer,
        "attention_kv_pointer_table_h2d": attention_pointer_bytes,
        "kv_storage_h2d": kv_h2d_bytes,
        "kv_storage_d2h": kv_d2h_bytes,
        "projection_h2d": int(stats.get("projection.h2d",0)),
        "projection_d2h": int(stats.get("projection.d2h",0)),
    }
    for direction in ("h2d", "d2h"):
        parts = [v for k, v in transfer_bytes.items() if k.endswith("_" + direction)]
        transfer_bytes["total_" + direction] = sum(parts) if valid and None not in parts else None
    kernel_launch_counts = {
        "hybrid_expert_projection_and_activation": cuda_expert_launches,
        "cuda_attention_calls_measured": attention_calls,
        "cuda_attention_kernel_launches": cuda_attention_launches,
        "projection_kernels": int(stats.get("projection.kernels",0)),
        "cuda_total_counted": cuda_expert_launches + cuda_attention_launches + int(stats.get("projection.kernels",0)),
        "expected_attention_calls_from_schedule": expected_attention_calls,
    }
    row["stage_timing_requested"] = a.stage_timing
    row["workload"] = a.workload
    row["stage_timing_scope"] = stage_scope
    if a.stage_timing != "all": transfer_bytes = kernel_launch_counts = None
    row["decode_layer_snapshots"] = decode_layer_snapshots
    row.update(context=a.context, mode=a.mode, queue_limit=queue, token_ids=token_ids,
               prompt_matches=prompt_matches, command=argv, expert_steps=expert_steps,
               prompt_token_count=a.context, actual_prefill_tokens=processed,
               generated_token_count=len(token_ids), token_intervals_ms=intervals,
               token_interval_median_ms=statistics.median(intervals) if intervals else None,
               token_interval_p95_ms=p95, stats=stats, layer_profiles=layer_profiles,
               prefill_count=prefill_count, valid=valid, issue=issue,
               config={"expert_vram_mb": a.expert_vram_mb, "weight_cache_mb": a.weight_cache_mb,
                       "weight_stream_mb": a.weight_stream_mb,
                       "batch_prefill_attention": a.batch_prefill_attention,
                       "group_prefill_experts": a.group_prefill_experts,
                       "group_decode_experts": a.group_decode_experts,
                       "mapped_decode_staging": a.mapped_decode_staging,
                       "parallel_decode_router": a.parallel_decode_router,
                       "fast_logit_check": a.fast_logit_check,
                       "cuda_prefill_projections": a.cuda_prefill_projections,
                       "parallel_prefill_router": a.parallel_prefill_router,
                       "prompt_expert_residency": a.prompt_expert_residency,
                       "shared_attention_softmax": a.shared_attention_softmax,
                       "batch_prefill_output_projection": a.batch_prefill_output_projection,
                       "fused_moe_gate_up": a.fused_moe_gate_up,
                       "timeout_s": a.timeout, "output_tokens": a.tokens},
               peak_rss_bytes=max((x.get("rss", 0) for x in samples), default=0),
               peak_device_vram_bytes=max((x.get("vram_bytes", 0) for x in samples), default=0),
               peak_vram_bytes=max((x.get("vram_bytes", 0) for x in samples), default=0),
               peak_process_vram_bytes=max(process_vram_samples) if process_vram_samples else None,
               peak_process_threads=max((x.get("process_threads", 0) for x in samples), default=0),
               peak_process_cpu_percent=max((x.get("process_cpu_percent", 0) for x in samples), default=0),
               peak_process_read_bytes=process_read_peak,
               model_setup_ms=stats.get("phases.setup_ms"),
               decode_tokens_per_second=((a.tokens - 1) / stats["bench.decode_s"]
                                         if stats.get("bench.decode_s", 0) > 0 else None),
               file_map_ms=stats.get("phases.map_ms"),
               file_metadata_ms=stats.get("phases.metadata_ms"),
               transfer_bytes=transfer_bytes,
               kernel_launch_counts=kernel_launch_counts,
               systemwide_physical_disk_delta={k: {m: v.get(m, 0) - row["disk_before"].get(k, {}).get(m, 0)
                                         for m in ("read_bytes", "read_count", "read_time")}
                                    for k, v in row["disk_after"].items()})
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(json.dumps({"valid": valid, "issue": issue, "wall_s": round(row["wall_s"], 2),
                      "metrics": {k: stats[k] for k in stats if k.startswith(("bench.", "pipeline.", "lookahead.", "flash.", "ssd_file."))},
                      "peak_process_rss_gib": round(row["peak_rss_bytes"] / 2**30, 3),
                      "peak_device_vram_gib": round(row["peak_device_vram_bytes"] / 2**30, 3),
                      "peak_process_vram_mib": round(row["peak_process_vram_bytes"] / 2**20, 1)
                          if row["peak_process_vram_bytes"] is not None else None,
                      "peak_process_threads": row["peak_process_threads"],
                      "peak_process_cpu_percent": round(row["peak_process_cpu_percent"], 1),
                      "model_setup_ms": row["model_setup_ms"],
                      "kernel_launch_counts": kernel_launch_counts,
                      "transfer_bytes": transfer_bytes,
                      "ttft_s": stats.get("bench.ttft_s"),
                      "prefill_s": stats.get("bench.prefill_s"),
                      "decode_s": stats.get("bench.decode_s"),
                      "decode_tok_s": row["decode_tokens_per_second"],
                      "interval_median_ms": round(statistics.median(intervals), 2) if intervals else None,
                      "interval_p95_ms": round(p95, 2) if p95 is not None else None,
                      "actual_prefill_tokens": processed}), flush=True)
    return 0 if valid else 1

if __name__ == "__main__":
    raise SystemExit(main())

"""Summarize one BrahmaDesk latency run and optionally compare token IDs to a baseline.

The script consumes only files produced by benchmarks/latency/desktop.py.
It never stores prompts or model responses in its own report.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {path.name}:{line_number}: {exc}") from exc
        if isinstance(value, dict):
            records.append(value)
    return records


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def parse_engine_log(path: Path) -> list[dict[str, Any]]:
    """Extract per-request native timings and streamed token intervals from stderr."""
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    records: list[dict[str, Any]] = []
    dense_re = re.compile(
        r"dense input=(\d+) uncached=(\d+) generated=(\d+) "
        r"prefill_s=([0-9.eE+-]+) ttft_s=([0-9.eE+-]+) decode_s=([0-9.eE+-]+)"
    )
    for index, line in enumerate(lines):
        match = dense_re.search(line)
        if not match:
            continue
        row: dict[str, Any] = {
            "input_tokens": int(match.group(1)),
            "uncached_tokens": int(match.group(2)),
            "generated_tokens": int(match.group(3)),
            "prefill_s": float(match.group(4)),
            "engine_ttft_s": float(match.group(5)),
            "decode_s": float(match.group(6)),
        }
        if index + 1 < len(lines) and lines[index + 1].startswith("interval_ms"):
            try:
                row["interval_ms"] = [float(item) for item in lines[index + 1].split()[1:]]
            except ValueError:
                row["interval_ms"] = []
        records.append(row)
    return records


def load_run(run_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    results = read_jsonl(run_dir / "results.jsonl")
    engine_events = read_jsonl(run_dir / "engine.jsonl")
    engine_requests = [
        event for event in engine_events
        if isinstance(event.get("ids"), list) and "prefill_ms" in event
    ]
    startup_path = run_dir / "startup.json"
    startup = json.loads(startup_path.read_text(encoding="utf-8")) if startup_path.is_file() else {}
    native_load = next((event for event in engine_events if "load_ms" in event), {})
    startup["native_model_map_ms"] = number(native_load.get("load_ms"))
    startup["native_model_init_ms"] = number(native_load.get("init_ms"))
    startup["native_ssd_cache_hit"] = native_load.get("cache_hit")
    backend_events = read_jsonl(run_dir / "backend.jsonl")
    startup["backend_verify_ms"] = next(
        (event.get("ms") for event in backend_events if event.get("stage") == "verify"), None
    )
    native_log = parse_engine_log(run_dir / "engine-server.log")
    return results, engine_requests, startup, native_log, backend_events


def build_rows(
    results: list[dict[str, Any]],
    engine_requests: list[dict[str, Any]],
    native_log: list[dict[str, Any]],
    backend_events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, result in enumerate(results):
        engine = engine_requests[index] if index < len(engine_requests) else {}
        native = native_log[index] if index < len(native_log) else {}
        ids = engine.get("ids")
        request_id = result.get("request_id")
        request_events = {
            str(event.get("stage")): event
            for event in backend_events
            if request_id and event.get("request_id") == request_id
        }
        arrivals = result.get("arrivals") or []
        arrival_intervals_ms = [
            (float(arrivals[i]) - float(arrivals[i - 1])) * 1000
            for i in range(1, len(arrivals))
            if number(arrivals[i]) is not None and number(arrivals[i - 1]) is not None
        ]
        native_intervals = native.get("interval_ms") or []
        engine_first_ms = number(engine.get("first_ms"))
        engine_last_ms = number(engine.get("last_ms"))
        engine_prefill_ms = number(engine.get("prefill_ms"))
        engine_decode_s = number(native.get("decode_s"))
        engine_ttft_s = number(native.get("engine_ttft_s"))
        if engine_decode_s is None and engine_first_ms is not None and engine_last_ms is not None:
            engine_decode_s = max(0.0, engine_last_ms - engine_first_ms) / 1000.0
        generated_tokens = len(ids) if isinstance(ids, list) else int(native.get("generated_tokens", 0))
        decode_tps = (
            (generated_tokens - 1) / engine_decode_s
            if generated_tokens > 1 and engine_decode_s is not None and engine_decode_s > 0
            else None
        )
        id_hash = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("utf-8")).hexdigest() if isinstance(ids, list) and ids else ""
        rows.append({
            "index": result.get("index", index),
            "repeat": result.get("repeat", 1),
            "case": result.get("case", ""),
            "status": result.get("status", ""),
            "pid": result.get("pid", ""),
            "api_ttft_s": number(result.get("ttft_s")),
            "wall_s": number(result.get("wall_s")),
            "headers_s": number(result.get("headers_s")),
            "context_preparation_ms": number(request_events.get("chat_context_ready", {}).get("ms")),
            "backend_dispatch_ms": number(request_events.get("dispatch", {}).get("ms")),
            "engine_preflight_ms": number(request_events.get("engine_request_preflight", {}).get("ms")),
            "engine_request_setup_ms": number(request_events.get("request_setup", {}).get("ms")),
            "engine_first_upstream_ms": number(request_events.get("first_upstream", {}).get("ms")),
            "api_first_downstream_ms": number(request_events.get("first_downstream", {}).get("ms")),
            "backend_stream_complete_ms": number(request_events.get("request_complete", {}).get("ms")),
            "api_persisted_ms": number(request_events.get("persisted", {}).get("ms")),
            "prompt_tokens": int(native["input_tokens"]) if "input_tokens" in native else None,
            "uncached_prompt_tokens": int(native["uncached_tokens"]) if "uncached_tokens" in native else None,
            "tokenization_ms": number(engine.get("tokenize_ms")),
            "engine_prefill_s": engine_prefill_ms / 1000.0 if engine_prefill_ms is not None else number(native.get("prefill_s")),
            "engine_ttft_s": engine_ttft_s,
            "engine_total_to_first_token_s": engine_first_ms / 1000.0 if engine_first_ms is not None else None,
            "engine_decode_s": engine_decode_s,
            "generated_tokens": generated_tokens,
            "decode_tokens_per_s": decode_tps,
            "median_token_interval_ms": statistics.median(native_intervals) if native_intervals else None,
            "p95_token_interval_ms": percentile(native_intervals, 0.95),
            "api_chunk_count": len(arrivals),
            "api_median_chunk_interval_ms": statistics.median(arrival_intervals_ms) if arrival_intervals_ms else None,
            "engine_hits": number(engine.get("hits")),
            "engine_misses": number(engine.get("misses")),
            "engine_evictions": number(engine.get("evictions")),
            "expert_cache_hit_pct": (
                100.0 * float(engine["hits"]) / (float(engine["hits"]) + float(engine["misses"]))
                if number(engine.get("hits")) is not None
                and number(engine.get("misses")) is not None
                and float(engine["hits"]) + float(engine["misses"]) > 0 else None
            ),
            "prefetch_requests": number(engine.get("prefetched")),
            "useful_prefetches": number(engine.get("useful")),
            "expert_h2d_mib": (
                float(engine["expert_h2d"]) / (1024 * 1024)
                if number(engine.get("expert_h2d")) is not None else None
            ),
            "prompt_attention_ms": number((engine.get("prompt") or {}).get("attention")),
            "decode_attention_ms": number((engine.get("decode") or {}).get("attention")),
            "prompt_gpu_experts_ms": number((engine.get("prompt") or {}).get("gpu_experts")),
            "decode_gpu_experts_ms": number((engine.get("decode") or {}).get("gpu_experts")),
            "prompt_cpu_experts_ms": number((engine.get("prompt") or {}).get("cpu_experts")),
            "decode_cpu_experts_ms": number((engine.get("decode") or {}).get("cpu_experts")),
            "prompt_weight_read_ms": number((engine.get("prompt") or {}).get("weight_read")),
            "decode_weight_read_ms": number((engine.get("decode") or {}).get("weight_read")),
            "prompt_cache_wait_ms": number((engine.get("prompt") or {}).get("cache_wait")),
            "decode_cache_wait_ms": number((engine.get("decode") or {}).get("cache_wait")),
            "prompt_routing_ms": number((engine.get("prompt") or {}).get("routing")),
            "decode_routing_ms": number((engine.get("decode") or {}).get("routing")),
            "expert_copy_ms": number(engine.get("expert_copy_ms")),
            "cuda_h2d_calls": number(engine.get("cuda_h2d_calls")),
            "cuda_d2h_calls": number(engine.get("cuda_d2h_calls")),
            "cuda_upload_calls": number(engine.get("cuda_uploads")),
            "cuda_download_calls": number(engine.get("cuda_downloads")),
            "cuda_upload_ms": number(engine.get("cuda_upload_ms")),
            "cuda_download_ms": number(engine.get("cuda_download_ms")),
            "cuda_kernel_ms": number(engine.get("cuda_kernel_ms")),
            "cuda_wait_ms": number(engine.get("cuda_wait_ms")),
            "cuda_kernel_count": number(engine.get("kernels")),
            "kv_lookups": number(engine.get("kv_lookups")),
            "system_cpu_pct": number(result.get("system_cpu_pct")),
            "engine_cpu_pct": number(result.get("engine_cpu_pct")),
            "engine_rss_peak_mib": (
                float(result["rss_bytes"]) / (1024 * 1024)
                if number(result.get("rss_bytes")) is not None else None
            ),
            "system_ram_peak_mib": (
                float(result["system_ram_bytes"]) / (1024 * 1024)
                if number(result.get("system_ram_bytes")) is not None else None
            ),
            "gpu_util_pct": number(result.get("gpu_pct")),
            "vram_peak_mib": (
                float(result["vram_bytes"]) / (1024 * 1024)
                if number(result.get("vram_bytes")) is not None else None
            ),
            "gpu_temperature_c": number(result.get("gpu_c")),
            "token_ids_sha256": id_hash,
            "token_ids": json.dumps(ids, separators=(",", ":")) if isinstance(ids, list) else "",
        })
    return rows


def compare_ids(rows: list[dict[str, Any]], baseline_dir: Path) -> tuple[int, int, list[str]]:
    baseline_results, baseline_engine, _, _, _ = load_run(baseline_dir)
    baseline_by_index = {
        int(item.get("index", index)): item.get("ids")
        for index, item in enumerate(baseline_engine)
    }
    matches = 0
    mismatches = 0
    details: list[str] = []
    for row in rows:
        index = int(row["index"])
        current_ids = json.loads(row["token_ids"]) if row["token_ids"] else None
        expected = baseline_by_index.get(index)
        if current_ids is None or expected is None:
            details.append(f"- Run {index}: token-ID trace unavailable; not compared.")
        elif current_ids == expected:
            matches += 1
        else:
            mismatches += 1
            details.append(f"- Run {index} ({row['case']}): **token-ID mismatch**.")
    if len(baseline_results) != len(rows):
        details.append(f"- Run-count difference: baseline {len(baseline_results)}, current {len(rows)}.")
    return matches, mismatches, details


def fmt(value: Any, places: int = 3) -> str:
    v = number(value)
    return "n/a" if v is None else f"{v:.{places}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Directory created by desktop.py")
    parser.add_argument("--baseline", type=Path, help="Optional baseline run directory for exact token-ID comparison")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    if not run_dir.is_dir():
        parser.error(f"Run directory does not exist: {run_dir}")

    results, engine_requests, startup, native_log, backend_events = load_run(run_dir)
    if not results:
        parser.error(f"No results.jsonl records found in {run_dir}")
    rows = build_rows(results, engine_requests, native_log, backend_events)

    csv_path = run_dir / "results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    api_ttft = [v for row in rows if (v := number(row["api_ttft_s"])) is not None]
    engine_ttft = [v for row in rows if (v := number(row["engine_ttft_s"])) is not None]
    decode_tps = [v for row in rows if (v := number(row["decode_tokens_per_s"])) is not None]
    hit_pct = [v for row in rows if (v := number(row["expert_cache_hit_pct"])) is not None]
    summary = [
        "# BhramaEngine latency run",
        "",
        f"- Run directory: {run_dir}",
        f"- Requests completed: {len(rows)}",
        f"- Engine timing records: {len(engine_requests)}",
        f"- Native stderr timing records: {len(native_log)}",
        f"- Engine PID: {startup.get('pid', 'n/a')}",
        f"- Mode: {startup.get('mode', 'n/a')}",
        "",
        "## Startup",
        "",
        "| Measurement | Value |",
        "|---|---:|",
        f"| Backend launch to engine spawn | {fmt(startup.get('launch_s'))} |",
        f"| Engine spawn to ready | {fmt(startup.get('init_s'))} |",
        f"| Total app launch to ready | {fmt(startup.get('ready_s'))} |",
        f"| Backend model SHA-256 verification | {fmt(startup.get('backend_verify_ms'))} ms |",
        f"| Native GGUF mapping | {fmt(startup.get('native_model_map_ms'))} ms |",
        f"| Native model initialization | {fmt(startup.get('native_model_init_ms'))} ms |",
        "",
        "## Aggregate request timings",
        "",
        "| Metric | Median | p95 | Samples |",
        "|---|---:|---:|---:|",
        f"| API first text chunk (s) | {fmt(statistics.median(api_ttft) if api_ttft else None)} | {fmt(percentile(api_ttft, .95))} | {len(api_ttft)} |",
        f"| Engine first token (s) | {fmt(statistics.median(engine_ttft) if engine_ttft else None)} | {fmt(percentile(engine_ttft, .95))} | {len(engine_ttft)} |",
        f"| Decode throughput (tokens/s) | {fmt(statistics.median(decode_tps) if decode_tps else None)} | {fmt(percentile(decode_tps, .95))} | {len(decode_tps)} |",
        f"| Expert cache hit rate (%) | {fmt(statistics.median(hit_pct) if hit_pct else None)} | {fmt(percentile(hit_pct, .95))} | {len(hit_pct)} |",
        "",
        "## Per-request data",
        "",
        "| # | Repeat | Prompt case | API TTFT s | Engine prefill s | Engine TTFT s | Decode tok/s | Cache hit % | Evictions |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        summary.append(
            f"| {row['index']} | {row['repeat']} | {row['case']} | {fmt(row['api_ttft_s'])} | "
            f"{fmt(row['engine_prefill_s'])} | {fmt(row['engine_ttft_s'])} | "
            f"{fmt(row['decode_tokens_per_s'])} | {fmt(row['expert_cache_hit_pct'], 1)} | {fmt(row['engine_evictions'], 0)} |"
        )

    if args.baseline:
        matches, mismatches, details = compare_ids(rows, args.baseline.resolve())
        summary.extend([
            "",
            "## Correctness comparison",
            "",
            f"- Exact generated token-ID matches: {matches}",
            f"- Token-ID mismatches: {mismatches}",
            f"- Token-ID traces unavailable or unpaired: {len(rows) - matches - mismatches}",
        ])
        summary.extend(details)
    else:
        summary.extend([
            "",
            "## Correctness comparison",
            "",
            "Not run. Compare this directory against a baseline with --baseline PATH to check exact generated token IDs.",
        ])

    summary.extend([
        "",
        "## Interpretation notes",
        "",
        "- API TTFT is the arrival time of the first text delta at the benchmark client.",
        "- Engine TTFT is measured inside BhramaEngine from request timing start to first emitted token.",
        "- API chunk intervals are not token intervals. Token interval columns use the native engine stderr interval trace.",
        "- Cache hit rate is calculated from per-request hit/miss deltas in engine.jsonl; it is not derived from cumulative MOE_CACHE output.",
        "- Missing engine records are left blank rather than estimated.",
        "- This report contains timings and token-ID hashes, not prompts or generated response text.",
        "",
    ])
    report_path = run_dir / "summary.md"
    report_path.write_text("\n".join(summary), encoding="utf-8")
    print(f"Wrote {csv_path}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()

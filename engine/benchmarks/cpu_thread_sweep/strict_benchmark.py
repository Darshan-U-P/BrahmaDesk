#!/usr/bin/env python3
"""Controlled CPU-only thread sweep for BhramaEngine (Windows)."""
from __future__ import annotations

import argparse
import csv
import ctypes
import ctypes.wintypes
import json
import os
import platform
import re
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_ENGINE = REPO_ROOT / "build" / "Release" / "BhramaEngine.exe"
DEFAULT_MODEL = Path(r"C:\Users\ASUS\AppData\Roaming\brahma-desk\models\Qwen2.5-3B-Instruct-Q4_K_M.gguf")
THREAD_COUNTS = [1, 2, 4, 8, 12, 16]
RUNS = 5
PROMPT = (
    "Please explain in a detailed, orderly way how a computer executes a program, "
    "from loading instructions through arithmetic, branching, and memory access. "
    "Use concrete steps and continue the explanation until it is complete."
)
FIELDS = [
    "run_id", "threads", "repetition", "status", "request_exit_code", "http_status",
    "server_exit_code", "server_stopped_intentionally", "model_loading_s", "warmup_s",
    "generated_tokens", "ttft_s", "generation_s", "decode_s", "decode_tok_s", "total_tok_s",
    "peak_ram_mb", "cpu_util_pct", "error",
]


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.wintypes.DWORD), ("PageFaultCount", ctypes.wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.wintypes.DWORD), ("dwHighDateTime", ctypes.wintypes.DWORD)]


def filetime_seconds(value: FILETIME) -> float:
    return ((value.dwHighDateTime << 32) | value.dwLowDateTime) / 10_000_000.0


def process_stats(pid: int) -> tuple[float, float]:
    """Return peak working-set MiB and cumulative CPU seconds for a process."""
    kernel32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
    kernel32.OpenProcess.restype = ctypes.wintypes.HANDLE
    handle = kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return 0.0, 0.0
    try:
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        peak = 0.0
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            peak = pmc.PeakWorkingSetSize / (1024.0 * 1024.0)
        created, exited, kernel, user = FILETIME(), FILETIME(), FILETIME(), FILETIME()
        cpu = 0.0
        if kernel32.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(exited),
                                    ctypes.byref(kernel), ctypes.byref(user)):
            cpu = filetime_seconds(kernel) + filetime_seconds(user)
        return peak, cpu
    finally:
        kernel32.CloseHandle(handle)


def power_scheme() -> str:
    try:
        p = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True, timeout=10)
        return (p.stdout or p.stderr).strip()
    except Exception as exc:
        return f"unavailable: {exc}"


def total_ram_mb() -> float | None:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.wintypes.DWORD), ("dwMemoryLoad", ctypes.wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    state = MEMORYSTATUSEX()
    state.dwLength = ctypes.sizeof(state)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
        return state.ullTotalPhys / (1024.0 * 1024.0)
    return None


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_health(port: int, proc: subprocess.Popen, timeout_s: float = 240) -> float:
    started = time.perf_counter()
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Engine exited during startup with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                if response.status == 200:
                    return time.perf_counter() - started
        except Exception:
            time.sleep(0.1)
    raise TimeoutError(f"Engine did not become healthy within {timeout_s:.0f}s")


def start_engine(engine: Path, model: Path, threads: int, context: int, log_path: Path):
    port = free_port()
    command = [str(engine), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
               "-c", str(context), "-t", str(threads), "-ngl", "0", "--load-mode", "cpu",
               "--attention-backend", "cpu"]
    log = log_path.open("w", encoding="utf-8", errors="replace", buffering=1)
    proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, text=True)
    proc._benchmark_log_handle = log
    try:
        startup_s = wait_health(port, proc)
    except Exception:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        log.close()
        raise
    time.sleep(0.1)
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    if not re.search(r"gpu_layers=0/\d+, mode=cpu->cpu", log_text):
        proc.terminate()
        proc.wait(timeout=10)
        log.close()
        raise RuntimeError("CPU-only check failed: engine log did not report zero GPU layers and cpu->cpu mode")
    return proc, port, startup_s, command


def stop_engine(proc: subprocess.Popen) -> tuple[int | None, bool]:
    intentional = proc.poll() is None
    if intentional:
        proc.terminate()
    try:
        code = proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        code = proc.wait(timeout=10)
    log = getattr(proc, "_benchmark_log_handle", None)
    if log and not log.closed:
        log.close()
    return code, intentional


def request_once(port: int, proc: subprocess.Popen, raw_dir: Path, name: str,
                 prompt: str, max_tokens: int) -> dict:
    body = {"model": "cpu-thread-sweep", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0.0, "stream": True}
    request_path = raw_dir / f"{name}.request.json"
    response_path = raw_dir / f"{name}.sse"
    error_path = raw_dir / f"{name}.error.txt"
    request_path.write_text(json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    started = time.perf_counter()
    first_token_at = None
    token_count = 0
    status = None
    done = False
    parse_errors = []
    try:
        with response_path.open("wb") as raw:
            try:
                response = urllib.request.urlopen(req, timeout=300)
            except urllib.error.HTTPError as exc:
                status = exc.code
                raw.write(exc.read())
                raise RuntimeError(f"HTTP {exc.code}") from exc
            with response:
                status = response.status
                for raw_line in response:
                    raw.write(raw_line)
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        done = True
                        break
                    try:
                        event = json.loads(data)
                        choice = event.get("choices", [{}])[0]
                        delta = choice.get("delta", {})
                        if choice.get("finish_reason") is None and "content" in delta:
                            token_count += 1  # Engine emits one SSE content callback per sampled token.
                            if first_token_at is None:
                                first_token_at = time.perf_counter()
                    except Exception as exc:
                        parse_errors.append(f"{type(exc).__name__}: {exc}")
        ended = time.perf_counter()
        peak, cpu = process_stats(proc.pid)
        error = "; ".join(parse_errors) or ("" if done else "stream ended without [DONE]")
        return {"request_exit_code": 0 if done and status == 200 and not parse_errors else 1,
                "http_status": status, "done": done, "generated_tokens": token_count,
                "ttft_s": first_token_at - started if first_token_at is not None else None,
                "generation_s": ended - started, "peak_ram_mb": peak, "cpu_end_s": cpu,
                "error": error}
    except Exception as exc:
        ended = time.perf_counter()
        peak, cpu = process_stats(proc.pid) if proc.poll() is None else (0.0, 0.0)
        error = f"{type(exc).__name__}: {exc}"
        error_path.write_text(error + "\n", encoding="utf-8")
        return {"request_exit_code": 1, "http_status": status, "done": False,
                "generated_tokens": token_count,
                "ttft_s": first_token_at - started if first_token_at is not None else None,
                "generation_s": ended - started, "peak_ram_mb": peak, "cpu_end_s": cpu, "error": error}


def make_row(run_id: str, threads: int, rep: int, result: dict, startup_s: float,
             warmup_s: float, cpu_before: float | None) -> dict:
    ttft = result.get("ttft_s")
    generation = result.get("generation_s")
    tokens = result.get("generated_tokens", 0)
    decode_s = max(0.0, generation - ttft) if ttft is not None and generation is not None else None
    decode_tps = ((tokens - 1) / decode_s) if decode_s and decode_s > 0 and tokens > 1 else None
    cpu_pct = None
    if cpu_before is not None and result.get("cpu_end_s") is not None and generation and generation > 0:
        cpu_pct = max(0.0, result["cpu_end_s"] - cpu_before) / generation * 100.0
    return {
        "run_id": run_id, "threads": threads, "repetition": rep,
        "status": "success" if result.get("request_exit_code") == 0 and decode_tps is not None else "failed",
        "request_exit_code": result.get("request_exit_code"), "http_status": result.get("http_status"),
        "server_exit_code": None, "server_stopped_intentionally": None,
        "model_loading_s": round(startup_s, 6), "warmup_s": round(warmup_s, 6),
        "generated_tokens": tokens, "ttft_s": round(ttft, 6) if ttft is not None else None,
        "generation_s": round(generation, 6) if generation is not None else None,
        "decode_s": round(decode_s, 6) if decode_s is not None else None,
        "decode_tok_s": round(decode_tps, 6) if decode_tps is not None else None,
        "total_tok_s": round(tokens / generation, 6) if generation and generation > 0 else None,
        "peak_ram_mb": round(result["peak_ram_mb"], 3) if result.get("peak_ram_mb") is not None else None,
        "cpu_util_pct": round(cpu_pct, 3) if cpu_pct is not None else None,
        "error": result.get("error", ""),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in FIELDS} for row in rows)


def aggregate(rows: list[dict]) -> list[dict]:
    groups = []
    for threads in THREAD_COUNTS:
        all_rows = [row for row in rows if row["threads"] == threads]
        good = [row for row in all_rows if row["status"] == "success"]
        rates = [float(row["decode_tok_s"]) for row in good]
        ttfts = [float(row["ttft_s"]) for row in good if row.get("ttft_s") is not None]
        ram = [float(row["peak_ram_mb"]) for row in good if row.get("peak_ram_mb") is not None]
        mean = statistics.mean(rates) if rates else None
        std = statistics.stdev(rates) if len(rates) > 1 else (0.0 if rates else None)
        groups.append({
            "threads": threads, "successful_runs": len(good), "failed_runs": len(all_rows) - len(good),
            "mean_tok_s": mean, "median_tok_s": statistics.median(rates) if rates else None,
            "stddev_tok_s": std, "cv_pct": std / mean * 100.0 if mean and std is not None else None,
            "min_tok_s": min(rates) if rates else None, "max_tok_s": max(rates) if rates else None,
            "mean_ttft_s": statistics.mean(ttfts) if ttfts else None,
            "mean_generation_s": statistics.mean(float(row["generation_s"]) for row in good) if good else None,
            "peak_ram_mb": max(ram) if ram else None,
            "mean_cpu_util_pct": statistics.mean(float(row["cpu_util_pct"]) for row in good
                                                   if row.get("cpu_util_pct") is not None)
            if any(row.get("cpu_util_pct") is not None for row in good) else None,
        })
    return groups


def render_svg(path: Path, title: str, ylabel: str, points: list[tuple[int, float | None, float | None]],
               color: str, suffix: str = "") -> None:
    width, height, left, right, top, bottom = 820, 470, 88, 28, 58, 70
    plot_w, plot_h = width - left - right, height - top - bottom
    valid = [(i, y, err) for i, (_, y, err) in enumerate(points) if y is not None]
    if not valid:
        return
    ymax = max(float(y) + float(err or 0) for _, y, err in valid)
    ymax = ymax * 1.15 if ymax > 0 else 1.0
    px = lambda i: left + i * plot_w / max(1, len(points) - 1)
    py = lambda value: top + plot_h * (1.0 - value / ymax)
    e = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
         '<rect width="100%" height="100%" fill="white"/>',
         f'<text x="{width/2}" y="30" text-anchor="middle" font-family="Arial" font-size="20">{escape(title)}</text>']
    for tick in range(6):
        value = ymax * tick / 5.0
        y = py(value)
        e.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#ddd"/>')
        e.append(f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="12">{value:.2f}{suffix}</text>')
    e += [f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#444"/>',
          f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#444"/>']
    for i, (threads, _, _) in enumerate(points):
        e.append(f'<text x="{px(i):.1f}" y="{height-bottom+24}" text-anchor="middle" font-family="Arial" font-size="13">{threads}</text>')
    e += [f'<text x="{width/2}" y="{height-18}" text-anchor="middle" font-family="Arial" font-size="14">Worker threads</text>',
          f'<text transform="translate(22 {height/2}) rotate(-90)" text-anchor="middle" font-family="Arial" font-size="14">{escape(ylabel)}</text>']
    coords = []
    for i, value, err in valid:
        x, y = px(i), py(float(value))
        coords.append(f"{x:.1f},{y:.1f}")
        if err is not None:
            y1, y2 = py(max(0.0, float(value) - float(err))), py(float(value) + float(err))
            e += [f'<line x1="{x:.1f}" y1="{y1:.1f}" x2="{x:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="2"/>',
                  f'<line x1="{x-5:.1f}" y1="{y1:.1f}" x2="{x+5:.1f}" y2="{y1:.1f}" stroke="{color}" stroke-width="2"/>',
                  f'<line x1="{x-5:.1f}" y1="{y2:.1f}" x2="{x+5:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="2"/>']
        e.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}"/>')
    e += [f'<polyline points="{" ".join(coords)}" fill="none" stroke="{color}" stroke-width="2"/>', "</svg>"]
    path.write_text("\n".join(e), encoding="utf-8")


def write_graphs(out: Path, groups: list[dict]) -> list[str]:
    definitions = [
        ("threads_mean_tps.svg", "Threads vs mean decode throughput", "Decode tokens / second",
         [(g["threads"], g["mean_tok_s"], g["stddev_tok_s"]) for g in groups], "#1769aa", ""),
        ("threads_median_tps.svg", "Threads vs median decode throughput", "Decode tokens / second",
         [(g["threads"], g["median_tok_s"], g["stddev_tok_s"]) for g in groups], "#16835d", ""),
        ("threads_ttft.svg", "Threads vs mean time to first token", "Seconds",
         [(g["threads"], g["mean_ttft_s"], None) for g in groups], "#b05b13", "s"),
        ("threads_variability.svg", "Threads vs throughput variability", "Coefficient of variation (%)",
         [(g["threads"], g["cv_pct"], None) for g in groups], "#8d4aa5", "%"),
    ]
    for name, title, ylabel, points, color, suffix in definitions:
        render_svg(out / name, title, ylabel, points, color, suffix)
    return [d[0] for d in definitions]


def fmt(value, digits=2) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def write_report(path: Path, metadata: dict, groups: list[dict], graph_names: list[str], rows: list[dict]) -> None:
    # Only complete five-run groups participate in rankings or recommendations.
    valid = [g for g in groups if g["successful_runs"] == RUNS and g["failed_runs"] == 0
             and g["mean_tok_s"] is not None]
    best_mean = max(valid, key=lambda g: g["mean_tok_s"]) if valid else None
    best_median = max(valid, key=lambda g: g["median_tok_s"]) if valid else None
    consistent = min([g for g in valid if g["cv_pct"] is not None], key=lambda g: g["cv_pct"], default=None)
    lines = [
        "# CPU thread-sweep benchmark", "",
        f"Run ID: {metadata['run_id']}  ", f"Model: {metadata['model_path']} ({metadata['model_size_mb']:.1f} MiB)  ",
        f"CPU: {metadata['cpu_name']} ({metadata['logical_processors']} logical processors)  ",
        f"Power scheme: {metadata['power_scheme']}", "",
        "## Configuration", "",
        "CPU-only: load mode cpu, GPU layers 0, attention backend cpu; FlashKV disabled.",
        f"Context {metadata['context']}; max generation {metadata['max_tokens']} tokens; temperature 0.0.",
        f"One {metadata['warmup_tokens']}-token-cap warmup and five measured repetitions per setting.",
        "The exact same measured prompt and settings are used each repetition. Short cache-reset requests between measurements prevent prefix-cache reuse; these are unmeasured and saved under raw/.",
        "Model load/startup time is recorded separately and excluded from inference TTFT and generation time.",
        "Decode tok/s = (sampled SSE token events - 1) / (generation wall time - TTFT). The engine emits one content SSE event per sampled token.",
        "Peak RAM is the process peak working set reported by Windows. CPU utilization is process CPU time divided by request wall time and can exceed 100%.", "",
        "## Results", "",
        "| Threads | Successful / failed | Mean tok/s | Median tok/s | Std dev | Mean TTFT | Peak RAM | CV |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g in groups:
        lines.append(f"| {g['threads']} | {g['successful_runs']} / {g['failed_runs']} | {fmt(g['mean_tok_s'])} | "
                     f"{fmt(g['median_tok_s'])} | {fmt(g['stddev_tok_s'])} | {fmt(g['mean_ttft_s'], 3)} s | "
                     f"{fmt(g['peak_ram_mb'], 1)} MiB | {fmt(g['cv_pct'], 1)}% |")
    if best_mean:
        lines += ["", f"Highest mean: **{best_mean['threads']} threads** ({best_mean['mean_tok_s']:.2f} tok/s)."]
    if best_median:
        lines.append(f"Best median: **{best_median['threads']} threads** ({best_median['median_tok_s']:.2f} tok/s).")
    if consistent:
        lines.append(f"Most consistent by coefficient of variation: **{consistent['threads']} threads** ({consistent['cv_pct']:.1f}%).")
    changes = [(a, b, (b["mean_tok_s"] / a["mean_tok_s"] - 1) * 100)
               for a, b in zip(valid, valid[1:]) if a["mean_tok_s"]]
    plateau = next((x for x in changes if x[2] <= 5.0), None)
    if plateau:
        lines.append(f"Diminishing returns begin by {plateau[1]['threads']} threads: {plateau[0]['threads']}→{plateau[1]['threads']} changes mean throughput {plateau[2]:+.1f}% (5% plateau threshold).")
    declines = [x for x in changes if x[2] < 0]
    lines.append("Adjacent declines: " + (", ".join(f"{a['threads']}→{b['threads']} {d:.1f}%" for a, b, d in declines) if declines else "none observed.") )
    if best_mean:
        lines.append(f"Recommended default for this model/hardware: **{best_mean['threads']} threads**, chosen by five-run mean; consider median and variability too.")
    lines += ["", "## Interpretation", "",
              "No Windows memory-bandwidth counter was collected. Throughput scaling is measured; bandwidth saturation, synchronization, scheduler overhead, and thermal limits are possible explanations, not directly measured causes.",
              "The OS may retain model pages between thread settings. Startup time is measured separately. Cache-reset requests are excluded from the five measured repetitions.", "", "## Graphs", ""]
    for name in graph_names:
        lines += [f"### {name.replace('_', ' ').replace('.svg', '').title()}", "", f"![{name}]({name})", ""]
    lines += ["## Artifacts", "", "results.csv has one row per measured repetition, including failures. summary.json contains configuration and aggregates. raw/ contains server logs, request payloads, full SSE responses, metadata, and error text.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def run_validation(engine: Path, model: Path, out: Path, context: int) -> None:
    raw = out / "raw"
    raw.mkdir()
    proc = None
    try:
        proc, port, startup_s, command = start_engine(engine, model, 1, context, raw / "validation_server.log")
        _, cpu_before = process_stats(proc.pid)
        result = request_once(port, proc, raw, "validation", "Short validation request. " + PROMPT, 8)
        row = make_row("validation", 1, 1, result, startup_s, 0.0, cpu_before)
        if row["status"] != "success" or not row["ttft_s"] or not (raw / "validation.sse").stat().st_size:
            raise RuntimeError(f"validation extraction failed: {result.get('error')}")
        write_csv(out / "validation.csv", [row])
        (out / "validation.json").write_text(json.dumps({
            "status": "passed", "command": command, "startup_s": startup_s, "row": row,
            "raw_sse_bytes": (raw / "validation.sse").stat().st_size,
        }, indent=2), encoding="utf-8")
    finally:
        if proc:
            code, intentional = stop_engine(proc)
            (raw / "validation_server_exit.json").write_text(json.dumps(
                {"exit_code": code, "stopped_intentionally": intentional}, indent=2), encoding="utf-8")


def write_failure_row(threads: int, rep: int, error: str, startup_s: float, warmup_s: float) -> dict:
    return {"run_id": f"t{threads:02d}_r{rep:02d}", "threads": threads, "repetition": rep,
            "status": "failed", "request_exit_code": 1, "http_status": None,
            "server_exit_code": None, "server_stopped_intentionally": None,
            "model_loading_s": round(startup_s, 6), "warmup_s": round(warmup_s, 6),
            "generated_tokens": 0, "ttft_s": None, "generation_s": None, "decode_s": None,
            "decode_tok_s": None, "total_tok_s": None, "peak_ram_mb": None, "cpu_util_pct": None,
            "error": error}


def run_sweep(engine: Path, model: Path, out: Path, args) -> None:
    raw = out / "raw"
    raw.mkdir()
    rows, configs = [], {}
    # Alternate low and high counts to reduce monotonic order bias.
    run_order = [1, 8, 2, 12, 4, 16]
    for threads in run_order:
        prefix, proc, startup_s, warmup_s = f"threads_{threads:02d}", None, 0.0, 0.0
        command, thread_rows = [], []
        try:
            proc, port, startup_s, command = start_engine(engine, model, threads, args.context,
                                                          raw / f"{prefix}_server.log")
            _, cpu_before = process_stats(proc.pid)
            warmup = request_once(port, proc, raw, f"{prefix}_warmup",
                                  "Warmup request. " + PROMPT, args.warmup_tokens)
            warmup_s = warmup.get("generation_s") or 0.0
            configs[str(threads)] = {"command": command, "model_loading_s": startup_s,
                                     "warmup": warmup, "warmup_s": warmup_s,
                                     "warmup_status": "success" if warmup.get("request_exit_code") == 0 else "failed"}
            if warmup.get("request_exit_code") != 0 or not warmup.get("generated_tokens"):
                raise RuntimeError(f"warmup failed: {warmup.get('error') or 'no generated tokens'}")
            reset_ok = True
            for rep in range(1, args.repetitions + 1):
                run_id = f"t{threads:02d}_r{rep:02d}"
                _, cpu_start = process_stats(proc.pid)
                result = request_once(port, proc, raw, run_id, PROMPT, args.max_tokens)
                row = make_row(run_id, threads, rep, result, startup_s, warmup_s, cpu_start)
                thread_rows.append(row)
                (raw / f"{run_id}.metadata.json").write_text(json.dumps(
                    {**row, "prompt": PROMPT, "cache_reset_after": rep < args.repetitions}, indent=2), encoding="utf-8")
                if rep < args.repetitions:
                    breaker = request_once(port, proc, raw, f"{prefix}_cache_reset_{rep:02d}",
                                           f"Cache-reset marker {rep}. Reply with one word.", 1)
                    (raw / f"{prefix}_cache_reset_{rep:02d}.metadata.json").write_text(
                        json.dumps(breaker, indent=2), encoding="utf-8")
                    if breaker.get("request_exit_code") != 0:
                        reset_ok = False
                        for missing in range(rep + 1, args.repetitions + 1):
                            thread_rows.append(write_failure_row(
                                threads, missing, "Skipped: cache-reset request failed, so prefix-cache contamination could not be ruled out.",
                                startup_s, warmup_s))
                        break
            configs[str(threads)]["cache_reset_requests"] = max(0, min(args.repetitions, len(thread_rows)) - 1)
            configs[str(threads)]["cache_reset_success"] = reset_ok
            rows.extend(thread_rows)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            (raw / f"{prefix}_setup_error.txt").write_text(error + "\n", encoding="utf-8")
            configs.setdefault(str(threads), {"command": command, "model_loading_s": startup_s,
                                              "warmup_s": warmup_s, "setup_error": error})
            seen = {r["repetition"] for r in thread_rows}
            for rep in range(1, args.repetitions + 1):
                if rep not in seen:
                    thread_rows.append(write_failure_row(threads, rep, error, startup_s, warmup_s))
            rows.extend(thread_rows)
        finally:
            if proc:
                code, intentional = stop_engine(proc)
                configs.setdefault(str(threads), {})["server_exit_code"] = code
                configs[str(threads)]["server_stopped_intentionally"] = intentional
                for row in thread_rows:
                    row["server_exit_code"] = code
                    row["server_stopped_intentionally"] = intentional

    write_csv(out / "results.csv", rows)
    groups = aggregate(rows)
    graph_names = write_graphs(out, groups)
    metadata = {
        "run_id": args.run_id, "created_utc": args.created_utc,
        "engine_path": str(engine), "model_path": str(model),
        "model_size_bytes": model.stat().st_size, "model_size_mb": model.stat().st_size / (1024.0 * 1024.0),
        "engine_version": args.engine_version, "engine_revision": args.engine_revision,
        "cpu_name": platform.processor() or "unknown", "logical_processors": os.cpu_count(),
        "total_ram_mb": total_ram_mb(), "power_scheme": args.power_scheme,
        "power_scheme_after": power_scheme(), "context": args.context, "max_tokens": args.max_tokens,
        "warmup_tokens": args.warmup_tokens, "repetitions": args.repetitions,
        "thread_counts": THREAD_COUNTS, "thread_run_order": run_order,
        "execution": "CPU only", "load_mode": "cpu", "gpu_layers": 0,
        "attention_backend": "cpu", "kv_backend": "ContiguousKVCacheStorage (FlashKV disabled)",
        "measured_prompt": PROMPT, "same_prompt_for_all_measured_runs": True,
        "prefix_cache_control": "short unmeasured cache-reset request between repetitions",
        "memory_bandwidth_counters": "not collected", "thread_configs": configs,
    }
    (out / "summary.json").write_text(json.dumps(
        {"metadata": metadata, "thread_summary": groups, "runs": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    write_report(out / "report.md", metadata, groups, graph_names, rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=DEFAULT_ENGINE)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output-root", type=Path, default=SCRIPT_DIR / "runs")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--warmup-tokens", type=int, default=16)
    parser.add_argument("--repetitions", type=int, default=RUNS)
    args = parser.parse_args()
    if os.name != "nt":
        print("Windows process counters are required for this benchmark.", file=sys.stderr)
        return 2
    if not args.model.is_file():
        print(f"Requested model is unavailable: {args.model}", file=sys.stderr)
        return 2
    if not args.engine.is_file():
        print(f"Engine executable is unavailable: {args.engine}", file=sys.stderr)
        return 2
    if not args.validate_only and args.repetitions != RUNS:
        print("The full sweep requires exactly five measured repetitions.", file=sys.stderr)
        return 2
    version = subprocess.run([str(args.engine), "--version"], capture_output=True, text=True, timeout=20)
    if version.returncode:
        print(f"Engine version check failed with code {version.returncode}: {version.stderr}", file=sys.stderr)
        return 2
    args.engine_version = version.stdout.strip()
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                         capture_output=True, text=True, timeout=10)
    args.engine_revision = git.stdout.strip() if git.returncode == 0 else "unknown"
    args.power_scheme = power_scheme()
    args.created_utc = datetime.now(timezone.utc).isoformat()
    args.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    out = args.output_root / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    (out / "engine_version.txt").write_text(args.engine_version + "\n", encoding="utf-8")
    print(f"Run directory: {out}")
    print(f"Model: {args.model} ({args.model.stat().st_size / (1024*1024):.1f} MiB)")
    print("CPU-only enforcement: load mode cpu, GPU layers 0, attention backend cpu")
    if args.validate_only:
        try:
            run_validation(args.engine, args.model, out, args.context)
        except Exception as exc:
            (out / "validation_error.txt").write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
            print(f"Validation failed; artifacts preserved in {out}: {exc}", file=sys.stderr)
            return 1
        print(f"Validation passed; CSV and raw SSE are in {out}")
        return 0
    try:
        run_sweep(args.engine, args.model, out, args)
    except Exception as exc:
        (out / "runner_error.txt").write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
        print(f"Benchmark stopped; partial artifacts preserved in {out}: {exc}", file=sys.stderr)
        return 1
    print(f"Benchmark complete. Results: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

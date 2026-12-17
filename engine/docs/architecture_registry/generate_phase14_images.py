#!/usr/bin/env python3
"""Regenerate the README's Phase 14 audit charts from archived benchmark data."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "images"
OUT.mkdir(parents=True, exist_ok=True)


def label(x: float, y: float, value: str, size: int = 15, color: str = "#263244", weight: str = "normal") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" font-weight="{weight}">{html.escape(value)}</text>'


def base_svg(title: str, subtitle: str, width: int, height: int, body: str) -> str:
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">
<title>{html.escape(title)}</title><desc>{html.escape(subtitle)}</desc>
<rect width="100%" height="100%" rx="18" fill="#f7f9fc"/>
{label(32, 42, title, 25, "#14243a", "700")}
{label(32, 70, subtitle, 14, "#526276")}
{body}</svg>'''


def write_svg(name: str, contents: str) -> None:
    (OUT / name).write_text(contents, encoding="utf-8")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def decode_chart() -> None:
    summary_path = ROOT / "benchmarks/cuda_persistent_pipeline/runs/20261216T205438Z_d5b8ae6d/summary.json"
    data = json.loads(summary_path.read_text(encoding="utf-8-sig"))["summary"]
    series = [("CPU · 8 threads", data["cpu8"]), ("CUDA · auto offload", data["gpu"]), ("CPU · 12 threads", data["cpu12"])]
    w, h = 1000, 500
    left, right, top, bottom = 90, 30, 112, 105
    plot_h = h - top - bottom
    max_value = max(item["mean_tok_s"] + item["stdev_tok_s"] for _, item in series) * 1.15
    body = []
    for tick in range(0, 26, 5):
        y = top + plot_h * (1 - tick / max_value)
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{w-right}" y2="{y:.1f}" stroke="#dbe3ed"/>')
        body.append(label(left - 50, y + 5, str(tick), 13, "#65758a"))
    bw, gap = 170, 90
    colors = ["#718096", "#2274d1", "#94a3b8"]
    for i, ((name, values), color) in enumerate(zip(series, colors)):
        x = left + 80 + i * (bw + gap)
        mean, sd = values["mean_tok_s"], values["stdev_tok_s"]
        bh = plot_h * mean / max_value
        y = top + plot_h - bh
        body.append(f'<rect x="{x}" y="{y:.1f}" width="{bw}" height="{bh:.1f}" rx="8" fill="{color}"/>')
        err = plot_h * sd / max_value
        mid = y
        body.append(f'<line x1="{x+bw/2}" y1="{mid-err:.1f}" x2="{x+bw/2}" y2="{mid+err:.1f}" stroke="#14243a" stroke-width="2"/>')
        body.append(f'<line x1="{x+bw/2-12}" y1="{mid-err:.1f}" x2="{x+bw/2+12}" y2="{mid-err:.1f}" stroke="#14243a" stroke-width="2"/>')
        body.append(label(x + 34, y - err - 12, f"{mean:.2f} ± {sd:.2f}", 15, "#14243a", "700"))
        body.append(label(x + 2, h - 55, name, 14, "#334155"))
    body.append(label(32, h - 20, "Decode throughput (tokens/s); bars show 5-run mean ± standard deviation.", 13, "#526276"))
    write_svg("phase14_decode_baseline.svg", base_svg("Archived dense-model decode benchmark", "Qwen2.5-3B Q4_K_M · context 512 · 64 generated tokens · five runs per mode", w, h, "\n".join(body)))


def prefill_chart() -> None:
    rows = read_rows(ROOT / "benchmarks/step11_runs/summary.csv")
    selected = {mode: {int(r["length"]): float(r["pps"]) for r in rows if r["mode"] == mode} for mode in ("old_off", "batch", "chunk")}
    lengths = [128, 512, 1024, 2048, 4096, 8192]
    names = [("old_off", "Reference"), ("batch", "Batched 64"), ("chunk", "Batched 17")]
    colors = {"old_off": "#64748b", "batch": "#168a65", "chunk": "#e0a12d"}
    w, h = 1100, 520
    left, right, top, bottom = 85, 30, 112, 105
    plot_w, plot_h = w-left-right, h-top-bottom
    max_value = 90
    body = []
    for tick in range(0, 91, 15):
        y = top + plot_h * (1 - tick / max_value)
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{w-right}" y2="{y:.1f}" stroke="#dbe3ed"/>')
        body.append(label(left - 45, y + 5, str(tick), 13, "#65758a"))
    group_w = plot_w / len(lengths)
    bw = 24
    for gi, length in enumerate(lengths):
        gx = left + gi * group_w
        for si, (mode, _) in enumerate(names):
            val = selected[mode][length]
            bh = plot_h * val / max_value
            x = gx + 20 + si * (bw + 6)
            y = top + plot_h - bh
            body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw}" height="{bh:.1f}" rx="4" fill="{colors[mode]}"/>')
            if gi == len(lengths)-1:
                body.append(label(x - 6, y - 8, f"{val:.1f}", 11, colors[mode], "700"))
        body.append(label(gx + 26, h - 56, str(length), 13, "#334155"))
    for i, (mode, name) in enumerate(names):
        x = left + 210 + i * 215
        body.append(f'<rect x="{x}" y="88" width="16" height="16" rx="3" fill="{colors[mode]}"/>')
        body.append(label(x + 24, 101, name, 13, "#334155"))
    body.append(label(32, h - 20, "Prompt-extension rate (new prompt tokens/s). One progressive extension per context point; not five independent cold prompts.", 12, "#526276"))
    write_svg("phase14_prefill_baseline.svg", base_svg("Archived Step 11 prompt-prefill comparison", "Qwen2.5-3B Q4_K_M · context capacity 8,256 · batch sizes 64 and 17 · temperature 0", w, h, "\n".join(body)))


def sparse_quality_chart() -> None:
    perf = read_rows(ROOT / "benchmarks/step12_runs/performance.csv")
    qual = read_rows(ROOT / "benchmarks/step12_runs/quality.csv")
    p = {r["mode"]: r for r in perf if r["length"] == "8192" and r["run"] == "20261217_075619" or (r["length"] == "8192" and r["mode"] in ("recent", "importance", "hybrid", "hybrid25"))}
    q = {r["mode"]: r for r in qual if r["length"] == "8192"}
    modes = [("exact", "Exact"), ("recent", "Recent 50%"), ("importance", "Importance 50%"), ("hybrid", "Hybrid 50%"), ("hybrid25", "Hybrid 25%")]
    # Exact and sparse modes have one 12-piece forced continuation each at 8K.
    w, h = 1080, 560
    left, top, row_gap, bw = 210, 138, 68, 590
    max_tps = 8.0
    body = []
    for tick in range(0, 9, 2):
        x = left + bw * tick / max_tps
        body.append(f'<line x1="{x:.1f}" y1="{top-15}" x2="{x:.1f}" y2="{top+row_gap*5-14}" stroke="#dbe3ed"/>')
        body.append(label(x - 7, top + row_gap*5 + 15, str(tick), 12, "#65758a"))
    for i, (mode, name) in enumerate(modes):
        row = p[mode]
        quality = q[mode]
        val = float(row["all_tps_mean"])
        y = top + i * row_gap
        body.append(label(32, y + 24, name, 14, "#334155", "700"))
        body.append(f'<rect x="{left}" y="{y}" width="{bw*val/max_tps:.1f}" height="32" rx="6" fill="#2274d1"/>')
        same = quality["identical"].lower() == "true"
        col = "#168a65" if same else "#c75043"
        body.append(label(left + bw + 20, y + 23, f"{val:.2f} tok/s · {'same' if same else 'changed'} output", 13, col, "700"))
    body.append(label(32, h - 29, "At 8,192-token context · all modes sampled 2,854 MiB peak device memory · exact remains the quality control.", 12, "#526276"))
    write_svg("phase14_sparse_quality_tradeoff.svg", base_svg("Archived Step 12 sparse-attention trade-off", "Qwen2.5-3B Q4_K_M · 12-token forced continuation · 8K context · speed is not an MoE result", w, h, "\n".join(body)))


def architecture_chart() -> None:
    w, h = 1200, 610
    cards = [
        ("Qwen3 MoE", "linear router → softmax over E → top-K", "Optional selected-score renormalization", "No shared expert in the documented Qwen3-MoE block", "SwiGLU experts; some layer configs permit dense MLP layers", "#2274d1"),
        ("Mixtral", "linear router → softmax over E → top-2", "Renormalize the selected scores", "No shared expert in the documented Mixtral block", "Mistral decoder + routed SwiGLU experts", "#168a65"),
        ("DeepSeek V2/V3", "Not a plain top-K policy", "Group limits / score correction / scaling vary by generation", "Shared expert branch plus fine-grained routed experts", "MLA is a separate attention and KV-cache subsystem", "#bd6f21"),
        ("GPT-OSS", "biased affine router → top-4 logits", "Softmax over selected logits", "No shared expert branch in the published block", "SwiGLU experts; sparse/local attention is separate", "#8b5cf6"),
    ]
    body = []
    cw, ch, gap = 542, 210, 32
    for i, (title, route, weights, shared, scope, color) in enumerate(cards):
        x = 32 + (i % 2) * (cw + gap)
        y = 105 + (i // 2) * (ch + 25)
        body.append(f'<rect x="{x}" y="{y}" width="{cw}" height="{ch}" rx="14" fill="white" stroke="#d5dfeb" stroke-width="2"/>')
        body.append(f'<rect x="{x}" y="{y}" width="9" height="{ch}" rx="4" fill="{color}"/>')
        body.append(label(x + 24, y + 34, title, 20, color, "700"))
        for j, text in enumerate((route, weights, shared, scope)):
            body.append(label(x + 24, y + 74 + j * 31, text, 13, "#334155"))
    body.append(label(32, h - 22, "Architecture comparison from upstream model specifications; a design reference, not evidence of BhramaEngine support.", 12, "#526276"))
    write_svg("phase14_architecture_routing.svg", base_svg("MoE policies differ by architecture", "Phase 14 design boundary · preserve router semantics, expert layout, and non-MoE attention behavior per adapter", w, h, "\n".join(body)))


if __name__ == "__main__":
    decode_chart()
    prefill_chart()
    sparse_quality_chart()
    architecture_chart()
    print(f"Wrote SVG audit visuals to {OUT}")

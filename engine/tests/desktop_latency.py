"""Desktop MoE path. Check all output floats as well as the sampled token IDs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from native_hybrid import fixture


def generate(exe, model, mode, tokens, placement="cpu", warm=None):
    log = model.with_suffix(".jsonl")
    logits = model.with_suffix(".bin")
    log.unlink(missing_ok=True)
    logits.unlink(missing_ok=True)
    env = dict(os.environ, BHRAMA_DESKTOP_LATENCY=mode, BHRAMA_LATENCY_LOG=str(log),
               BHRAMA_EVAL_LOGITS=str(logits), BHRAMA_EVAL_COUNT=str(tokens))
    args = [exe, "-m", str(model), "-p", "abcdab", "-n", str(tokens), "--temp", "0",
            "--load-mode", placement, "--weight-stream-mb", "2", "-t", "3"]
    if warm is not None:
        args.extend(["--ssd-cache-dir", str(model.parent / "cache"), "-ngl", "1"])
    run = subprocess.run(args, env=env, capture_output=True, timeout=20)
    assert run.returncode == 0, run.stderr
    load, prompt, result = map(json.loads, log.read_text().splitlines())
    if placement == "cpu":
        assert load["gpu_layers"] == 0
    if warm is not None:
        assert bool(load["cache_hit"]) == warm
    assert prompt["prefix"] == 0 and prompt["input"] > 1
    assert result["ids"] and result["prefill_ms"] > 0
    if mode == "full" and tokens == 1:
        assert result["decode"]["cpu_experts"] == 0
    raw = logits.read_bytes()
    assert len(raw) == tokens * 5 * 4
    return run.stdout, result["ids"], raw, load["gpu_layers"]


with tempfile.TemporaryDirectory() as folder:
    model = Path(folder)/"tiny.gguf"
    fixture(model, False, heads=False, quant=True, qwen=True, desktop=True)
    for count in [1, 7]:
        expected = generate(sys.argv[1], model, "off", count)
        for variant in ["mapped", "grouped", "full"]:
            assert generate(sys.argv[1], model, variant, count) == expected, variant
    print("Quantized Qwen MoE output IDs and logits matched for all desktop latency variants.")
    # A fresh process must reconstruct the routers even with a BCA1 hit.
    for placement in ["cpu", "cpu+ram+gpu"]:
        cache = model.parent / "cache"
        for entry in cache.glob("*.bcache"):
            entry.unlink()
        cold = generate(sys.argv[1], model, "off", 7, placement, False)
        warm = generate(sys.argv[1], model, "off", 7, placement, True)
        assert cold == warm, placement
        print(placement, "cold/warm logits, IDs and offload parity, GPU layers", cold[-1])

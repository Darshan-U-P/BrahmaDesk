"""Wall-clock policy for KV benchmark engine processes (including warmups)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llamacpp_comparison"))
import run

MAX_SECONDS = 120


def run_engine(command, gpu, tokens, timeout=MAX_SECONDS):
    if not 0 < timeout <= MAX_SECONDS:
        raise ValueError(f"timeout must be between 1 and {MAX_SECONDS} seconds")
    return run.run(command, gpu, timeout, tokens, hard_deadline=True)

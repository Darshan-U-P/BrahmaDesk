"""End-to-end streamed FFN parity, including misses and independent draft heads."""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from native_reference import write


def fixture(path, numbered, heads=True, quant=False, qwen=False, n=256, desktop=False):
    eye = np.eye(n)
    w = {"token_embd.weight": eye[:4], "output_norm.weight": np.ones(n)}
    if heads:
        w["mtp.2.weight"] = eye[:4]
        w["mtp.3.weight"] = -eye[:4]  # deliberately wrong second guess
    rng = np.random.default_rng(177)
    for layer in range(2):
        p = f"blk.{layer}."
        w[p+"attn_norm.weight"] = w[p+"ffn_norm.weight"] = np.ones(n)
        for name in ("q", "k", "v", "output"):
            w[p+"attn_"+name+".weight"] = eye * .05
        if qwen:
            w[p+"attn_q_norm.weight"] = w[p+"attn_k_norm.weight"] = np.ones(n)
        w[p+"ffn_gate_inp.weight"] = eye[:4]
        for name in ("gate", "up", "down"):
            values = rng.normal(size=(4,n,n)) * .012
            if numbered:
                for i, matrix in enumerate(values):
                    w[p+f"ffn_{name}.{i}.weight"] = matrix
            else:
                w[p+f"ffn_{name}_exps.weight"] = values
    extra = dict(feed_forward_length=n, expert_feed_forward_length=n, context_length=128) if desktop else {}
    write(path, "llama" if numbered else ("qwen3moe" if qwen else "mixtral"),
          dict(embedding_length=n, block_count=2, expert_count=4, expert_used_count=2 if quant else 1,
               **{"attention.head_count":1}, **extra), w, expert_q8=quant)


def run(path,*args,fail=False):
    p = subprocess.run([sys.argv[1],"--experimental-cpu","-m",str(path),
                        "--token-ids","0,1,1,0","-n","7","--trace-logits",*args],
                       text=True,capture_output=True,timeout=60)
    if fail:
        assert p.returncode and fail in p.stderr, p.stderr
        return
    assert not p.returncode,p.stderr
    stats = {k:int(v) for k,v in re.findall(r"(\w+)=(\d+)",p.stderr)}
    logits = np.fromstring(p.stderr.split("logits ")[1].splitlines()[0],sep=" ")
    print(args,stats,p.stdout.strip())
    return p.stdout,logits,stats


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
        path = Path(tmp)/"experts.gguf"
        fixture(path,False)
        expected,reference,_ = run(path)
        gpu = "cuda" in sys.argv[2:]
        for numbered in (False, True):
            fixture(path,numbered)
            for disabled in (False,True):
                options=["--weight-stream-mb","2","--weight-cache-mb","1","--mtp","3"]
                if gpu:
                    options+=["--expert-vram-mb","2"]
                if disabled:
                    options+=["--no-expert-prefetch"]
                output,logits,s=run(path,*options)
                assert output==expected
                np.testing.assert_allclose(logits,reference,atol=2e-5,rtol=1e-5)
                assert s["bytes"]>0 and s["checked"]>s["accepted"]>0
                if disabled:
                    assert s["predicted"]==s["prefetch_bytes"]==0
                else:
                    assert 0<s["matched"]<s["predicted"] and s["prefetch_bytes"]>0
                    assert s["gpu_hits" if gpu else "ram_hits"]>0
                if gpu:
                    assert s["cuda_kernels"] and s["gpu_upload"] and s["gpu_peak_cached"]<=1048576
            run(path,"--mtp","4",fail="missing mtp.4.weight")
        fixture(path,False,False)
        out,_,s=run(path,"--mtp","4")
        assert out==expected and s["checked"]>0
        if not gpu:
            run(path,"--expert-vram-mb","8",fail="CPU-only")

        fixture(path,False,quant=True)
        base,ref,_=run(path)
        for placement in ("auto","mapped"):
            result,scores,stats=run(path,"--placement",placement,"--expert-vram-mb","2","--weight-stream-mb","1")
            assert result==base
            np.testing.assert_allclose(scores,ref,atol=2e-5,rtol=1e-5)
        run(path,"--placement","mapped","--shared-host-mb","64",fail="unconstrained")
        for numbered in (False,True):
            fixture(path,numbered,quant=True)
            options=["--flash-kv-dir",str(Path(tmp)/str(numbered)),"--weight-stream-mb","2",
                     "--weight-cache-mb","1","--mtp","3"]
            if gpu:
                options+=["--kv-vram-mb","2","--expert-vram-mb","2"]
            result,scores,s=run(path,*options)
            assert result==base and s["matched"]>0 and s["bytes"]>0
            assert s["vram" if gpu else "ram"]>0
            np.testing.assert_allclose(scores,ref,atol=2e-5,rtol=1e-5)
        if gpu:
            result,scores,s=run(path,"--weight-stream-mb","2","--weight-cache-mb","0","--expert-vram-mb","1")
            assert result==base and not s["gpu_peak_cached"] and s["cuda_kernels"]>0
            np.testing.assert_allclose(scores,ref,atol=2e-5,rtol=1e-5)

        fixture(path,False,quant=True,qwen=True)
        base,ref,_=run(path)
        options=["--stream-ffn","--weight-cache-mb","2","--mtp","3"]
        if gpu:
            options+=["--expert-vram-mb","4"]
        result,scores,s=run(path,*options)
        assert result==base and s["predicted"]==36 and s["matched"]>0
        np.testing.assert_allclose(scores,ref,atol=2e-5,rtol=1e-5)

        # Cross two tile boundaries with an incomplete trailing tile.
        tokens="0,1,1,0,"*4+"1"
        for policy in ("auto","fixed"):
            flags=["--token-ids",tokens,"--placement",policy,"--weight-stream-mb","2",
                   "--weight-cache-mb","1","--expert-vram-mb","4" if gpu else "0"]
            control,expected_scores,_=run(path,*flags,"--reference-prefill")
            tiled,actual_scores,_=run(path,*flags)
            assert control==tiled
            np.testing.assert_allclose(actual_scores,expected_scores,atol=2e-5,rtol=1e-5)

        if gpu:
            # Stable expert-major reductions, irregular multi-token groups and
            # partial final tiles. One MiB leaves no room for resident weights.
            for capacity, length in [(1, 17), (4, 32), (4, 513)]:
                tokens = ",".join(["0", "1", "0", "3"][i % 4] if length < 513 else "0"
                                  for i in range(length))
                flags = ["--token-ids", tokens, "--weight-stream-mb", "1", "--weight-cache-mb", "1",
                         "--expert-vram-mb", str(capacity), "--flash-weight", "full", "--bench-flash"]
                original, scores, before = run(path, *flags)
                grouped, actual, after = run(path, *flags, "--group-prefill-experts")
                np.testing.assert_array_equal(scores, actual)
                assert original == grouped and after["max_batch"] > 1
                assert after["cuda_kernels"] < before["cuda_kernels"]
                assert after["processed"] == length
                assert after["gpu_peak_cached"] + after["scratch"] <= capacity << 20
                resident, scores, stats = run(path, *flags, "--group-prefill-experts", "--prompt-expert-residency")
                assert resident == grouped and stats["gpu_peak_cached"] + stats["scratch"] <= capacity << 20
                assert bool(stats["preferred"]) == (capacity > 1)
                np.testing.assert_array_equal(scores, actual)
                optimized, scores, detail = run(path, *flags, "--group-prefill-experts",
                    "--prompt-expert-residency", "--group-decode-experts",
                    "--parallel-decode-router", "--fast-logit-check", "--bench-decode-stage-timing")
                assert optimized == grouped
                np.testing.assert_array_equal(scores, actual)
                if capacity == 1:
                    assert detail["grouped_calls"] == 0
                    mapped, scores, staged = run(path, *flags, "--group-prefill-experts",
                        "--prompt-expert-residency", "--mapped-decode-staging",
                        "--group-decode-experts", "--bench-decode-stage-timing")
                    assert mapped == grouped and staged["mapped_bytes"] > 0
                    np.testing.assert_array_equal(scores, actual)
                else:
                    assert detail["grouped_calls"] > 0
                    assert detail["cuda_kernels"] < stats["cuda_kernels"]
                if length >= 64:
                    result, scores, _ = run(path, *flags, "--group-prefill-experts", "--parallel-prefill-router")
                    assert result == grouped
                    np.testing.assert_array_equal(scores, actual)
            run(path, *flags, "--group-prefill-experts", "--fused-moe-gate-up",
                fail="requires native Qwen3 MoE")
            run(path, *flags, "--group-decode-experts", fail="requires grouped prefill")
            run(path, *flags, "--bench-decode-stage-timing", "--bench-no-stage-timing",
                fail="choose only one benchmark stage-timing mode")
            for mode in ("off", "pipeline", "adaptive"):
                flags = ["--token-ids", "0,1,0,1,"*4 + "1", "--flash-weight", "full",
                         "--weight-stream-mb", "1", "--weight-cache-mb", "1",
                         "--expert-vram-mb", "4", "--kv-vram-mb", "4",
                         "--batch-prefill-attention", "--kv-prefetch", mode, "--bench-flash"]
                expected, logits, _ = run(path, *flags, "--flash-kv-dir", str(Path(tmp)/("base_"+mode)))
                actual, scores, counts = run(path, *flags, "--flash-kv-dir", str(Path(tmp)/("group_"+mode)),
                                             "--group-prefill-experts")
                assert actual == expected and counts["grouped_experts"] and counts["max_batch"] > 1
                np.testing.assert_array_equal(scores, logits)
                projected, scores, _ = run(path, *flags, "--flash-kv-dir", str(Path(tmp)/("proj_"+mode)),
                                           "--group-prefill-experts", "--cuda-prefill-projections")
                assert projected == expected
                np.testing.assert_allclose(scores, logits, atol=2e-5, rtol=1e-5)
        else:
            run(path, "--stream-ffn", "--group-prefill-experts", fail="requires native Qwen3 MoE")

        # The tied embedding projects a repeated token 2 to EOS after a block boundary.
        fixture(path, False, heads=False)
        ids = ["2"] * 17
        reference = None
        for mode in ("off", "fixed", "adaptive", "deadline", "combined", "full"):
            args = [sys.argv[1], "--experimental-cpu", "-m", str(path), "--token-ids", ",".join(ids),
                    "-n", "4", "--trace-logits", "--weight-stream-mb", "2", "--weight-cache-mb", "1",
                    "--bench-flash", "--flash-kv-dir", str(Path(tmp) / mode),
                    "--kv-prefetch", "off" if mode == "off" else "on",
                    "--kv-policy", "fixed" if mode == "off" else mode]
            if gpu:
                args += ["--kv-vram-mb", "2", "--expert-vram-mb", "2"]
            result = subprocess.run(args, text=True, capture_output=True, timeout=60)
            assert not result.returncode and not result.stdout.strip(), result.stderr
            assert "trace eos=1 input_ids " + " ".join(ids) + " greedy_ids 2" in result.stderr, result.stderr
            logits = result.stderr.split("logits ")[1].splitlines()[0]
            if reference is None:
                reference = logits
            assert logits == reference

        # Exercise packed quantized experts under eviction and two-slot bypass.
        fixture(path, False, heads=False, quant=True)
        first = None
        for mode in "sync pinned async both predict residency full".split():
            flags = ["--weight-stream-mb", "1", "--weight-cache-mb", "1", "--flash-weight", mode]
            if gpu:
                flags += ["--expert-vram-mb", "1"]
            out, scores, metrics = run(path, *flags)
            if first is None:
                first = out, scores
            assert out == first[0]
            np.testing.assert_array_equal(scores, first[1])
            if gpu:
                assert metrics["gpu_peak_cached"] + metrics["scratch"] <= 1 << 20
                if mode == "predict":
                    assert metrics["evicted"] > 0
                if mode == "residency":
                    # A full cache can service misses by streaming a lower-ranked expert.
                    assert metrics["gpu_hits"] and metrics["protected_bypass"]
                    assert metrics["bypassed"] == metrics["protected_bypass"]
                if mode == "full":
                    assert metrics["gpu_peak_cached"] == 0 and metrics["copies"] > 0
        for width in ((320, 512) if gpu else ()):
            # Two scratch slots plus a bounded, eviction-prone expert partition.
            fixture(path, False, heads=False, quant=True, n=width)
            first = run(path, "--weight-stream-mb", "1", "--weight-cache-mb", "1",
                        "--flash-weight", "sync", "--expert-vram-mb", "2")
            out, scores, metrics = run(path, "--weight-stream-mb", "1", "--weight-cache-mb", "1",
                                       "--flash-weight", "full", "--expert-vram-mb", "2", "--bench-flash")
            assert out == first[0] and metrics["predicted"] and metrics["matched"]
            assert metrics["gpu_hits"] and metrics["evicted"] + metrics["protected_bypass"]
            if width == 320:
                assert metrics["evicted"] and metrics["protected_bypass"]
            if width == 512:
                assert metrics["protected_bypass"] and metrics["evicted"] < metrics["gpu_hits"]
            assert metrics["gpu_peak_cached"] + metrics["scratch"] <= 2 << 20
            np.testing.assert_array_equal(scores, first[1])
        run(path, "--flash-weight", "full", "--shared-host-mb", "1", fail="exceed shared limit")
        run(path, "--expert-vram-mb", "2", "--shared-vram-mb", "2", fail="exceed shared limit")

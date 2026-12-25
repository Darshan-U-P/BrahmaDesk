"""Independent small FP64 oracles for the experimental native CPU CLI."""
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def pack(fmt, *args):
    return struct.pack("<" + fmt, *args)


def string(s):
    return pack("Q", len(s.encode())) + s.encode()


def write(path, arch, values, tensors, split=None, expert_q8=False):
    vocab = ["a", "b", "c", "d"]
    header = bytearray(b"GGUF" + pack("IQQ", 3, len(tensors), 2 + len(values) + (3 if split else 0)))
    header += string("general.architecture") + pack("I", 8) + string(arch)
    header += string("tokenizer.ggml.tokens") + pack("IIQ", 9, 8, len(vocab))
    header += b"".join(map(string, vocab))
    for k, v in values.items():
        header += string(arch + "." + k) + pack("II", 4, v)
    if split:
        for key, val in zip(("no", "count", "tensors.count"), split):
            header += string("split."+key) + pack("II", 4, val)
    data = bytearray()
    for k, v in tensors.items():
        header += string(k) + pack("I", v.ndim)
        quant = expert_q8 and "ffn_" in k and "gate_inp" not in k and v.ndim > 1
        header += pack("Q" * v.ndim, *reversed(v.shape)) + pack("IQ", 8 if quant else 0, len(data))
        if quant:
            blocks = v.reshape(-1, 32)
            scale = (np.max(np.abs(blocks), axis=1) / 127).astype("<f2")
            q = np.rint(blocks / scale[:, None]).clip(-127, 127).astype("i1")
            data += np.column_stack((scale.view("u1").reshape(-1, 2), q.view("u1"))).tobytes()
        else:
            data += v.astype("<f4").tobytes()
        data += bytes(-len(data) % 32)
    path.write_bytes(header + bytes(-len(header) % 32) + data)


def rms(x):
    return x / np.sqrt(np.mean(x*x) + 1.e-5)


def check(exe, path, arch):
    # Two distinct input embeddings, fixed single head. Zero keys make all
    # causal weights uniform, except for the additional GPT-OSS sink.
    rng = np.random.default_rng(44)
    meta = {"embedding_length": 4, "block_count": 1, "attention.head_count": 1}
    w = {"token_embd.weight": np.eye(4), "output_norm.weight": np.ones(4)}
    block = {}

    def put(name, data):
        block["blk.0." + name] = data
        return data

    put("attn_norm.weight", np.ones(4))
    put("attn_output.weight", np.eye(4))
    put(("post_attention_norm" if arch == "gpt-oss" else "ffn_norm") + ".weight", np.ones(4))
    gemma = arch.startswith("gemma")
    inputs = np.eye(4)[:2] * (2 if gemma else 1)
    vals = np.array([rms(v) for v in inputs])
    if arch == "deepseek2":
        meta.update({"attention.kv_lora_rank": 4, "rope.dimension_count": 2})
        put("attn_q_a.weight", np.eye(4))
        put("attn_q_a_norm.weight", np.ones(4))
        put("attn_q_b.weight", np.eye(4))
        put("attn_kv_a_mqa.weight", np.vstack([np.eye(4), np.zeros((2, 4))]))
        put("attn_kv_a_norm.weight", np.ones(4))
        put("attn_kv_b.weight", np.vstack([np.zeros((2, 4)), np.eye(4)]))
        vals = np.array([rms(v) for v in vals])
    elif arch == "phi3":
        put("attn_qkv.weight", np.vstack([np.zeros((8, 4)), np.eye(4)]))
    else:
        put("attn_q.weight", np.zeros((4, 4)))
        put("attn_k.weight", np.zeros((4, 4)))
        put("attn_v.weight", np.eye(4))
    if arch in ("gemma3", "qwen3moe"):
        for qk in ["q", "k"]:
            put(f"attn_{qk}_norm.weight", np.ones(4))
    if arch == "gpt-oss":
        put("attn_sinks.weight", np.array([np.log(2)]))
        att = vals.sum(axis=0)/4
    elif arch == "mistral":
        meta["attention.sliding_window"] = 1
        att = vals[1]
    else:
        att = vals.mean(axis=0)
    if gemma:
        put("post_attention_norm.weight", np.ones(4))
        put("post_ffw_norm.weight", np.ones(4))
        att = rms(att)
    residual = inputs[1]+att
    x = rms(residual)

    def dense(suffix=""):
        g, u, d = rng.normal(size=(3, 4, 4))*.5
        if arch == "phi3":
            put("ffn_up.weight", np.vstack([g, u]))
        else:
            put("ffn_gate" + suffix + ".weight", g)
            put("ffn_up" + suffix + ".weight", u)
        put("ffn_down" + suffix + ".weight", d)
        z = g @ x
        z = .5*z*(1+np.tanh(np.sqrt(2/np.pi)*(z+.044715*z**3))) if gemma else z/(1+np.exp(-z))
        return d @ (z*(u @ x))

    if arch in ("mixtral", "qwen3moe", "deepseek2", "gpt-oss"):
        meta.update(expert_count=4, expert_used_count=2)
        logits = put("ffn_gate_inp.weight", rng.normal(size=(4, 4))) @ x
        if arch == "deepseek2":
            meta.update(expert_group_count=2, expert_group_used_count=1, expert_gating_func=2,
                        expert_shared_count=1)
            probs = 1/(1+np.exp(-logits))
            put("exp_probs_b.bias", np.array([3., 3., 0., 0.]))
            best = [0, 1]
        else:
            if arch == "gpt-oss":
                logits += put("ffn_gate_inp.bias", rng.normal(size=4))
            probs = np.exp(logits)
            best = np.argsort(-probs)[:2]
        mats = {}
        for name in ("gate", "up", "down"):
            mat = put("ffn_" + name + "_exps.weight", rng.normal(size=(4, 4, 4)))
            bias = put("ffn_" + name + "_exps.bias", rng.normal(size=(4, 4))) if arch == "gpt-oss" else np.zeros((4, 4))
            mats[name] = mat, bias
        def apply(name, index, data):
            matrix, bias = mats[name]
            return matrix[index] @ data + bias[index]
        y = np.zeros(4)
        for index in best:
            z, u = apply("gate", index, x), apply("up", index, x)
            if arch == "gpt-oss":
                z = np.minimum(z, 7)
                activation = z/(1+np.exp(-1.702*z))*(np.clip(u, -7, 7)+1)
            else:
                activation = z/(1+np.exp(-z))*u
            y += apply("down", index, activation)*probs[index]/probs[best].sum()
        if arch == "deepseek2":
            y += dense("_shexp")
    else:
        y = dense()
    expected = rms(residual + (rms(y) if gemma else y))
    write(path, arch, meta, {**w, **block})
    args = [exe, "--experimental-cpu", "-m", str(path), "--token-ids", "0,1", "-n", "1", "--trace-logits"]
    result = subprocess.run(args, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    actual = np.fromstring(result.stderr.split("logits ")[1], sep=" ")
    np.testing.assert_allclose(actual, expected, atol=1.e-5, rtol=0)
    print(arch, "max error", np.max(np.abs(actual-expected)))
    if arch == "mixtral":
        first = path.with_name("test-00001-of-00002.gguf")
        second = path.with_name("test-00002-of-00002.gguf")
        args[3] = str(first)
        write(first, arch, meta, w, (0, 2, len(w)+len(block)))
        assert subprocess.run(args, capture_output=True, timeout=20).returncode != 0
        write(second, arch, meta, block, (1, 2, len(w)+len(block)))
        split_run = subprocess.run(args, capture_output=True, timeout=20, text=True)
        assert split_run.returncode == 0, split_run.stderr
        split_logits = np.fromstring(split_run.stderr.split("logits ")[1], sep=" ")
        np.testing.assert_allclose(split_logits, expected, atol=1.e-5, rtol=0)
        args[3] = str(path)
        path.write_bytes(path.read_bytes()[:-48])
        bad = subprocess.run(args, capture_output=True, text=True, timeout=20)
        assert bad.returncode != 0 and "truncated" in bad.stderr


def check_mamba(exe, path):
    # The second step depends on both the first convolution input and state.
    meta = {"embedding_length": 4, "block_count": 1, "ssm.inner_size": 4,
            "ssm.conv_kernel": 2, "ssm.state_size": 1, "ssm.time_step_rank": 1}
    rng = np.random.default_rng(19)
    inp = rng.normal(size=(8, 4))
    proj = rng.normal(size=(3, 4))
    dt = rng.normal(size=(4, 1))
    w = {"token_embd.weight": np.eye(4), "output_norm.weight": np.ones(4),
         "blk.0.attn_norm.weight": np.ones(4), "blk.0.ssm_in.weight": inp,
         "blk.0.ssm_x.weight": proj, "blk.0.ssm_dt.weight": dt,
         "blk.0.ssm_conv1d.weight": np.ones((4, 2)), "blk.0.ssm_conv1d.bias": np.zeros(4),
         "blk.0.ssm_d": np.ones(4), "blk.0.ssm_a": -np.ones((4, 1)),
         "blk.0.ssm_out.weight": np.eye(4)}
    write(path, "mamba", meta, w)
    state = prior = np.zeros(4)
    for x in np.eye(4)[:2]:
        u, gate = np.split(inp @ rms(x), 2)
        y, prior = prior + u, u
        y = y / (1 + np.exp(-y))
        t, b, c = proj @ y
        delta = np.logaddexp(0, dt[:, 0]*t)
        state = np.exp(-delta)*state + delta*y*b
        expected = rms(x + (state*c+y)*gate/(1+np.exp(-gate)))
    args = [exe, "--experimental-cpu", "-m", str(path), "--token-ids", "0,1", "-n", "1", "--trace-logits"]
    result = subprocess.run(args, capture_output=True, text=True, timeout=20, check=True)
    actual = np.fromstring(result.stderr.split("logits ")[1], sep=" ")
    np.testing.assert_allclose(actual, expected, atol=1.e-5, rtol=0)
    print("mamba max error", np.max(np.abs(actual-expected)))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as d:
        check_mamba(sys.argv[1], Path(d)/"ssm.gguf")
        for model in ("llama", "mistral", "phi3", "gemma2", "gemma3", "mixtral", "qwen3moe", "gpt-oss", "deepseek2"):
            check(sys.argv[1], Path(d)/"synthetic.gguf", model)

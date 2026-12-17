"""End-to-end smoke test for BhramaEngine.exe using a synthetic GGUF v3 model."""
from __future__ import annotations

import json
import os
import socket
import struct
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

ENGINE_EXE = Path(os.environ.get("EXE", Path(__file__).resolve().parent / "BhramaEngine.exe"))


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv_uint32(key: str, val: int) -> bytes:
    return _pack_str(key) + struct.pack("<II", 4, val)


def _kv_float32(key: str, val: float) -> bytes:
    return _pack_str(key) + struct.pack("<If", 6, val)


def _kv_str(key: str, val: str) -> bytes:
    return _pack_str(key) + struct.pack("<I", 8) + _pack_str(val)


def _kv_str_array(key: str, vals: list[str]) -> bytes:
    out = [_pack_str(key), struct.pack("<IIQ", 9, 8, len(vals))]
    for v in vals:
        out.append(_pack_str(v))
    return b"".join(out)


def _kv_f32_array(key: str, vals: list[float]) -> bytes:
    return _pack_str(key) + struct.pack("<IIQ", 9, 6, len(vals)) + struct.pack(f"<{len(vals)}f", *vals)


def write_tiny_gguf(path: Path) -> None:
    vocab = ["<unk>", "<s>", "</s>", "hello", " world", "!", "test", "ok"]
    scores = [0.0] * len(vocab)
    dim = 16
    n_head = 2
    n_head_kv = 2
    n_layer = 1
    n_ff = 32
    ctx = 64

    kvs = [
        _kv_str("general.architecture", "qwen2"),
        _kv_uint32("qwen2.context_length", ctx),
        _kv_uint32("qwen2.embedding_length", dim),
        _kv_uint32("qwen2.block_count", n_layer),
        _kv_uint32("qwen2.feed_forward_length", n_ff),
        _kv_uint32("qwen2.attention.head_count", n_head),
        _kv_uint32("qwen2.attention.head_count_kv", n_head_kv),
        _kv_float32("qwen2.attention.layer_norm_rms_epsilon", 1e-5),
        _kv_float32("qwen2.rope.freq_base", 10000.0),
        _kv_str_array("tokenizer.ggml.tokens", vocab),
        _kv_f32_array("tokenizer.ggml.scores", scores),
        _kv_uint32("tokenizer.ggml.bos_token_id", 1),
        _kv_uint32("tokenizer.ggml.eos_token_id", 2),
    ]

    # (name, dims_ne, float_values)
    def f32_tensor(name: str, ne0: int, ne1: int = 1, fill: float = 0.01):
        count = ne0 * ne1
        data = struct.pack(f"<{count}f", *([fill] * count))
        dims = [ne0] if ne1 == 1 else [ne0, ne1]
        return name, dims, 0, data  # GGML_TYPE_F32 = 0

    tensors = [
        f32_tensor("token_embd.weight", dim, len(vocab), 0.05),
        f32_tensor("output_norm.weight", dim, 1, 1.0),
        f32_tensor("output.weight", dim, len(vocab), 0.02),
        f32_tensor("blk.0.attn_norm.weight", dim, 1, 1.0),
        f32_tensor("blk.0.attn_q.weight", dim, dim, 0.01),
        f32_tensor("blk.0.attn_k.weight", dim, dim, 0.01),
        f32_tensor("blk.0.attn_v.weight", dim, dim, 0.01),
        f32_tensor("blk.0.attn_output.weight", dim, dim, 0.01),
        f32_tensor("blk.0.ffn_norm.weight", dim, 1, 1.0),
        f32_tensor("blk.0.ffn_gate.weight", dim, n_ff, 0.01),
        f32_tensor("blk.0.ffn_up.weight", dim, n_ff, 0.01),
        f32_tensor("blk.0.ffn_down.weight", n_ff, dim, 0.01),
    ]

    header = bytearray()
    header += b"GGUF"
    header += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for kv in kvs:
        header += kv

    offset = 0
    tensor_data = bytearray()
    for name, dims, gtype, data in tensors:
        header += _pack_str(name)
        header += struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", gtype, offset)
        tensor_data += data
        offset += len(data)

    alignment = 32
    pad = (alignment - (len(header) % alignment)) % alignment
    header += b"\x00" * pad

    path.write_bytes(bytes(header) + bytes(tensor_data))


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> None:
    assert ENGINE_EXE.is_file(), f"Missing {ENGINE_EXE}"

    # 1. --version check
    ver = subprocess.run([str(ENGINE_EXE), "--version"], capture_output=True, text=True, check=True)
    assert "BhramaEngine" in ver.stdout, f"Unexpected version output: {ver.stdout}"
    print("[PASS] --version:", ver.stdout.strip())

    with tempfile.TemporaryDirectory() as tmp:
        gguf_path = Path(tmp) / "tiny-qwen2.gguf"
        write_tiny_gguf(gguf_path)

        # 2. CLI generation check
        cli = subprocess.run(
            [str(ENGINE_EXE), "-m", str(gguf_path), "-c", "64", "-t", "2", "-n", "4", "-p", "hello"],
            capture_output=True,
            text=True,
            check=True,
        )
        print("[PASS] CLI generation output:", repr(cli.stdout.strip()))

        # 3. HTTP server check (BrahmaDesk compatible)
        port = free_port()
        proc = subprocess.Popen(
            [
                str(ENGINE_EXE),
                "-m", str(gguf_path),
                "--alias", "tiny-test",
                "--host", "127.0.0.1",
                "--port", str(port),
                "-t", "2",
                "-c", "64",
                "-ngl", "0",
                "--load-mode", "auto",
                "--no-webui",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            base = f"http://127.0.0.1:{port}"
            last_exc = None
            for _ in range(30):
                try:
                    with urllib.request.urlopen(f"{base}/health", timeout=1) as r:
                        health = json.loads(r.read().decode("utf-8"))
                        if health.get("status") == "ok":
                            break
                except Exception as exc:
                    last_exc = exc
                    time.sleep(0.1)
            else:
                out = proc.stdout.read() if proc.poll() is not None else ""
                err = proc.stderr.read() if proc.poll() is not None else ""
                raise RuntimeError(f"BhramaEngine HTTP server failed to become healthy (rc={proc.poll()}, last_exc={last_exc!r}, out={out!r}, err={err!r})")
            print("[PASS] GET /health:", health)

            with urllib.request.urlopen(f"{base}/v1/models", timeout=2) as r:
                models = json.loads(r.read().decode("utf-8"))
                assert models["data"][0]["id"] == "tiny-test"
            print("[PASS] GET /v1/models:", models)

            # Non-streaming completion
            req = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps({
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 4,
                    "temperature": 0.0,
                    "stream": False,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                comp = json.loads(r.read().decode("utf-8"))
                assert comp["choices"][0]["message"]["role"] == "assistant"
            print("[PASS] POST /v1/chat/completions (non-stream):", comp)

            # Streaming SSE completion
            req_sse = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps({
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 4,
                    "temperature": 0.0,
                    "stream": True,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_sse, timeout=5) as r:
                sse_body = r.read().decode("utf-8")
                assert "data: [DONE]" in sse_body
            print("[PASS] POST /v1/chat/completions (stream SSE): received [DONE]")
        finally:
            proc.terminate()
            proc.wait(timeout=5)


if __name__ == "__main__":
    main()

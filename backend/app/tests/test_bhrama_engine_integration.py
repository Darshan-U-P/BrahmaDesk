"""Integration tests verifying BhramaEngine.exe works with Brahma Desk's backend and engine adapter."""
from __future__ import annotations

import asyncio
import struct
import os
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from app import main as app_main
from app.engine.contracts import EngineSettings, GenerationRequest
from app.engine.llama_cpp_backend import LlamaCppServerBackend

BHRAMA_ENGINE_EXE = Path(os.getenv("BHRAMA_TEST_EXE", Path(__file__).resolve().parents[3] / "engine" / "BhramaEngine.exe"))


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_tiny_gguf(path: Path, architecture="qwen2") -> None:
    vocab = ["<unk>", "<s>", "</s>", "hello", "world"]
    dim, n_head, n_head_kv, n_layer, n_ff = 16, 2, 2, 1, 32

    kvs = [
        _pack_str("general.architecture") + struct.pack("<I", 8) + _pack_str(architecture),
        _pack_str(architecture+".context_length") + struct.pack("<II", 4, 512),
        _pack_str(architecture+".embedding_length") + struct.pack("<II", 4, dim),
        _pack_str(architecture+".block_count") + struct.pack("<II", 4, n_layer),
        _pack_str(architecture+".feed_forward_length") + struct.pack("<II", 4, n_ff),
        _pack_str(architecture+".attention.head_count") + struct.pack("<II", 4, n_head),
        _pack_str(architecture+".attention.head_count_kv") + struct.pack("<II", 4, n_head_kv),
        _pack_str(architecture+".attention.layer_norm_rms_epsilon") + struct.pack("<If", 6, 1e-5),
        _pack_str(architecture+".rope.freq_base") + struct.pack("<If", 6, 10000.0),
        _pack_str("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(vocab)) + b"".join(_pack_str(v) for v in vocab),
        _pack_str("tokenizer.ggml.scores") + struct.pack("<IIQ", 9, 6, len(vocab)) + struct.pack(f"<{len(vocab)}f", *([0.0] * len(vocab))),
        _pack_str("tokenizer.ggml.bos_token_id") + struct.pack("<II", 4, 1),
        _pack_str("tokenizer.ggml.eos_token_id") + struct.pack("<II", 4, 2),
    ]

    def f32_tensor(name: str, ne0: int, ne1: int = 1, fill: float = 0.01):
        data = struct.pack(f"<{ne0 * ne1}f", *([fill] * (ne0 * ne1)))
        dims = [ne0] if ne1 == 1 else [ne0, ne1]
        return name, dims, 0, data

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

    header = bytearray(b"GGUF") + bytearray(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for kv in kvs:
        header += kv

    offset = 0
    tensor_data = bytearray()
    for name, dims, gtype, data in tensors:
        header += _pack_str(name) + struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", gtype, offset)
        tensor_data += data
        offset += len(data)

    pad = (32 - (len(header) % 32)) % 32
    header += b"\x00" * pad
    path.write_bytes(bytes(header) + bytes(tensor_data))


def test_installer_runtime_accepts_bhrama_engine(tmp_path: Path, monkeypatch) -> None:
    assert BHRAMA_ENGINE_EXE.is_file(), f"Expected compiled {BHRAMA_ENGINE_EXE}"
    orig_exe = app_main.LLAMA_SERVER_EXE
    client = TestClient(app_main.app)
    try:
        resp = client.post("/api/installer/runtime", json={"executable_path": str(BHRAMA_ENGINE_EXE)})
        assert resp.status_code == 200, resp.text
        assert Path(resp.json()["executable_path"]).name == "BhramaEngine.exe"

        info = client.get("/api/installer/runtime")
        assert info.status_code == 200
        assert info.json()["runtime"] == "bhrama-engine"
        assert info.json()["exists"] is True

        bad_exe = tmp_path / "not-an-engine.exe"
        bad_exe.write_bytes(b"MZ")
        bad_resp = client.post("/api/installer/runtime", json={"executable_path": str(bad_exe)})
        assert bad_resp.status_code == 422
    finally:
        app_main.LLAMA_SERVER_EXE = orig_exe


def test_llama_runs_only_on_preview(tmp_path: Path):
    path = tmp_path / "preview.gguf"
    _write_tiny_gguf(path, "llama")
    result = subprocess.run([BHRAMA_ENGINE_EXE, "--inspect-model", path], capture_output=True)
    assert b"Selected route: NONE" in result.stdout
    result = subprocess.run([BHRAMA_ENGINE_EXE, "--experimental-cpu", "-m", path, "--prompt-stdin", "-n", "1"],
                            input=b"hello", capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip()


def test_engine_adapter_lifecycle_with_bhrama_engine(tmp_path: Path) -> None:
    assert BHRAMA_ENGINE_EXE.is_file(), f"Expected compiled {BHRAMA_ENGINE_EXE}"
    gguf_path = tmp_path / "tiny-bhrama.gguf"
    _write_tiny_gguf(gguf_path)

    async def _run() -> None:
        backend = LlamaCppServerBackend(BHRAMA_ENGINE_EXE, startup_timeout=15.0, request_timeout=15.0)
        artifact = await backend.inspect_model(gguf_path)
        settings = EngineSettings(mode="cpu", context_size=512, threads=2, gpu_layers=0)
        plan = await backend.plan(artifact, settings)
        assert plan.selected_mode == "cpu"

        try:
            health = await backend.start(artifact, settings)
            assert health.generation_ready is True

            chunks: list[str] = []
            finished = False
            async for chunk in backend.generate(
                GenerationRequest(
                    prompt="hello",
                    max_tokens=4,
                    temperature=0.0,
                    messages=[{"role": "user", "content": "hello"}],
                    stream=True,
                )
            ):
                if chunk.text:
                    chunks.append(chunk.text)
                if chunk.finished:
                    finished = True
            assert finished is True
            assert len(chunks) >= 1
        finally:
            await backend.stop()

    asyncio.run(_run())

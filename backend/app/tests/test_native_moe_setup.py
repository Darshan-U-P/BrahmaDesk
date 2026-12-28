"""Exercise native catalog discovery and both generation error formats offline."""
import asyncio
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from app import installer
from app.engine.contracts import EngineError, GenerationRequest
from app.engine.bhrama_backend import BhramaEngineBackend


@pytest.mark.parametrize("architecture", ["qwen2moe", "qwen3moe"])
def test_renamed_local_moe_uses_native_report(tmp_path, monkeypatch, architecture):
    model = tmp_path / "my-model.gguf"
    model.write_bytes(b"GGUF")
    monkeypatch.setenv("BRAHMA_NATIVE_DESKTOP", "1")
    monkeypatch.setenv("BRAHMA_PACKAGED_LLAMA_SERVER_EXE", "BhramaEngine.exe")
    monkeypatch.setattr(installer, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(installer, "_hardware_snapshot", lambda: {})
    monkeypatch.setattr(installer, "_registry_rows", lambda: {"local-1": {
        "path": str(model), "filename": model.name, "size_bytes": 4,
        "metadata": {"source": "local"},
    }})
    report = f"Architecture:\r\n  Qwen MoE ({architecture})\r\nSelected route: NATIVE\r\n".encode()
    monkeypatch.setattr(installer.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0, stdout=report))
    catalog = asyncio.run(installer.get_catalog())["models"]
    assert catalog[-1]["moe"] and catalog[-1]["context_default"] == 2048
    moe = [m for m in catalog if m.get("moe")]
    assert len(moe) >= 6 and all("Text" in m["capabilities"] and not m.get("preview") for m in moe)
    assert any("Reasoning" in m["capabilities"] for m in moe)
    assert any("Code" in m["capabilities"] for m in moe)


@pytest.mark.parametrize("prefix", ["", "sha256:"])
def test_moe_download_integrity_metadata(monkeypatch, prefix):
    entry = next(m for m in installer.CATALOG if m.get("moe"))
    digest = "ab" * 32
    revision = "1" * 40
    def metadata(request):
        if "/tree/" not in request.url.path:
            return httpx.Response(200, json={"sha": revision})
        return httpx.Response(200, json=[{"type":"file", "path":entry["filename"],
                                        "size":entry["file_bytes"], "lfs":{"oid":prefix+digest}}])
    client = httpx.AsyncClient
    monkeypatch.setattr(installer.httpx, "AsyncClient",
                        lambda **kw: client(transport=httpx.MockTransport(metadata), **kw))
    result = asyncio.run(installer._hf_file_metadata(entry))
    assert result["sha256"] == digest and revision in result["download_url"]


@pytest.mark.parametrize("stream,status", [(False, 500), (True, 500), (True, 200)])
def test_native_reports_failure_even_after_partial_stream(monkeypatch, stream, status):
    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"gpu_layers": 0, "total_layers": 48}]})
        if status == 500:
            return httpx.Response(500, json={"error": {"message": "CUDA MoE buffers unavailable"}})
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"R"}}]}\n\n'
                              'event: error\ndata: {"error":{"message":"CUDA MoE buffers unavailable"}}\n\n')

    monkeypatch.setenv("BHRAMA_DESKTOP_LATENCY", "full")
    backend = BhramaEngineBackend(Path("BhramaEngine.exe"))
    backend._base_url = "http://127.0.0.1:12345"
    backend._model = SimpleNamespace(model_id="test")
    async def run():
        backend._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            with pytest.raises(EngineError, match="BhramaEngine.*CUDA MoE buffers unavailable") as error:
                async for _ in backend.generate(GenerationRequest(prompt="test", stream=stream)):
                    pass
            assert "llama.cpp" not in str(error.value)
            if status == 500:
                assert "HTTP 500" in str(error.value)
            assert backend._layers == {"gpu_layers": 0, "total_layers": 48}
        finally:
            await backend.stop()
        assert not backend._layers
    asyncio.run(run())

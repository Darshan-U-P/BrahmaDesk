from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest

from app.engine.contracts import (
    EngineError,
    EngineErrorCode,
    EngineSettings,
    GenerationRequest,
)
from app.engine.bhrama_backend import BhramaEngineBackend, record_latency


def test_inspect_model_rejects_missing_file(tmp_path: Path) -> None:
    backend = BhramaEngineBackend(tmp_path / "llama-server.exe")

    with pytest.raises(EngineError) as error:
        asyncio.run(backend.inspect_model(tmp_path / "missing.gguf"))

    assert error.value.code == EngineErrorCode.MODEL_NOT_FOUND


def test_inspect_model_rejects_invalid_gguf_header(tmp_path: Path) -> None:
    model = tmp_path / "invalid.gguf"
    model.write_bytes(b"NOPE" + b"x" * 32)
    backend = BhramaEngineBackend(tmp_path / "llama-server.exe")

    with pytest.raises(EngineError) as error:
        asyncio.run(backend.inspect_model(model))

    assert error.value.code == EngineErrorCode.MODEL_INVALID_GGUF


def test_inspect_model_returns_sha256_for_gguf(tmp_path: Path) -> None:
    model = tmp_path / "valid.gguf"
    model.write_bytes(b"GGUF" + b"x" * 32)
    backend = BhramaEngineBackend(tmp_path / "llama-server.exe")

    artifact = asyncio.run(backend.inspect_model(model))

    assert artifact.path == model.resolve()
    assert artifact.verified is True
    assert len(artifact.sha256 or "") == 64
    assert artifact.metadata["size_bytes"] == model.stat().st_size


def test_plan_requires_existing_runtime(tmp_path: Path) -> None:
    model = tmp_path / "valid.gguf"
    model.write_bytes(b"GGUF" + b"x" * 32)
    backend = BhramaEngineBackend(tmp_path / "missing-server.exe")
    artifact = asyncio.run(backend.inspect_model(model))

    with pytest.raises(EngineError) as error:
        asyncio.run(backend.plan(artifact, EngineSettings(context_size=2048, mode="cpu")))

    assert error.value.code == EngineErrorCode.RUNTIME_NOT_INSTALLED


def test_cpu_plan_reports_zero_estimated_vram(tmp_path: Path) -> None:
    model = tmp_path / "valid.gguf"
    model.write_bytes(b"GGUF" + b"x" * 1024)
    executable = tmp_path / "llama-server.exe"
    executable.write_bytes(b"placeholder")
    backend = BhramaEngineBackend(executable)
    artifact = asyncio.run(backend.inspect_model(model))

    plan = asyncio.run(backend.plan(artifact, EngineSettings(context_size=2048, mode="cpu")))

    assert plan.selected_mode == "cpu"
    assert plan.context_size == 2048
    assert plan.estimated_vram_gb == 0.0


def test_build_command_forces_cpu_mode_offload_to_zero(tmp_path: Path) -> None:
    executable = tmp_path / "llama-server.exe"
    executable.write_bytes(b"placeholder")
    model = type("Model", (), {"model_id": "model", "path": tmp_path / "model.gguf"})()
    backend = BhramaEngineBackend(executable)

    command = backend._build_command(model, EngineSettings(context_size=2048, mode="cpu", gpu_layers=999))

    assert command[command.index("-ngl") + 1] == "0"
    assert command[command.index("-m") + 1] == str(model.path)


def test_build_command_uses_configured_gpu_layer_budget(tmp_path: Path) -> None:
    executable = tmp_path / "llama-server.exe"
    executable.write_bytes(b"placeholder")
    model = type("Model", (), {"model_id": "model", "path": tmp_path / "model.gguf"})()
    backend = BhramaEngineBackend(executable)

    command = backend._build_command(
        model,
        EngineSettings(context_size=2048, mode="hybrid", gpu_layers=12),
    )

    assert command[command.index("-ngl") + 1] == "12"


def test_build_command_uses_conservative_auto_default(tmp_path: Path) -> None:
    executable = tmp_path / "llama-server.exe"
    executable.write_bytes(b"placeholder")
    model = type("Model", (), {"model_id": "model", "path": tmp_path / "model.gguf"})()
    backend = BhramaEngineBackend(executable)

    command = backend._build_command(model, EngineSettings(context_size=2048, mode="auto"))

    assert command[command.index("-ngl") + 1] == "20"


def test_stop_does_not_touch_process_when_none_is_owned(tmp_path: Path) -> None:
    backend = BhramaEngineBackend(tmp_path / "llama-server.exe")

    asyncio.run(backend.stop())

    assert backend._process is None



def test_generate_uses_full_messages_and_streams_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = BhramaEngineBackend(tmp_path / "llama-server.exe")
    backend._base_url = "http://127.0.0.1:12345"
    backend._model = type("Model", (), {"model_id": "test-model"})()

    async def endpoint_ready() -> bool:
        return True

    class FakeResponse:
        status_code = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def aiter_lines(self):
            yield 'data: {"choices":[{"delta":{"content":"Hello"},"finish_reason":null}]}'
            yield 'data: {"choices":[{"delta":{"content":" world"},"finish_reason":null}]}'
            yield 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}'
            yield "data: [DONE]"

        def raise_for_status(self):
            return None

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        def stream(self, method, url, *, json, headers):
            assert method == "POST"
            assert url.endswith("/v1/chat/completions")
            assert json["stream"] is True
            assert "_brahma_request_id" not in json
            assert json["messages"] == [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Hello"},
            ]
            return FakeResponse()

    latency_log = tmp_path / "backend.jsonl"
    monkeypatch.setenv("BRAHMA_LATENCY_LOG", str(latency_log))
    monkeypatch.setattr(backend, "_endpoint_ready", endpoint_ready)
    monkeypatch.setattr("app.engine.bhrama_backend.httpx.AsyncClient", FakeClient)

    async def collect():
        chunks = []
        async for chunk in backend.generate(
            GenerationRequest(
                prompt="Hello",
                messages=[
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "Hello"},
                ],
                options={"_brahma_request_id": "trace-123"},
                stream=True,
            )
        ):
            chunks.append(chunk)
        return chunks

    chunks = asyncio.run(collect())
    assert "".join(chunk.text for chunk in chunks) == "Hello world"
    assert any(chunk.finished and chunk.finish_reason == "stop" for chunk in chunks)
    events = [json.loads(line) for line in latency_log.read_text(encoding="utf8").splitlines()]
    assert any(event["stage"] == "first_upstream" and event["request_id"] == "trace-123" for event in events)
    assert any(event["stage"] == "request_complete" and event["request_id"] == "trace-123" for event in events)

def test_native_ssd_settings_are_scoped_to_streaming(tmp_path: Path) -> None:
    model = tmp_path / "test.gguf"
    model.write_bytes(b"GGUF" + b"x"*32)
    backend = BhramaEngineBackend(tmp_path / "BhramaEngine.exe")
    artifact = asyncio.run(backend.inspect_model(model))
    extra = dict(cache_mb=512, staging_mb=64, stream_cuda=True, ssd_cache_dir=str(tmp_path))
    def command(mode):
        return backend._build_command(artifact, EngineSettings(mode=mode, context_size=2048, extra=extra), port=8901)
    args = command("cpu+ram+ssd+gpu")
    assert args[args.index("--weight-stream-mb")+1] == "64"
    assert args[args.index("--weight-cache-mb")+1] == "512"
    assert "--weight-stream-cuda" in args and "--flash-kv" in args
    assert not any(arg.startswith("--weight-") for arg in command("cpu"))
    extra["cache_mb"] = 0
    assert "--weight-cache-mb" not in command("cpu+ram+ssd+gpu")


def test_desktop_client_lifetime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BHRAMA_DESKTOP_LATENCY", "full")
    backend = BhramaEngineBackend(tmp_path / "BhramaEngine.exe")
    other = BhramaEngineBackend(tmp_path / "llama-server.exe")

    async def exercise():
        async with backend._http(1.5) as first:
            pass
        async with backend._http(120) as second:
            assert first is second and not first.is_closed
        await backend.stop()
        assert first.is_closed
        async with backend._http(1.5) as third:
            assert third is not first
        await backend.stop()
        async with other._http(1.5) as transient:
            pass
        assert transient.is_closed

    asyncio.run(exercise())


def test_desktop_latency_opt_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BHRAMA_DESKTOP_LATENCY", raising=False)
    monkeypatch.delenv("BHRAMA_HTTP_REUSE", raising=False)
    backend = BhramaEngineBackend(tmp_path / "BhramaEngine.exe")
    assert not backend._reuse_http
    monkeypatch.setenv("BHRAMA_DESKTOP_LATENCY", "full")
    assert not BhramaEngineBackend(tmp_path / "BhramaEngine.exe", host="192.0.2.1")._reuse_http


def test_http_reuse_is_independent_of_engine_experiment_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("BHRAMA_DESKTOP_LATENCY", raising=False)
    monkeypatch.setenv("BHRAMA_HTTP_REUSE", "1")
    backend = BhramaEngineBackend(tmp_path / "BhramaEngine.exe")
    assert backend._reuse_http is True

    monkeypatch.setenv("BHRAMA_HTTP_REUSE", "0")
    assert BhramaEngineBackend(tmp_path / "BhramaEngine.exe")._reuse_http is False



def test_engine_diagnostic_log_redirects_stderr_and_closes_on_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable = tmp_path / "BhramaEngine.exe"
    executable.write_bytes(b"placeholder")
    log_path = tmp_path / "logs" / "engine.log"
    monkeypatch.setenv("BHRAMA_ENGINE_LOG", str(log_path))
    backend = BhramaEngineBackend(executable)

    class FakeProcess:
        pid = 12345
        returncode = None

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = 0

        def wait(self, timeout=None):
            self.returncode = 0
            return 0

        def kill(self):
            self.returncode = -9

    captured = {}

    def fake_popen(command, **kwargs):
        captured.update(kwargs)
        return FakeProcess()

    async def endpoint_ready():
        return True

    monkeypatch.setattr("app.engine.bhrama_backend.subprocess.Popen", fake_popen)
    monkeypatch.setattr(backend, "_endpoint_ready", endpoint_ready)
    model = type("Model", (), {
        "model_id": "test-model",
        "path": tmp_path / "test.gguf",
        "metadata": {"size_bytes": 64},
    })()

    async def exercise():
        health = await backend.start(model, EngineSettings(context_size=2048, mode="cpu"))
        assert health.generation_ready
        assert captured["stdout"] is backend._engine_log
        assert captured["stderr"] == subprocess.STDOUT
        assert log_path.parent.is_dir()
        await backend.stop()
        assert backend._engine_log is None
        assert captured["stdout"].closed

    import subprocess
    asyncio.run(exercise())


def test_record_latency_writes_safe_request_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "nested" / "backend.jsonl"
    monkeypatch.setenv("BRAHMA_LATENCY_LOG", str(target))

    record_latency("request_complete", time.perf_counter() - 0.01,
                   request_id="test-request", chunks=3, output_chars=24)

    event = json.loads(target.read_text(encoding="utf8").strip())
    assert event["stage"] == "request_complete"
    assert event["request_id"] == "test-request"
    assert event["chunks"] == 3
    assert event["output_chars"] == 24
    assert event["ms"] >= 0
    assert "prompt" not in event and "response" not in event

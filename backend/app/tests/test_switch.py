import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from app import main, installer


def test_busy_switch(monkeypatch):
    async def check():
        lock = asyncio.Lock()
        monkeypatch.setattr(main, "placement_lock", lock)
        async with lock:
            with pytest.raises(HTTPException) as exc:
                await main.switch_placement("model")
            assert exc.value.status_code == 409
        monkeypatch.setattr(main, "engine_v1_supervisor", SimpleNamespace(state="generating"))
        with pytest.raises(HTTPException) as exc:
            await main.switch_placement("model")
        assert exc.value.status_code == 409
    asyncio.run(check())


@pytest.mark.parametrize("failure", ["load", "generation", "save", "router", None])
def test_apply_mode(tmp_path, monkeypatch, failure):
    path = tmp_path / "local.gguf"
    path.write_bytes(b"GGUF")
    events = []
    class Supervisor:
        state = "ready"
        selected_model = SimpleNamespace(path=path, sha256=installer._sha256(path))

        async def stop(self):
            events.append("stop")

        async def generate(self, request):
            events.append("test")
            if failure == "router":
                from app.engine.contracts import EngineError, EngineErrorCode
                raise EngineError(EngineErrorCode.GENERATION_FAILED, "CUDA MoE buffers unavailable in layer 0", "generate")
            yield SimpleNamespace(text="" if failure=="generation" else "READY")

    async def start(**kwargs):
        events.append("start " + main.LLAMA_LOAD_MODE)
        if failure == "load" and main.LLAMA_LOAD_MODE == "gpu":
            raise RuntimeError("No GPU")
        main.engine_v1_supervisor = Supervisor()

    def save(config):
        events.append("save")
        if failure == "save":
            raise OSError("disk full")

    monkeypatch.setattr(main, "ENGINE_V1_ENABLED", True)
    monkeypatch.setattr(main, "NATIVE_DESKTOP", True)
    monkeypatch.setattr(main, "engine_v1_supervisor", Supervisor())
    monkeypatch.setattr(main, "LLAMA_LOAD_MODE", "cpu")
    monkeypatch.setattr(main, "MODEL_ID", "local")
    monkeypatch.setattr(main, "start_engine_v1", start)
    for key in ("LLAMA_MODEL_PATH", "LLAMA_CONTEXT_SIZE", "LLAMA_THREADS", "LLAMA_GPU_LAYERS", "STREAM_CUDA"):
        monkeypatch.setattr(main, key, getattr(main, key))
    monkeypatch.setattr(main, "STREAM_BUDGET", dict(main.STREAM_BUDGET))
    monkeypatch.setattr(installer, "_registry_rows", lambda: {"local":{"verified":True, "path":str(path)}})
    monkeypatch.setattr(installer, "build_configuration", lambda req: dict(
        model_id="local", mode=req.mode, context_size=2048, threads=2, gpu_layers=999))
    monkeypatch.setattr(installer, "save_configuration", save)
    req = installer.ConfigureRequest(model_id="local",mode="gpu")
    if failure:
        with pytest.raises(HTTPException) as exc:
            asyncio.run(main.apply_placement(req))
        assert "Restored" in exc.value.detail
        if failure == "router":
            assert events.count("test") == 1 and "CUDA MoE" in exc.value.detail
        assert events[-1] == "start cpu"
        assert main.LLAMA_LOAD_MODE == "cpu"
        assert main.engine_v1_supervisor is not None
        assert ("save" in events) == (failure == "save")
    else:
        assert asyncio.run(main.apply_placement(req))["generation_test"] == "passed"
        assert events == ["stop", "start gpu", "test", "save"]

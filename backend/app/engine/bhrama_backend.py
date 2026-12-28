"""Owned BhramaEngine server adapter for Brahma Desk.

Only the local process spawned by this adapter is ever stopped. The
server binary and adjacent runtime DLLs are used in-place from the selected
runtime directory.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
from contextlib import asynccontextmanager
import socket
import subprocess
import time
import uuid
from pathlib import Path
from typing import AsyncIterator, BinaryIO

import httpx

from .contracts import (
    EngineError,
    EngineErrorCode,
    EngineHealth,
    EngineSettings,
    EngineState,
    GenerationChunk,
    GenerationRequest,
    ModelArtifact,
    ResourcePlan,
)


class BhramaEngineBackend:
    """InferenceBackend implementation backed by a private server process."""

    def __init__(
        self,
        executable: Path,
        *,
        host: str = "127.0.0.1",
        startup_timeout: float = 90.0,
        request_timeout: float = 120.0,
    ) -> None:
        self._executable = Path(executable).expanduser().resolve()
        self._host = host
        self._startup_timeout = startup_timeout
        self._request_timeout = request_timeout
        self._process: subprocess.Popen | None = None
        self._base_url: str | None = None
        self._model: ModelArtifact | None = None
        self._settings: EngineSettings | None = None
        self._last_message: str | None = None
        self._layers: dict[str, int] = {}
        self._client: httpx.AsyncClient | None = None
        self._engine_log: BinaryIO | None = None
        # Keep HTTP connection reuse independent from engine experiment modes.
        # The legacy `full` switch remains supported for existing local tests.
        reuse_http = os.getenv("BHRAMA_HTTP_REUSE")
        if reuse_http is None:
            reuse_http = "1" if os.getenv("BHRAMA_DESKTOP_LATENCY") == "full" else "0"
        self._reuse_http = (
            reuse_http.strip().lower() in {"1", "true", "yes", "on"}
            and self.name == "bhrama-engine" and host == "127.0.0.1"
        )

    @property
    def display_name(self) -> str:
        return "BhramaEngine" if self.name == "bhrama-engine" else "Local model server"

    @staticmethod
    def _server_reason(payload: object) -> str:
        error = payload.get("error") if isinstance(payload, dict) else None
        message = error.get("message") if isinstance(error, dict) else error
        if isinstance(message, str) and message.strip():
            return " ".join(message.split())[:280]
        return "The server did not provide a reason."

    def _failure_reason(self, exc: httpx.HTTPError) -> str:
        if isinstance(exc, httpx.HTTPStatusError):
            response = exc.response
            try:
                reason = self._server_reason(response.json())
            except (ValueError, httpx.ResponseNotRead):
                reason = response.reason_phrase
            return f"HTTP {response.status_code} · {reason}"
        code = self._process.poll() if self._process is not None else None
        if code is not None:
            return f"The server exited with code {code}."
        if isinstance(exc, httpx.TimeoutException):
            return f"The local request timed out ({type(exc).__name__})."
        return f"Local connection error ({type(exc).__name__})."

    @asynccontextmanager
    async def _http(self, timeout: float) -> AsyncIterator[httpx.AsyncClient]:
        # Reuse transport setup, never a response body or model conversation.
        if not self._reuse_http:
            async with httpx.AsyncClient(timeout=timeout, trust_env=self._host != "127.0.0.1") as client:
                yield client
            return
        if self._client is None:
            timeout = 3600.0 if self._settings and self._settings.mode == "cpu+ram+ssd+gpu" else self._request_timeout
            self._client = httpx.AsyncClient(timeout=timeout, trust_env=False)
        yield self._client

    @property
    def name(self) -> str:
        return "bhrama-engine" if self._executable.name.lower() == "bhramaengine.exe" else "llama.cpp-server-owned"

    async def inspect_model(self, path: Path) -> ModelArtifact:
        candidate = Path(path).expanduser().resolve()
        if not candidate.is_file():
            raise EngineError(
                EngineErrorCode.MODEL_NOT_FOUND,
                "The selected GGUF model file does not exist.",
                "inspect_model",
                {"path": str(candidate)},
            )
        if candidate.suffix.casefold() != ".gguf":
            raise EngineError(
                EngineErrorCode.MODEL_INVALID_GGUF,
                "The selected model must use the .gguf file extension.",
                "inspect_model",
            )
        try:
            with candidate.open("rb") as stream:
                magic = stream.read(4)
        except OSError as exc:
            raise EngineError(
                EngineErrorCode.MODEL_NOT_FOUND,
                "The model file could not be read.",
                "inspect_model",
                {"reason": str(exc)},
            ) from exc
        if magic != b"GGUF":
            raise EngineError(
                EngineErrorCode.MODEL_INVALID_GGUF,
                "The model file does not contain the GGUF magic header.",
                "inspect_model",
            )
        started = time.perf_counter()
        digest = await asyncio.to_thread(self._sha256, candidate)
        record_latency("verify", started)
        return ModelArtifact(
            model_id=candidate.stem,
            path=candidate,
            sha256=digest,
            verified=True,
            metadata={"size_bytes": candidate.stat().st_size},
        )

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    async def plan(
        self, model: ModelArtifact, settings: EngineSettings
    ) -> ResourcePlan:
        if not self._executable.is_file():
            raise EngineError(
                EngineErrorCode.RUNTIME_NOT_INSTALLED,
                "Brahma Desk could not find the configured engine executable.",
                "plan",
                {"executable": str(self._executable)},
            )
        if settings.mode in {"cpu", "cpu+ram"}:
            selected_mode = settings.mode
        elif settings.mode in {"gpu", "hybrid", "cpu+gpu", "cpu+ram+gpu", "cpu+ram+ssd+gpu"}:
            selected_mode = settings.mode
        else:
            selected_mode = "auto"
        # GGUF metadata is not parsed here. This is a transparent weight-size
        # estimate, not a hardware compatibility guarantee.
        size_gb = model.path.stat().st_size / (1024 ** 3)
        return ResourcePlan(
            selected_mode=selected_mode,
            context_size=settings.context_size,
            estimated_ram_gb=round(size_gb + 2.0, 2),
            estimated_vram_gb=round(size_gb + 1.0, 2) if selected_mode not in {"cpu", "cpu+ram"} else 0.0,
            warnings=("Memory estimates are conservative heuristics, not a hardware guarantee.",),
        )

    @staticmethod
    def _available_port(host: str) -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind((host, 0))
            return int(probe.getsockname()[1])

    def _build_command(
        self, model: ModelArtifact, settings: EngineSettings, *, port: int | None = None
    ) -> list[str]:
        """Build the local inference command for the selected local model."""
        if port is None:
            port = self._available_port(self._host)
        if settings.mode in {"cpu", "cpu+ram"}:
            gpu_layers = 0
        elif settings.gpu_layers is not None:
            gpu_layers = max(0, settings.gpu_layers)
        elif settings.mode in {"hybrid", "cpu+gpu", "cpu+ram+gpu", "cpu+ram+ssd+gpu"}:
            gpu_layers = 20
        elif settings.mode == "gpu":
            gpu_layers = 999
        else:
            gpu_layers = 20

        threads = settings.threads or max(1, min((__import__("os").cpu_count() or 4) - 1, 16))
        cmd = [
            str(self._executable), "-m", str(model.path),
            "--alias", model.model_id, "--host", self._host, "--port", str(port),
            "-t", str(threads), "-c", str(settings.context_size),
            "-ngl", str(gpu_layers), "--no-webui",
        ]
        if "bhrama" in self._executable.name.lower():
            cmd.extend(["--load-mode", settings.mode])
            ssd_cache_dir = settings.extra.get("ssd_cache_dir") if settings.extra else None
            if ssd_cache_dir:
                cmd.extend(["--ssd-cache-dir", str(ssd_cache_dir)])
            if settings.mode == "cpu+ram+ssd+gpu":
                cmd.extend(["--weight-stream-mb", str(settings.extra.get("staging_mb", 32)), "--flash-kv", "--kv-prefetch", "on",
                            "--prefill-mode", "auto"])
                if ssd_cache_dir:
                    cmd.extend(["--flash-kv-dir", str(Path(ssd_cache_dir) / "flashkv")])
                if settings.extra.get("cache_mb"):
                    cmd.extend(["--weight-cache-mb", str(settings.extra["cache_mb"])])
                if settings.extra.get("stream_cuda"):
                    cmd.append("--weight-stream-cuda")
        return cmd

    async def start(
        self, model: ModelArtifact, settings: EngineSettings
    ) -> EngineHealth:
        start_started = time.perf_counter()
        if self._process is not None and self._process.poll() is None:
            if self._model and self._model.path == model.path and self._settings == settings:
                record_latency("engine_process_reused", start_started, pid=self._process.pid,
                               model_id=model.model_id, mode=settings.mode)
                return await self.health()
            await self.stop()
        if not self._executable.is_file():
            raise EngineError(
                EngineErrorCode.RUNTIME_NOT_INSTALLED,
                "The configured engine executable does not exist.",
                "start",
                {"executable": str(self._executable)},
            )

        port = self._available_port(self._host)
        command = self._build_command(model, settings, port=port)
        # Run from the binary directory so Windows resolves CUDA/GGML DLLs
        # distributed alongside the engine. Diagnostics are opt-in because the
        # engine log can grow during long sessions.
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        stdout_target = subprocess.DEVNULL
        stderr_target = subprocess.DEVNULL
        log_value = os.getenv("BHRAMA_ENGINE_LOG", "").strip()
        if log_value and self.name == "bhrama-engine":
            log_path = Path(log_value).expanduser()
            try:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                self._engine_log = log_path.open("ab", buffering=0)
                stdout_target = self._engine_log
                stderr_target = subprocess.STDOUT
            except OSError as exc:
                self._engine_log = None
                raise EngineError(
                    EngineErrorCode.CONFIGURATION_INVALID,
                    f"Could not open the requested engine diagnostic log ({type(exc).__name__}).",
                    "start",
                    {"reason": str(exc)},
                ) from exc
        try:
            self._process = subprocess.Popen(
                command,
                cwd=str(self._executable.parent),
                stdin=subprocess.DEVNULL,
                stdout=stdout_target,
                stderr=stderr_target,
                creationflags=creationflags,
            )
        except OSError as exc:
            self._process = None
            if self._engine_log is not None:
                self._engine_log.close()
                self._engine_log = None
            raise EngineError(
                EngineErrorCode.RUNTIME_START_FAILED,
                f"Could not start {self.display_name} ({exc.strerror or type(exc).__name__}).",
                "start",
                {"reason": str(exc)},
            ) from exc

        self._base_url = f"http://{self._host}:{port}"
        self._model = model
        self._settings = settings
        record_latency("engine_spawned", start_started, pid=self._process.pid,
                       model_id=model.model_id, mode=settings.mode,
                       model_size_bytes=model.metadata.get("size_bytes", 0))
        deadline = time.monotonic() + self._startup_timeout
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                return_code = self._process.returncode
                self._last_message = f"{self.display_name} exited during startup (code {return_code})."
                await self.stop()
                raise EngineError(
                    EngineErrorCode.RUNTIME_START_FAILED,
                    self._last_message,
                    "start",
                    {"return_code": return_code},
                )
            if await self._endpoint_ready():
                record_latency("engine_ready", start_started, pid=self._process.pid,
                               model_id=model.model_id, mode=settings.mode,
                               gpu_layers=self._layers.get("gpu_layers"),
                               total_layers=self._layers.get("total_layers"))
                return EngineHealth(
                    state=EngineState.READY,
                    backend=self.name,
                    model_id=model.model_id,
                    process_owned=True,
                    generation_ready=True,
                    diagnostics={"base_url": self._base_url, "pid": self._process.pid},
                )
            await asyncio.sleep(0.5)

        record_latency("engine_start_timeout", start_started, model_id=model.model_id,
                       mode=settings.mode, timeout_seconds=self._startup_timeout)
        await self.stop()
        raise EngineError(
            EngineErrorCode.RUNTIME_START_FAILED,
            f"{self.display_name} did not become ready within {self._startup_timeout:g} seconds.",
            "start",
            {"timeout_seconds": self._startup_timeout},
        )

    async def _endpoint_ready(self) -> bool:
        if not self._base_url:
            return False
        try:
            async with self._http(1.5) as client:
                response = await client.get(f"{self._base_url}/v1/models", timeout=1.5)
                if response.status_code == 200 and self.name == "bhrama-engine":
                    # Older releases only return the model identifier.
                    try:
                        info = response.json()["data"][0]
                        gpu, total = info["gpu_layers"], info["total_layers"]
                        if isinstance(gpu, int) and isinstance(total, int) and 0 <= gpu <= total:
                            self._layers = {"gpu_layers": gpu, "total_layers": total}
                    except (ValueError, KeyError, TypeError, IndexError):
                        pass
                return response.status_code == 200
        except httpx.HTTPError:
            return False

    async def health(self) -> EngineHealth:
        alive = self._process is not None and self._process.poll() is None
        ready = alive and await self._endpoint_ready()
        return EngineHealth(
            state=EngineState.READY if ready else (EngineState.STOPPED if not alive else EngineState.STARTING),
            backend=self.name,
            model_id=self._model.model_id if self._model else None,
            process_owned=alive,
            generation_ready=bool(ready),
            message=self._last_message,
            diagnostics={
                "base_url": self._base_url,
                "pid": self._process.pid if alive and self._process else None,
                **self._layers,
            },
        )

    async def generate(
        self, request: GenerationRequest
    ) -> AsyncIterator[GenerationChunk]:
        started = time.perf_counter()
        request_id = str(request.options.get("_brahma_request_id") or uuid.uuid4().hex)
        preflight_started = time.perf_counter()
        endpoint_ready = await self._endpoint_ready()
        record_latency("engine_request_preflight", preflight_started,
                       request_id=request_id, ready=bool(endpoint_ready),
                       pid=self._process.pid if self._process is not None else None)
        if not endpoint_ready or not self._base_url or not self._model:
            raise EngineError(
                EngineErrorCode.ENGINE_NOT_READY,
                f"{self.display_name} is not ready for generation.",
                "generate",
            )

        payload = {
            **{key: value for key, value in request.options.items() if key != "_brahma_request_id"},
            "model": self._model.model_id,
            "messages": request.messages or [
                {"role": "user", "content": request.prompt}
            ],
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "stream": request.stream,
        }

        try:
            async with self._http(3600.0 if self._settings and self._settings.mode == "cpu+ram+ssd+gpu" else self._request_timeout) as client:
                record_latency("request_setup", started, request_id=request_id,
                               streaming=bool(request.stream), pid=self._process.pid if self._process else None)
                if not request.stream:
                    response = await client.post(
                        f"{self._base_url}/v1/chat/completions",
                        json=payload,
                    )
                    response.raise_for_status()
                    data = response.json()
                    if data.get("error"):
                        raise ValueError(self._server_reason(data))
                    choices = data.get("choices") or []
                    answer = (
                        choices[0].get("message", {}).get("content", "")
                        if choices else ""
                    )
                    if not isinstance(answer, str) or not answer.strip():
                        raise ValueError("The model returned no text")

                    record_latency("first_upstream", started, request_id=request_id,
                                   streaming=False, output_chars=len(answer))
                    record_latency("request_complete", started, request_id=request_id,
                                   streaming=False, chunks=1, output_chars=len(answer),
                                   finish_reason="stop")
                    yield GenerationChunk(
                        text=answer,
                        finished=True,
                        finish_reason="stop",
                    )
                    return

                answer_seen = False
                chunk_count = 0
                output_chars = 0
                finish_reason_seen: str | None = None
                async with client.stream(
                    "POST",
                    f"{self._base_url}/v1/chat/completions",
                    json=payload,
                    headers={"Accept": "text/event-stream"},
                ) as response:
                    if response.status_code >= 400:
                        await response.aread()
                    response.raise_for_status()

                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if not data:
                            continue
                        if data == "[DONE]":
                            break

                        event = json.loads(data)
                        if event.get("error"):
                            raise ValueError(self._server_reason(event))
                        choices = event.get("choices") or []
                        if not choices:
                            continue

                        choice = choices[0]
                        delta = choice.get("delta") or {}
                        content = delta.get("content", "")
                        if content:
                            if not isinstance(content, str):
                                raise ValueError(
                                    "The model returned an invalid text chunk"
                                )
                            chunk_count += 1
                            output_chars += len(content)
                            if not answer_seen:
                                record_latency("first_upstream", started, request_id=request_id,
                                               streaming=True, output_chars=len(content),
                                               pid=self._process.pid if self._process else None)
                            answer_seen = True
                            yield GenerationChunk(text=content)

                        finish_reason = choice.get("finish_reason")
                        if finish_reason is not None:
                            finish_reason_seen = str(finish_reason)
                            yield GenerationChunk(
                                text="",
                                finished=True,
                                finish_reason=finish_reason,
                            )

                if not answer_seen:
                    raise ValueError("The streaming response contained no text")
                record_latency("request_complete", started, request_id=request_id,
                               streaming=True, chunks=chunk_count, output_chars=output_chars,
                               finish_reason=finish_reason_seen,
                               pid=self._process.pid if self._process else None)

        except httpx.HTTPError as exc:
            record_latency("request_failed", started, request_id=request_id,
                           error_type=type(exc).__name__)
            raise EngineError(
                EngineErrorCode.GENERATION_FAILED,
                f"{self.display_name} generation failed. {self._failure_reason(exc)}",
                "generate",
                {"reason": str(exc)},
            ) from exc
        except (ValueError, KeyError, TypeError) as exc:
            record_latency("request_failed", started, request_id=request_id,
                           error_type=type(exc).__name__)
            raise EngineError(
                EngineErrorCode.GENERATION_FAILED,
                f"{self.display_name} returned an invalid response. {exc}",
                "generate",
                {"reason": str(exc)},
            ) from exc

    async def stop(self) -> None:
        process = self._process
        self._layers = {}
        client, self._client = self._client, None
        if process is not None:
            try:
                if process.poll() is None:
                    process.terminate()
                    try:
                        await asyncio.to_thread(process.wait, timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        await asyncio.to_thread(process.wait, timeout=5)
            finally:
                self._process = None
                self._base_url = None
                self._model = None
                self._settings = None
        if self._engine_log is not None:
            try:
                self._engine_log.flush()
            finally:
                self._engine_log.close()
                self._engine_log = None
        if client is not None:
            await client.aclose()


def record_latency(stage: str, started: float, **fields: object) -> None:
    """Append local timing metadata without storing prompts, responses or personal data."""
    path = os.getenv("BRAHMA_LATENCY_LOG")
    if path:
        event: dict[str, object] = {"stage": stage, "ms": (time.perf_counter() - started) * 1000}
        event.update(fields)
        try:
            log_path = Path(path).expanduser()
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf8") as fh:
                print(json.dumps(event, separators=(",", ":"), default=str), file=fh)
        except OSError:
            pass

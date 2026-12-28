"""Smart-installer services for Brahma Desk.

Uses the existing FastAPI process and per-user data directory. All downloaded
models are written to a dedicated models directory and atomically renamed only
after integrity checks pass.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import platform
import re
import shutil
import sqlite3
import subprocess
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/installer", tags=["installer"])

def _data_dir() -> Path:
    override = os.getenv("BRAHMA_DATA_DIR")
    if override:
        return Path(override).expanduser()
    if os.getenv("APPDATA"):
        return Path(os.environ["APPDATA"]) / "brahma-desk"
    return Path.home() / ".local" / "share" / "brahma-desk"

DATA_DIR = _data_dir()
MODEL_DIR = Path(os.getenv("BRAHMA_MODEL_DIR", str(DATA_DIR / "models"))).expanduser()
MODEL_DIR.mkdir(parents=True, exist_ok=True)
SSD_CACHE_DIR = Path(os.getenv("BRAHMA_SSD_CACHE_DIR", str(DATA_DIR / "model ssd cache"))).expanduser()
SSD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
REGISTRY_DB = DATA_DIR / "brahma_desk.sqlite3"

PLACEMENT_OPTIONS: list[dict[str, str]] = [
    {"id": "gpu", "label": "Full GPU"},
    {"id": "cpu+ram", "label": "CPU + RAM"},
    {"id": "cpu+ram+ssd+gpu", "label": "CPU + RAM + SSD + GPU"},
]
GGUF_MAGIC = b"GGUF"
DOWNLOADS: dict[str, dict[str, Any]] = {}
DOWNLOAD_TASKS: dict[str, asyncio.Task] = {}
DOWNLOAD_LOCK = asyncio.Lock()

# Catalog metadata is intentionally curated. File size and SHA-256 are resolved
# from Hugging Face at download time instead of trusting guessed values.
def _qwen(size: float, file_bytes: int, purpose: str, *, coder: bool = False) -> dict[str, Any]:
    # Single-file Q4_K_M sizes from the upstream file listings. The downloader
    # still resolves the current revision, size and checksum before transfer.
    family = "Qwen2.5 Coder" if coder else "Qwen2.5"
    stem = f"{family.replace(' ', '-')}-{size:g}B-Instruct"
    ram, vram = {0.5: (4, 2), 1.5: (6, 3), 3: (10, 4), 7: (16, 8),
                 14: (24, 12), 32: (32, 24), 72: (64, 56)}[size]
    return {
        "id": f"qwen25-{'coder-' if coder else ''}{size:g}b-q4km",
        "name": f"{family} {size:g}B" + ("" if coder else " Instruct"),
        "repo_id": f"bartowski/{stem}-GGUF", "filename": stem + "-Q4_K_M.gguf",
        "family": family, "parameters_b": size, "quantization": "Q4_K_M",
        "context_default": 8192, "purpose": purpose, "file_bytes": file_bytes,
        "license": "See model license" if size in (3, 72) else "Apache-2.0",
        "minimum_ram_gb": min(8, ram), "recommended_ram_gb": ram,
        "minimum_vram_gb": max(1, vram-2), "recommended_vram_gb": vram,
    }


if __package__:
    from . import native_preview
else:
    import native_preview

def _qwen_moe(stem: str, variant: str, size: int, purpose: str, *skills: str,
              quant: str = "Q4_K_M") -> dict[str, Any]:
    return {
        "id": f"qwen3-moe-{variant}-{quant.lower()}", "name": stem.replace("-", " "),
        "repo_id": f"unsloth/{stem}-GGUF", "filename": f"{stem}-{quant}.gguf",
        "family": "Qwen3 MoE", "moe": True, "capabilities": ["Text", *skills],
        "parameters_b": 30, "quantization": quant, "context_default": 2048,
        "purpose": purpose, "file_bytes": size, "license": "See model license",
        "minimum_ram_gb": 16, "recommended_ram_gb": 32,
        "minimum_vram_gb": 4, "recommended_vram_gb": 24,
    }


CATALOG = [
    _qwen(3, 1929903264, "Everyday writing and chat"),
    _qwen(0.5, 397808192, "Short replies on small devices"),
    _qwen(1.5, 986048768, "Quick drafts and summaries"),
    _qwen(7, 4683074240, "General questions and analysis"),
    _qwen(14, 8988110976, "Longer writing and analysis"),
    _qwen(32, 19851336576, "Complex prompts on high-memory systems"),
    _qwen(72, 47415715488, "Large model · SSD streaming unverified"),
    _qwen(1.5, 986048800, "Small code snippets", coder=True),
    _qwen(3, 1929903360, "Explain functions and tests", coder=True),
    _qwen(7, 4683074336, "Code generation and debugging", coder=True),
    _qwen(14, 8988111072, "Code review and refactoring", coder=True),
    _qwen_moe("Qwen3-30B-A3B", "chat", 18556686912, "General chat and reasoning", "Reasoning"),
    _qwen_moe("Qwen3-30B-A3B", "chat", 14711847488, "Smaller download for chat and reasoning",
              "Reasoning", quant="Q3_K_M"),
    _qwen_moe("Qwen3-30B-A3B-Instruct-2507", "instruct", 18556686752, "Direct answers and writing"),
    _qwen_moe("Qwen3-30B-A3B-Thinking-2507", "thinking", 18556686752,
              "Multi-step reasoning and math", "Reasoning"),
    _qwen_moe("Qwen3-Coder-30B-A3B-Instruct", "coder", 18556689568,
              "Code generation and debugging", "Code"),
    *native_preview.CATALOG.values(),
]


class DownloadRequest(BaseModel):
    model_id: str = Field(min_length=1, max_length=100)

class ConfigureRequest(BaseModel):
    stream_cuda: bool = False
    staging_mb: int = Field(default=32, ge=1, le=256)
    cache_mb: int = Field(default=0, ge=0, le=4096)
    model_id: str = Field(min_length=1, max_length=100)
    context_size: int = Field(default=8192, ge=512, le=131072)
    mode: str = Field(
        default="auto",
        pattern=r"^(auto|cpu|cpu\+ram|hybrid|cpu\+gpu|cpu\+ram\+gpu|cpu\+ram\+ssd\+gpu|gpu)$",
    )

def _powershell_json(script: str) -> Any:
    if platform.system() != "Windows":
        return None
    try:
        completed = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True, text=True, timeout=8, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if completed.returncode != 0 or not completed.stdout.strip():
            return None
        return json.loads(completed.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None

def _hardware_snapshot() -> dict[str, Any]:
    cpu_script = (
        "$ErrorActionPreference='SilentlyContinue'; "
        "$c=Get-CimInstance Win32_Processor | Select-Object -First 1 Name,NumberOfCores,NumberOfLogicalProcessors; "
        "$s=Get-CimInstance Win32_ComputerSystem; "
        "$g=Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM,DriverVersion; "
        "[pscustomobject]@{cpu=$c;memory_bytes=$s.TotalPhysicalMemory;gpus=@($g)} | ConvertTo-Json -Depth 4 -Compress"
    )
    raw = _powershell_json(cpu_script)
    cpu = raw.get("cpu") if isinstance(raw, dict) else None
    memory_bytes = raw.get("memory_bytes") if isinstance(raw, dict) else None
    gpu_rows = raw.get("gpus", []) if isinstance(raw, dict) else []
    if isinstance(gpu_rows, dict):
        gpu_rows = [gpu_rows]
    gpus = []
    for gpu in gpu_rows if isinstance(gpu_rows, list) else []:
        if not isinstance(gpu, dict):
            continue
        try:
            vram = int(gpu.get("AdapterRAM") or 0)
        except (ValueError, TypeError):
            vram = 0
        gpus.append({
            "name": gpu.get("Name") or "Unknown GPU",
            "vram_bytes_reported": vram,
            "vram_gb_reported": round(vram / (1024 ** 3), 2) if vram else None,
            "driver_version": gpu.get("DriverVersion"),
            "vram_note": "Windows AdapterRAM can be inaccurate for modern GPUs.",
        })
    total_ram = round(int(memory_bytes) / (1024 ** 3), 2) if memory_bytes else None
    try:
        disk_free = round(shutil.disk_usage(MODEL_DIR).free / (1024 ** 3), 2)
    except OSError:
        disk_free = None
    return {
        "platform": platform.platform(),
        "os": platform.system(),
        "os_release": platform.release(),
        "architecture": platform.machine(),
        "cpu": {
            "name": (cpu or {}).get("Name") or platform.processor() or "Unknown CPU",
            "physical_cores": (cpu or {}).get("NumberOfCores"),
            "logical_cores": (cpu or {}).get("NumberOfLogicalProcessors") or os.cpu_count(),
        },
        "ram_gb": total_ram,
        "gpus": gpus,
        "model_directory": str(MODEL_DIR),
        "model_directory_free_gb": disk_free,
        "detected_at": int(time.time()),
        "limitations": [
            "GPU VRAM detection through Win32_VideoController is best-effort and may be inaccurate.",
            "GPU compute support is not inferred from the GPU name alone.",
            "Compatibility estimates include model weights and runtime headroom, not a guaranteed performance prediction.",
        ],
    }

def _model_path(model_id: str) -> Path:
    entry = next((m for m in CATALOG if m["id"] == model_id), None)
    if not entry:
        raise HTTPException(status_code=404, detail="Unknown catalog model")
    # Catalog filenames are fixed; never accept arbitrary paths from a client.
    return MODEL_DIR / entry["filename"]

def _registry_init() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(REGISTRY_DB, timeout=10) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS installer_models (
            model_id TEXT PRIMARY KEY, repo_id TEXT NOT NULL, filename TEXT NOT NULL,
            path TEXT NOT NULL, size_bytes INTEGER NOT NULL, sha256 TEXT NOT NULL,
            verified INTEGER NOT NULL, added_at REAL NOT NULL, metadata_json TEXT NOT NULL
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS installer_settings (
            key TEXT PRIMARY KEY, value_json TEXT NOT NULL, updated_at REAL NOT NULL
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS installer_download_jobs (
            job_id TEXT PRIMARY KEY, status TEXT NOT NULL, job_json TEXT NOT NULL,
            updated_at REAL NOT NULL
        )""")

def _persist_job(job: dict[str, Any]) -> None:
    _registry_init()
    with sqlite3.connect(REGISTRY_DB, timeout=10) as db:
        db.execute(
            """INSERT INTO installer_download_jobs(job_id,status,job_json,updated_at)
               VALUES(?,?,?,?) ON CONFLICT(job_id) DO UPDATE SET
               status=excluded.status, job_json=excluded.job_json, updated_at=excluded.updated_at""",
            (job["id"], job["status"], json.dumps(job), time.time()),
        )

def _hydrate_jobs() -> None:
    _registry_init()
    with sqlite3.connect(REGISTRY_DB, timeout=10) as db:
        rows = db.execute("SELECT job_id,job_json FROM installer_download_jobs").fetchall()
    for job_id, encoded in rows:
        if job_id in DOWNLOADS:
            continue
        try:
            job = json.loads(encoded)
        except (TypeError, ValueError):
            continue
        if job.get("status") in {"queued", "downloading"}:
            job["status"] = "failed"
            job["error"] = "Download was interrupted when Brahma Desk closed. Retry to resume from the partial file."
            _persist_job(job)
        DOWNLOADS[job_id] = job

def _registry_rows() -> dict[str, dict[str, Any]]:
    _registry_init()
    with sqlite3.connect(REGISTRY_DB, timeout=10) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("SELECT * FROM installer_models").fetchall()
    result = {}
    for row in rows:
        item = dict(row)
        if not Path(item["path"]).is_file():
            continue
        item["metadata"] = json.loads(item.pop("metadata_json") or "{}")
        item["verified"] = bool(item["verified"])
        result[item["model_id"]] = item
    return result

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _running_llama_model_paths() -> list[Path]:
    """Return GGUF paths explicitly passed to a running llama-server process."""
    if platform.system() != "Windows":
        return []
    script = (
        "$ErrorActionPreference='SilentlyContinue'; "
        "$p=Get-CimInstance Win32_Process | Where-Object { "
        "($_.Name -like 'llama-server*' -or $_.Name -like 'BhramaEngine*') -and $_.CommandLine }; "
        "$p | Select-Object -ExpandProperty CommandLine | ConvertTo-Json -Compress"
    )
    raw = _powershell_json(script)
    if isinstance(raw, str):
        command_lines = [raw]
    elif isinstance(raw, list):
        command_lines = [item for item in raw if isinstance(item, str)]
    else:
        command_lines = []
    found: list[Path] = []
    pattern = r'(?:^|\s)(?:-m|--model)(?:=|\s+)(?:"([^"]+\.gguf)"|([^\s"]+\.gguf))'
    for command_line in command_lines:
        match = re.search(pattern, command_line, flags=re.IGNORECASE)
        candidate = (match.group(1) or match.group(2)) if match else None
        if candidate:
            path = Path(candidate).expanduser()
            if path.is_file() and path.suffix.casefold() == ".gguf":
                found.append(path.resolve())
    return found


async def _hf_file_metadata(entry: dict[str, Any]) -> dict[str, Any]:
    model_url = f"https://huggingface.co/api/models/{entry['repo_id']}"
    headers = {"User-Agent": "BrahmaDesk/0.4.10"}
    last_exc: Exception | None = None
    revision: str | None = None
    items: list[dict[str, Any]] | None = None

    for attempt in range(3):
        try:
            async with httpx.AsyncClient(timeout=30, follow_redirects=True, headers=headers) as client:
                model_response = await client.get(model_url)
                model_response.raise_for_status()
                model_info = model_response.json()
                sha_candidate = model_info.get("sha")
                if isinstance(sha_candidate, str) and re.fullmatch(r"[0-9a-f]{40}", sha_candidate):
                    revision = sha_candidate
                else:
                    revision = "main"
                tree_url = f"https://huggingface.co/api/models/{entry['repo_id']}/tree/{revision}"
                response = await client.get(tree_url, params={"recursive": "true", "expand": "true"})
                response.raise_for_status()
                items = response.json()
                break
        except (httpx.HTTPError, ValueError) as exc:
            last_exc = exc
            if attempt < 2:
                await asyncio.sleep(1.5 * (attempt + 1))

    # Fallback: resolve directly via HEAD on /resolve/main/<filename> if API tree failed
    if items is None:
        resolve_url = f"https://huggingface.co/{entry['repo_id']}/resolve/main/{entry['filename']}"
        try:
            async with httpx.AsyncClient(timeout=30, follow_redirects=False, headers=headers) as client:
                head = await client.head(resolve_url)
                if head.status_code in (200, 301, 302, 307, 308):
                    commit_hdr = head.headers.get("x-repo-commit") or "main"
                    if re.fullmatch(r"[0-9a-f]{40}", commit_hdr):
                        revision = commit_hdr
                    else:
                        revision = "main"
                    size_hdr = head.headers.get("x-linked-size") or head.headers.get("content-length")
                    etag_hdr = (head.headers.get("x-linked-etag") or head.headers.get("etag") or "").strip('"')
                    sha_hdr = etag_hdr if re.fullmatch(r"[0-9a-f]{64}", etag_hdr) else None
                    if size_hdr and int(size_hdr) > 0:
                        return {
                            "size_bytes": int(size_hdr),
                            "sha256": sha_hdr,
                            "revision": revision,
                            "download_url": f"https://huggingface.co/{entry['repo_id']}/resolve/{revision}/{entry['filename']}",
                        }
        except (httpx.HTTPError, ValueError) as exc:
            last_exc = exc

        detail = str(last_exc).strip() or type(last_exc).__name__ if last_exc else "Unknown network error"
        raise HTTPException(
            status_code=502,
            detail=f"Could not resolve Hugging Face model metadata ({detail}). Check your internet connection and retry.",
        ) from last_exc

    target = entry["filename"].casefold()
    match = next((item for item in items if item.get("type") == "file" and item.get("path", "").casefold() == target), None)
    if not match:
        raise HTTPException(status_code=404, detail=f"Expected GGUF file was not found in {entry['repo_id']} at revision {revision}: {entry['filename']}")
    lfs = match.get("lfs") or {}
    size = match.get("size") or lfs.get("size")
    sha = lfs.get("sha256")
    if not sha and isinstance(lfs.get("oid"), str):
        oid = lfs["oid"].removeprefix("sha256:")
        if re.fullmatch(r"[0-9a-fA-F]{64}", oid):
            sha = oid.lower()
    if not size:
        raise HTTPException(status_code=502, detail="Hugging Face did not provide the file size")
    return {
        "size_bytes": int(size),
        "sha256": sha,
        "revision": revision or "main",
        "download_url": f"https://huggingface.co/{entry['repo_id']}/resolve/{revision or 'main'}/{entry['filename']}",
    }

def _select_llama_cpu_asset(release: dict[str, Any]) -> dict[str, Any]:
    """Select the official Windows x64 CPU archive from a GitHub release."""
    assets = release.get("assets")
    if not isinstance(assets, list):
        raise HTTPException(status_code=502, detail="The llama.cpp release did not contain an asset list")
    for asset in assets:
        if not isinstance(asset, dict):
            continue
        name = str(asset.get("name") or "").casefold()
        url = str(asset.get("browser_download_url") or "")
        if ("win-cpu-x64" in name or "win-cpu-x64" in url.casefold()) and name.endswith(".zip") and url.startswith("https://github.com/ggml-org/llama.cpp/releases/download/"):
            return asset
    raise HTTPException(status_code=502, detail="No official Windows x64 CPU archive was found in the latest llama.cpp release")


async def install_llama_cpu_runtime() -> dict[str, Any]:
    """Download and validate the official llama.cpp Windows x64 CPU release."""
    if platform.system() != "Windows" or platform.machine().casefold() not in {"amd64", "x86_64"}:
        raise HTTPException(status_code=422, detail="Automatic runtime installation currently supports Windows x64 only")
    release_url = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(connect=20, read=120, write=30, pool=30), follow_redirects=True, headers={"Accept": "application/vnd.github+json", "User-Agent": "BrahmaDesk"}) as client:
            response = await client.get(release_url)
            response.raise_for_status()
            release = response.json()
            asset = _select_llama_cpu_asset(release)
            download_url = asset["browser_download_url"]
            size = int(asset.get("size") or 0)
            if size <= 0 or size > 500 * 1024 * 1024:
                raise HTTPException(status_code=502, detail="The selected runtime archive has an unexpected size")
            archive_response = await client.get(download_url)
            archive_response.raise_for_status()
            archive_bytes = archive_response.content
    except HTTPException:
        raise
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=502, detail=f"Could not download the official llama.cpp CPU runtime: {exc}") from exc
    if len(archive_bytes) != size:
        raise HTTPException(status_code=502, detail="llama.cpp archive size did not match the release metadata")
    expected_digest = str(asset.get("digest") or "")
    if expected_digest.startswith("sha256:"):
        actual_digest = hashlib.sha256(archive_bytes).hexdigest()
        if actual_digest.casefold() != expected_digest.split(":", 1)[1].casefold():
            raise HTTPException(status_code=502, detail="llama.cpp archive SHA-256 verification failed")
    else:
        actual_digest = hashlib.sha256(archive_bytes).hexdigest()
    tag = re.sub(r"[^A-Za-z0-9._-]", "_", str(release.get("tag_name") or "latest"))
    runtime_root = DATA_DIR / "runtime" / "llama.cpp" / tag
    existing = next(runtime_root.rglob("llama-server.exe"), None) if runtime_root.is_dir() else None
    if existing and existing.is_file():
        return {"executable_path": str(existing.resolve()), "version": tag, "archive_sha256": actual_digest, "archive_checksum_verified": bool(expected_digest.startswith("sha256:")), "already_installed": True}
    runtime_root.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            members = archive.infolist()
            if len(members) > 10000:
                raise HTTPException(status_code=502, detail="Runtime archive contains too many entries")
            for member in members:
                normalized = member.filename.replace("\\", "/")
                parts = Path(normalized).parts
                if normalized.startswith("/") or any(part in {"..", ""} for part in parts) or (parts and ":" in parts[0]):
                    raise HTTPException(status_code=502, detail="Runtime archive contains an unsafe path")
                target = (runtime_root / normalized).resolve()
                if not target.is_relative_to(runtime_root.resolve()):
                    raise HTTPException(status_code=502, detail="Runtime archive path escapes the install directory")
            archive.extractall(runtime_root)
    except (zipfile.BadZipFile, OSError, RuntimeError) as exc:
        shutil.rmtree(runtime_root, ignore_errors=True)
        raise HTTPException(status_code=502, detail=f"Could not safely extract the llama.cpp runtime: {exc}") from exc
    executable = next(runtime_root.rglob("llama-server.exe"), None)
    if not executable or not executable.is_file():
        shutil.rmtree(runtime_root, ignore_errors=True)
        raise HTTPException(status_code=502, detail="The downloaded archive did not contain llama-server.exe")
    try:
        check = await asyncio.to_thread(subprocess.run, [str(executable), "--version"], capture_output=True, text=True, timeout=20, check=False, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError) as exc:
        shutil.rmtree(runtime_root, ignore_errors=True)
        raise HTTPException(status_code=502, detail=f"llama-server.exe failed its startup check: {exc}") from exc
    if check.returncode != 0:
        shutil.rmtree(runtime_root, ignore_errors=True)
        raise HTTPException(status_code=502, detail="llama-server.exe failed its --version smoke test")
    return {"executable_path": str(executable.resolve()), "version": tag, "archive_sha256": actual_digest, "archive_checksum_verified": bool(expected_digest.startswith("sha256:")), "already_installed": False}


def _recommendation(model: dict[str, Any], hardware: dict[str, Any]) -> tuple[str, list[str]]:
    ram = hardware.get("ram_gb") or 0
    gpus = hardware.get("gpus") or []
    vram = max((g.get("vram_gb_reported") or 0 for g in gpus), default=0)
    free_disk = hardware.get("model_directory_free_gb") or 0
    reasons = []
    # Approximate Q4 weight footprint plus runtime/KV-cache headroom.
    estimated_ram = model["parameters_b"] * 0.75 + 2.5
    if ram and ram < model["minimum_ram_gb"]:
        return "unsupported", [f"Detected RAM ({ram} GB) is below the conservative {model['minimum_ram_gb']} GB minimum."]
    if hardware.get("model_directory_free_gb") is not None and free_disk < model["parameters_b"] * 0.8:
        reasons.append("Model directory has limited free disk space.")
    if ram and ram < model["recommended_ram_gb"]:
        reasons.append(f"Recommended system RAM is {model['recommended_ram_gb']} GB; detected {ram} GB.")
    if vram >= model["recommended_vram_gb"]:
        reasons.append("Reported VRAM meets the model's recommended target; actual GPU backend support must still be verified.")
        return "recommended", reasons
    if vram >= model["minimum_vram_gb"]:
        reasons.append("Reported VRAM may support partial or full offload, depending on runtime and context length.")
        return "compatible_with_constraints", reasons
    if ram >= estimated_ram:
        reasons.append("CPU inference is the conservative path; generation speed depends on CPU and memory bandwidth.")
        return "compatible_with_constraints", reasons
    reasons.append("Hardware information is incomplete or below the conservative estimate; use a smaller model.")
    return "unknown", reasons

@router.get("/hardware")
async def get_hardware() -> dict[str, Any]:
    return _hardware_snapshot()

async def _native_inspection(path: Path) -> tuple[str | None, str]:
    try:
        probe = await asyncio.to_thread(
            subprocess.run, [os.environ["BRAHMA_PACKAGED_LLAMA_SERVER_EXE"], "--inspect-model", str(path)],
            capture_output=True, timeout=30, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if probe.returncode == 0 and b"Selected route: NATIVE" in probe.stdout.splitlines():
            match = re.search(rb"(?m)^Architecture:\s*[^\r\n(]+\(([a-zA-Z0-9_]+)\)", probe.stdout)
            return None, match[1].decode("ascii") if match else ""
        if b"Native support: NativePartial" in probe.stdout:
            return "Native validation is incomplete for this architecture.", ""
        return "Unsupported architecture or invalid GGUF layout.", ""
    except (OSError, KeyError, subprocess.TimeoutExpired):
        return "Could not inspect this file with BhramaEngine.", ""


async def _native_issue(path: Path) -> str | None:
    return (await _native_inspection(path))[0]


@router.get("/catalog")
async def get_catalog() -> dict[str, Any]:
    hardware = _hardware_snapshot()
    installed = _registry_rows()
    models = []
    local_paths = {str(Path(row["path"]).resolve()).casefold() for row in installed.values()
                   if (row.get("metadata") or {}).get("source") == "local" and Path(row["path"]).is_file()}
    for entry in CATALOG:
        if str(_model_path(entry["id"]).resolve()).casefold() in local_paths:
            continue
        if entry.get("preview"):
            status, reasons = "preview", ["CPU preview · loads on each reply. Up to 256 output tokens. No GPU offload."]
            if entry["preview"] == "diffusion":
                status, reasons = "diffusion", ["Create photorealistic 512 × 512 images locally. Uses a separate stable-diffusion.cpp CPU runtime. Generation can take several minutes."]
            if entry["preview"] == "vision":
                reasons.append("Install the SmolVLM vision projector too, then attach a photo in Chat.")
        else:
            status, reasons = _recommendation(entry, hardware)
            if entry.get("moe"):
                reasons.append("Qwen3 MoE · about 3B active parameters. Start at 2,048 tokens with automatic placement.")
                reasons.append("Check this GGUF with BhramaEngine after download. Individual variants may differ in chat formatting.")
        path = _model_path(entry["id"])
        models.append({
            **entry,
            "recommendation": status,
            "reasons": reasons,
            "installed": path.is_file() and (entry["id"] in installed or bool(entry.get("preview"))),
            "installed_path": str(path) if path.is_file() else None,
            "estimated_weight_gb": round(entry["file_bytes"] / 1024**3, 2),
        })
    known_ids = {item["id"] for item in CATALOG}
    for model_id, item in installed.items():
        metadata = item.get("metadata") or {}
        if model_id in known_ids or metadata.get("source") != "local":
            continue
        path = Path(item["path"])
        if not path.is_file():
            continue
        arch = ""
        if os.getenv("BRAHMA_NATIVE_DESKTOP") == "1":
            issue, arch = await _native_inspection(path)
            if issue:
                continue
        moe = arch in {"qwen2moe", "qwen2_moe", "qwen3moe", "qwen3_moe", "mixtral"}
        skills = ["Text"]
        if moe and "coder" in path.stem.lower():
            skills.append("Code")
        elif moe and arch.startswith("qwen3") and "instruct" not in path.stem.lower():
            skills.append("Reasoning")
        params = re.search(r"(?:^|[-_ ])(\d+(?:\.\d+)?)B(?:[-_. ]|$)", path.stem, re.I)
        quant = re.search(r"(?:^|[-_ ])((?:I?Q\d[A-Z0-9_]*|BF16|F16|F32))$", path.stem, re.I)
        size_gb = round(item["size_bytes"] / (1024 ** 3), 2)
        models.append({
            "id": model_id, "name": Path(item["filename"]).stem,
            "repo_id": "local-file", "filename": item["filename"],
            "family": arch or "Local GGUF", "parameters_b": float(params[1]) if params else None,
            "moe": moe, "capabilities": skills,
            "quantization": quant[1].upper() if quant else "unknown", "context_default": 2048 if moe else 4096,
            "purpose": "Existing local model", "license": "User supplied",
            "minimum_ram_gb": 0, "recommended_ram_gb": 0,
            "minimum_vram_gb": 4, "recommended_vram_gb": max(6, size_gb + 2),
            "recommendation": "unknown",
            "reasons": ["Local model discovered in the Brahma Desk model directory; origin/license are not independently verified."],
            "installed": True, "installed_path": item["path"],
            "estimated_weight_gb": size_gb,
        })
    return {"hardware": hardware, "models": models, "source": "curated catalog plus locally discovered GGUF models"}

@router.post("/scan-local")
async def scan_local_models() -> dict[str, Any]:
    _registry_init()
    registered = _registry_rows()
    catalog_paths = {str(_model_path(item["id"]).resolve()).casefold()
                     for item in CATALOG if item["id"] in registered or item.get("preview")}
    discovered = []
    rejected = []
    candidates: dict[str, Path] = {}
    # A clean install consumes this one-shot marker and deliberately ignores
    # unrelated local GGUF files on the first scan, ensuring the recommended
    # model is downloaded fresh instead of reusing a previous model.
    clean_marker = DATA_DIR / "clean-install-pending.json"
    clean_first_scan = clean_marker.is_file()
    if clean_first_scan:
        try:
            clean_marker.unlink()
        except OSError:
            pass

    # Never recursively scan whole drives; skip inaccessible paths and duplicate roots.
    roots = [MODEL_DIR]
    if not clean_first_scan:
        roots.extend([
            Path.home() / "Models",
            Path.home() / "models",
            Path.home() / "Downloads",
            Path.home() / "Documents" / "Models",
            Path(os.getenv("USERPROFILE", str(Path.home()))) / "models",
            Path(os.getenv("USERPROFILE", str(Path.home()))) / "Downloads",
        ])
    seen_roots: set[str] = set()
    for root in roots:
        try:
            key = str(root.resolve()).casefold()
            if key in seen_roots or not root.is_dir():
                continue
            seen_roots.add(key)
            # Bound search depth to prevent expensive scans of unrelated folders.
            for path in root.glob("*.gguf"):
                candidates[str(path.resolve()).casefold()] = path
            if root != MODEL_DIR:
                for child in root.iterdir():
                    if child.is_dir() and not child.is_symlink():
                        for path in child.glob("*.gguf"):
                            candidates[str(path.resolve()).casefold()] = path
        except OSError:
            continue
    # Always honor an explicitly selected installer model, even on the first clean scan.
    selected_model = os.getenv("BRAHMA_SELECTED_MODEL_PATH", "").strip()
    if selected_model:
        selected_path = Path(selected_model).expanduser()
        if selected_path.suffix.casefold() == ".gguf" and selected_path.is_file():
            candidates[str(selected_path.resolve()).casefold()] = selected_path

    if not clean_first_scan:
        for path in _running_llama_model_paths():
            candidates[str(path.resolve()).casefold()] = path
    known_local = {str(Path(row["path"]).resolve()).casefold(): row for row in registered.values()
                   if (row.get("metadata") or {}).get("source") == "local"}
    for path in candidates.values():
        if str(path.resolve()).casefold() in catalog_paths:
            continue
        try:
            if not path.is_file() or path.stat().st_size < 1024 * 1024:
                rejected.append({"filename": path.name, "reason": "File is too small to be a valid model"})
                continue
            with path.open("rb") as stream:
                if stream.read(4) != GGUF_MAGIC:
                    rejected.append({"filename": path.name, "reason": "GGUF magic header is missing"})
                    continue
            if os.getenv("BRAHMA_NATIVE_DESKTOP") == "1":
                if issue := await _native_issue(path):
                    rejected.append({"filename": path.name, "reason": issue})
                    continue
            prior = known_local.get(str(path.resolve()).casefold())
            # Validation still computes a fresh digest before activation.
            if prior and prior["size_bytes"] == path.stat().st_size and (prior.get("metadata") or {}).get("mtime_ns") == path.stat().st_mtime_ns:
                digest = prior["sha256"]
            else:
                digest = await asyncio.to_thread(_sha256, path)
            model_id = "local-" + digest[:12]
            existing = registered.get(model_id)
            if not existing or existing.get("path") != str(path) or (existing.get("metadata") or {}).get("mtime_ns") != path.stat().st_mtime_ns:
                entry = {"id": model_id, "repo_id": "local-file"}
                _register_model(entry, path, path.stat().st_size, digest, True, {
                    "source": "local", "mtime_ns": path.stat().st_mtime_ns, "validation": "GGUF magic and local SHA-256 calculated",
                    "official_checksum_verified": False, "origin_trusted": False,
                })
            discovered.append({
                "model_id": model_id, "filename": path.name,
                "path": str(path), "size_bytes": path.stat().st_size,
                "sha256": digest, "official_checksum_verified": False,
            })
        except OSError as exc:
            rejected.append({"filename": path.name, "reason": str(exc)})
    return {"discovered": discovered, "rejected": rejected, "directory": str(MODEL_DIR)}

@router.get("/models")
async def get_registered_models() -> dict[str, Any]:
    return {"models": list(_registry_rows().values()), "directory": str(MODEL_DIR)}

@router.post("/downloads")
async def start_download(request: DownloadRequest) -> dict[str, Any]:
    _hydrate_jobs()
    entry = next((m for m in CATALOG if m["id"] == request.model_id), None)
    if not entry:
        raise HTTPException(status_code=404, detail="Unknown catalog model")
    destination = _model_path(request.model_id)
    if destination.exists():
        raise HTTPException(status_code=409, detail="A file already exists at this model path; validate or remove it before downloading again.")
    async with DOWNLOAD_LOCK:
        existing = next((job for job in DOWNLOADS.values() if job["model_id"] == request.model_id and job["status"] in {"queued", "downloading"}), None)
        if existing:
            return existing
        job_id = str(uuid.uuid4())
        job = {
            "id": job_id, "model_id": request.model_id, "name": entry["name"],
            "status": "queued", "progress": 0, "bytes_downloaded": 0,
            "total_bytes": None, "error": None, "created_at": time.time(),
        }
        DOWNLOADS[job_id] = job
        _persist_job(job)
        DOWNLOAD_TASKS[job_id] = asyncio.create_task(_download_job(job_id, entry, destination))
    return job

async def _download_job(job_id: str, entry: dict[str, Any], destination: Path) -> None:
    job = DOWNLOADS[job_id]
    partial = destination.with_suffix(destination.suffix + ".part")
    try:
        metadata = await _hf_file_metadata(entry)
        total = metadata["size_bytes"]
        if entry.get("preview") and total != entry["file_bytes"]:
            raise ValueError("The upstream preview file has changed size.")
        free = shutil.disk_usage(destination.parent).free
        remaining = total - (partial.stat().st_size if partial.exists() and partial.stat().st_size <= total else 0)
        if free < remaining + 512 * 1024 * 1024:
            raise RuntimeError(f"Not enough free disk space. Need approximately {round((remaining + 512 * 1024 * 1024) / (1024 ** 3), 2)} GB including temporary space.")
        job.update(status="downloading", total_bytes=total, expected_sha256=metadata["sha256"])
        _persist_job(job)
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > total:
            partial.unlink(missing_ok=True)
            offset = 0
        timeout = httpx.Timeout(connect=30, read=90, write=30, pool=30)
        if offset < total:
            last_error: Exception | None = None
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
                for attempt in range(3):
                    offset = partial.stat().st_size if partial.exists() else 0
                    headers = {"Range": f"bytes={offset}-"} if offset else {}
                    try:
                        async with client.stream("GET", metadata["download_url"], headers=headers) as response:
                            response.raise_for_status()
                            if offset and response.status_code == 200:
                                # The host ignored Range; safely restart from byte zero using this full response.
                                partial.unlink(missing_ok=True)
                                offset = 0
                            elif offset and response.status_code != 206:
                                raise RuntimeError("The server returned an unexpected response for a resumed download.")
                            mode = "ab" if offset else "wb"
                            last_persisted = offset
                            with partial.open(mode) as stream:
                                async for chunk in response.aiter_bytes(1024 * 1024):
                                    stream.write(chunk)
                                    job["bytes_downloaded"] = stream.tell()
                                    job["progress"] = min(99, int(stream.tell() * 100 / total)) if total else 0
                                    if stream.tell() - last_persisted >= 8 * 1024 * 1024:
                                        _persist_job(job)
                                        last_persisted = stream.tell()
                        last_error = None
                        break
                    except (httpx.HTTPError, OSError, RuntimeError) as exc:
                        last_error = exc
                        if attempt == 2:
                            raise
                        await asyncio.sleep(2 ** attempt)
            if last_error is not None:
                raise last_error
        else:
            job["bytes_downloaded"] = total
            job["progress"] = 99
        if partial.stat().st_size != total:
            raise RuntimeError(f"Downloaded byte count mismatch: expected {total}, received {partial.stat().st_size}.")
        actual_sha = await asyncio.to_thread(_sha256, partial)
        expected_sha = entry.get("digest") or metadata.get("sha256")
        if expected_sha and actual_sha.lower() != expected_sha.lower():
            raise RuntimeError("SHA-256 mismatch; the incomplete file was retained for diagnosis and will not be registered.")
        with partial.open("rb") as stream:
            if entry.get("preview") != "diffusion" and stream.read(4) != GGUF_MAGIC:
                raise RuntimeError("File does not have GGUF magic bytes; refusing to register it.")
        partial.replace(destination)
        metadata = {
            **metadata,
            "official_checksum_verified": bool(expected_sha),
            "local_sha256": actual_sha,
            "local_gguf_header_verified": entry.get("preview") != "diffusion",
        }
        # Missing upstream SHA-256 is not a failed local validation: byte count,
        # GGUF magic, and any available official checksum have already passed.
        _register_model(entry, destination, total, actual_sha, True, metadata)
        job.update(status="completed", progress=100, bytes_downloaded=total, sha256=actual_sha, official_checksum_verified=bool(expected_sha), path=str(destination), error=None)
        _persist_job(job)
    except Exception as exc:
        job.update(status="failed", error=str(exc), progress=min(job.get("progress", 0), 99))
        _persist_job(job)
    finally:
        DOWNLOAD_TASKS.pop(job_id, None)

def _register_model(entry: dict[str, Any], path: Path, size: int, sha: str, verified: bool, metadata: dict[str, Any]) -> dict[str, Any]:
    _registry_init()
    with sqlite3.connect(REGISTRY_DB, timeout=10) as db:
        db.execute("""INSERT INTO installer_models
            (model_id, repo_id, filename, path, size_bytes, sha256, verified, added_at, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(model_id) DO UPDATE SET repo_id=excluded.repo_id,
            filename=excluded.filename, path=excluded.path, size_bytes=excluded.size_bytes,
            sha256=excluded.sha256, verified=excluded.verified, added_at=excluded.added_at,
            metadata_json=excluded.metadata_json""",
            (entry["id"], entry["repo_id"], path.name, str(path), size, sha, int(verified), time.time(), json.dumps(metadata)))
    return {"model_id": entry["id"], "path": str(path), "size_bytes": size, "sha256": sha, "verified": verified}

@router.get("/downloads")
async def list_downloads() -> dict[str, Any]:
    _hydrate_jobs()
    return {"jobs": list(DOWNLOADS.values())}

@router.get("/downloads/{job_id}")
async def get_download(job_id: str) -> dict[str, Any]:
    _hydrate_jobs()
    job = DOWNLOADS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Download job not found in this backend session")
    return job

@router.post("/downloads/{job_id}/cancel")
async def cancel_download(job_id: str) -> dict[str, Any]:
    _hydrate_jobs()
    job = DOWNLOADS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Download job not found")
    task = DOWNLOAD_TASKS.get(job_id)
    if not task or task.done():
        raise HTTPException(status_code=409, detail="Download is not active")
    task.cancel()
    job.update(status="cancelled", error="Cancelled by user")
    _persist_job(job)
    return job


@router.post("/downloads/{job_id}/retry")
async def retry_download(job_id: str) -> dict[str, Any]:
    _hydrate_jobs()
    old = DOWNLOADS.get(job_id)
    if not old:
        raise HTTPException(status_code=404, detail="Download job not found")
    if old["status"] not in {"failed", "cancelled"}:
        raise HTTPException(status_code=409, detail="Only failed or cancelled downloads can be retried")
    entry = next((m for m in CATALOG if m["id"] == old["model_id"]), None)
    if not entry:
        raise HTTPException(status_code=404, detail="Model is no longer in the catalog")
    new_id = str(uuid.uuid4())
    DOWNLOADS[new_id] = {**old, "id": new_id, "status": "queued", "progress": 0, "error": None, "created_at": time.time()}
    _persist_job(DOWNLOADS[new_id])
    DOWNLOAD_TASKS[new_id] = asyncio.create_task(_download_job(new_id, entry, _model_path(entry["id"])))
    return DOWNLOADS[new_id]

@router.post("/validate/{model_id}")
async def validate_model(model_id: str) -> dict[str, Any]:
    entry = next((m for m in CATALOG if m["id"] == model_id), None)
    registered = _registry_rows().get(model_id)
    if entry:
        path = _model_path(model_id)
    elif registered and (registered.get("metadata") or {}).get("source") == "local":
        # The local scanner may register a model path discovered from an
        # existing llama-server process, outside Brahma Desk's managed folder.
        path = Path(registered["path"]).expanduser().resolve()
    else:
        raise HTTPException(status_code=404, detail="Model is not in the catalog or local registry")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Model file is not installed")
    size = path.stat().st_size
    if size < 1024 * 1024:
        raise HTTPException(status_code=422, detail="Model file is unexpectedly small")
    with path.open("rb") as stream:
        magic = stream.read(4)
    if magic != GGUF_MAGIC:
        raise HTTPException(status_code=422, detail="Invalid GGUF header")
    if os.getenv("BRAHMA_NATIVE_DESKTOP") == "1":
        if issue := await _native_issue(path):
            raise HTTPException(status_code=422, detail=issue)
    sha = await asyncio.to_thread(_sha256, path)
    if entry:
        metadata = await _hf_file_metadata(entry)
        expected = metadata.get("sha256")
        if expected and sha.lower() != expected.lower():
            raise HTTPException(status_code=422, detail="SHA-256 mismatch")
        verified = True
        metadata = {
            **metadata,
            "official_checksum_verified": bool(expected),
            "local_sha256": sha,
            "local_gguf_header_verified": True,
        }
        registry_entry = entry
    else:
        metadata = {
            "source": "local", "mtime_ns": path.stat().st_mtime_ns, "validation": "GGUF magic and local SHA-256 calculated",
            "local_sha256": sha, "local_gguf_header_verified": True,
            "official_checksum_verified": False, "origin_trusted": False,
        }
        # Local SHA-256 identifies the file but does not authenticate its
        # publisher; GGUF/size validation is sufficient for local activation.
        verified = True
        registry_entry = {"id": model_id, "repo_id": "local-file"}
    result = _register_model(registry_entry, path, size, sha, verified, metadata)
    return {
        "status": "valid", **result, "format": "GGUF",
        "checksum_checked": bool(entry and metadata.get("sha256")),
        "official_checksum_verified": bool(entry and metadata.get("sha256")),
    }

@router.get("/placement-options")
async def get_placement_options() -> dict[str, Any]:
    return {"options": PLACEMENT_OPTIONS, "ssd_cache_dir": str(SSD_CACHE_DIR)}


@router.post("/configure")
async def configure_inference(request: ConfigureRequest) -> dict[str, Any]:
    config = build_configuration(request)
    save_configuration(config)
    return {"status": "configured", "config": config}


def build_configuration(request: ConfigureRequest) -> dict[str, Any]:
    entry = next((m for m in CATALOG if m["id"] == request.model_id), None)
    if entry and entry.get("preview"):
        raise HTTPException(409, "Select CPU previews in Chat instead of changing server placement.")
    registered = _registry_rows().get(request.model_id)
    if not registered:
        raise HTTPException(status_code=409, detail="Download and validate the model before configuring it")
    if not entry:
        metadata = registered.get("metadata") or {}
        if metadata.get("source") != "local":
            raise HTTPException(status_code=404, detail="Unknown model configuration")
        size_gb = registered["size_bytes"] / (1024 ** 3)
        entry = {
            "id": request.model_id, "file_bytes": registered["size_bytes"],
            "minimum_vram_gb": 4, "recommended_vram_gb": max(6, size_gb + 2),
        }
    hardware = _hardware_snapshot()
    ram = hardware.get("ram_gb") or 0
    vram = max((g.get("vram_gb_reported") or 0 for g in hardware.get("gpus", [])), default=0)
    if request.mode == "gpu" and vram < entry["minimum_vram_gb"]:
        raise HTTPException(status_code=422, detail="Reported VRAM is below this model's conservative GPU target")
    mode = request.mode
    if mode == "auto":
        mode = "gpu" if vram >= entry["recommended_vram_gb"] else "cpu+ram+ssd+gpu"
    context = request.context_size
    if ram and ram < 12:
        context = min(context, 4096)
    if ram and ram < 8 and context > 2048:
        context = 2048
    SSD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    gpu_layers = 999 if mode == "gpu" else (
        20 if mode in {"hybrid", "cpu+gpu", "cpu+ram+gpu", "cpu+ram+ssd+gpu"} else 0
    )
    config = {
        "model_id": request.model_id,
        "model_path": registered["path"],
        "mode": mode, "requested_mode": request.mode,
        "context_size": context,
        "threads": max(1, min((hardware.get("cpu", {}).get("logical_cores") or os.cpu_count() or 4) - 1, 16)),
        "gpu_layers": gpu_layers,
        "ssd_cache_dir": str(SSD_CACHE_DIR),
        "staging_mb": request.staging_mb,
        "cache_mb": request.cache_mb,
        "stream_cuda": request.stream_cuda and mode == "cpu+ram+ssd+gpu",
        "estimated_weight_gb": round(entry["file_bytes"] / 1024**3, 2),
        "warning": "The selected settings will be tested by launching BhramaEngine and generating a short response.",
    }
    return config


def save_configuration(config: dict[str, Any]) -> None:
    _registry_init()
    with sqlite3.connect(REGISTRY_DB, timeout=10) as db:
        db.execute("INSERT INTO installer_settings(key,value_json,updated_at) VALUES('inference',?,?) ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json,updated_at=excluded.updated_at", (json.dumps(config), time.time()))
@router.get("/configuration")
async def get_inference_configuration() -> dict[str, Any]:
    _registry_init()
    with sqlite3.connect(REGISTRY_DB, timeout=10) as db:
        row = db.execute("SELECT value_json FROM installer_settings WHERE key='inference'").fetchone()
    return {"config": json.loads(row[0]) if row else None}

async def _run_engine_v1_smoke_test(model_id: str) -> dict[str, Any]:
    """Run the opt-in Engine v1 probe without changing the production chat runtime."""
    registered = _registry_rows().get(model_id)
    if not registered or not registered.get("verified"):
        raise HTTPException(status_code=409, detail="Model must be registered and verified before Engine v1 testing")
    config_result = await get_inference_configuration()
    config = config_result.get("config")
    if not isinstance(config, dict) or config.get("model_id") != model_id:
        raise HTTPException(status_code=409, detail="Configure this model before Engine v1 testing")

    executable = os.getenv("BRAHMA_PACKAGED_LLAMA_SERVER_EXE") or os.getenv("BRAHMA_LLAMA_SERVER_EXE")
    if not executable:
        _registry_init()
        with sqlite3.connect(REGISTRY_DB, timeout=10) as db:
            row = db.execute("SELECT value_json FROM installer_settings WHERE key='runtime_executable'").fetchone()
        if row:
            try:
                executable = json.loads(row[0]).get("path")
            except (TypeError, ValueError, AttributeError):
                executable = None
    if not executable or not Path(executable).is_file():
        raise HTTPException(
            status_code=409,
            detail="BhramaEngine.exe could not be found. Check your runtime installation.",
        )

    try:
        from .engine.runtime_probe import probe_runtime
    except ImportError:
        from app.engine.runtime_probe import probe_runtime
    result = await probe_runtime(
        Path(executable),
        Path(registered["path"]),
        mode=str(config.get("mode", "auto")),
        context_size=int(config.get("context_size", 4096)),
        startup_timeout=float(os.getenv("BRAHMA_ENGINE_STARTUP_TIMEOUT", "180")),
    )
    if result.get("status") != "passed":
        error = result.get("error") or {"message": "Engine v1 runtime smoke test failed"}
        raise HTTPException(status_code=502, detail=error)
    return {
        "status": "activated",
        "model_id": model_id,
        "model_path": registered["path"],
        "runtime": result.get("backend", "bhrama-engine" if Path(executable).name.lower() == "bhramaengine.exe" else "local"),
        "generation_test": result.get("generation_test", "failed"),
        "sample_output": result.get("sample_output", ""),
        "resource_plan": result.get("resource_plan", {}),
        "engine_v1": True,
    }


async def _run_runtime_smoke_test(model_id: str) -> dict[str, Any]:
    """Select the legacy runtime by default; opt in to the isolated Engine v1 probe.

    BRAHMA_ENGINE_V1_SMOKE_TEST=1 runs a temporary EngineSupervisor-owned server
    for installer readiness testing. It never replaces the app's active chat
    runtime, and it stops only the process created by that probe. Leave the flag
    unset to preserve the existing production activation path.
    """
    if os.getenv("BRAHMA_ENGINE_V1_SMOKE_TEST", "").strip().casefold() in {"1", "true", "yes", "on"}:
        return await _run_engine_v1_smoke_test(model_id)
    if __package__:
        from . import main as runtime_service
    else:
        import main as runtime_service
    return await runtime_service.activate_installer_model(model_id)


@router.post("/test/{model_id}")
async def test_model_readiness(model_id: str) -> dict[str, Any]:
    registered = _registry_rows().get(model_id)
    if not registered:
        raise HTTPException(status_code=404, detail="Model is not registered")
    config = await get_inference_configuration()
    chosen = config.get("config")
    if not chosen or chosen.get("model_id") != model_id:
        raise HTTPException(status_code=409, detail="Configure this model before testing readiness")
    path = Path(registered["path"])
    if not path.is_file() or path.stat().st_size != registered["size_bytes"]:
        raise HTTPException(status_code=422, detail="Model file changed since validation")

    # Do not report readiness from file checks alone. Exercise the configured
    # runtime and require a non-empty generated response before returning success.
    activation = await _run_runtime_smoke_test(model_id)
    return {
        "status": "ready",
        "model_id": model_id,
        "file_validation": "passed",
        "configuration_validation": "passed",
        "runtime_inference_test": activation.get("generation_test", "failed"),
        "runtime": activation.get("runtime", "unknown"),
        "sample_output": activation.get("sample_output", ""),
        "message": "Model generated a non-empty response successfully.",
    }

@router.get("/status")
async def installer_status() -> dict[str, Any]:
    return {
        "api_version": 1,
        "implemented_services": ["hardware_scan", "catalog_compatibility", "resumable_downloads", "gguf_validation", "sqlite_registry", "inference_configuration"],
        "model_directory": str(MODEL_DIR),
        "registered_model_count": len(_registry_rows()),
        "note": "Download job progress is held in memory for this backend session; partial files are retained to support HTTP Range resume.",
    }

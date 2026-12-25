"""One-shot local Stable Diffusion. Never invoke a shell or accept paths from chat."""
import asyncio
import secrets
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

if __package__:
    from . import native_preview
else:
    import native_preview

_guard = threading.Lock()


def runtime():
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parents[1] / "diffusion" / "sd-cli.exe"
    return Path(__file__).resolve().parents[2] / "desktop" / "build" / "sd111" / "sd-cli.exe"


async def render(root, prompt):
    if not prompt.strip() or len(prompt) > 1500 or "\0" in prompt:
        raise ValueError("Enter an image description of up to 1,500 characters.")
    exe = runtime()
    if not exe.is_file():
        raise ValueError("Local image runtime missing. Reinstall Brahma Desk.")
    if not _guard.acquire(False):
        raise ValueError("An image is already being generated.")
    try:
        model = await asyncio.to_thread(native_preview.checked, root, "diffusion")
        with tempfile.TemporaryDirectory(dir=root) as work:
            target = Path(work)/"image.png"
            args = [str(exe), "-m", str(model.resolve()), "-p", "photograph, " + prompt.strip(),
                    "-n", "illustration, cartoon, painting, watermark, text, blurry",
                    "-W", "512", "-H", "512", "-t", "6", "--steps", "16",
                    "-s", str(secrets.randbelow(2**31-1)), "-o", str(target.resolve())]
            proc = await asyncio.create_subprocess_exec(
                *args, cwd=exe.parent, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                code = await asyncio.wait_for(proc.wait(), timeout=900)
            except asyncio.TimeoutError:
                raise ValueError("Image generation timed out. Free some memory and try again.")
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
            if code or not target.is_file() or target.stat().st_size > 5_000_000:
                raise ValueError("Stable Diffusion failed. Check available RAM and the installed image model.")
            data = target.read_bytes()
            if not data.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("Invalid output from the image runtime.")
            return data
    finally:
        _guard.release()

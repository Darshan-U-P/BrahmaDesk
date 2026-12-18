"""Pinned native CPU previews. The client supplies an ID, never an executable or model path."""
import asyncio
import base64
import codecs
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import threading

SPECS = [
    ("gemma2", "Gemma 2 2B IT", 2, "Q4_K_M", "bartowski/gemma-2-2b-it-GGUF", "gemma-2-2b-it-Q4_K_M.gguf", 1708582752, "e0aee85060f168f0f2d8473d7ea41ce2f3230c1bc1374847505ea599288a7787"),
    ("gemma3", "Gemma 3 270M IT", .27, "Q8_0", "ggml-org/gemma-3-270m-it-GGUF", "gemma-3-270m-it-Q8_0.gguf", 291545600, "0ef57d2c838458a1952664260dcba38e5bdda37494f3af732f06e4add24068e3"),
    ("llama2", "Llama 2 7B Chat", 7, "Q2_K", "TheBloke/Llama-2-7B-Chat-GGUF", "llama-2-7b-chat.Q2_K.gguf", 2825940672, "c0dd304d761e8e05d082cc2902d7624a7f87858fdfaa4ef098330ffe767ff0d3"),
    ("llama3", "Llama 3.2 1B Instruct", 1, "Q4_K_M", "bartowski/Llama-3.2-1B-Instruct-GGUF", "Llama-3.2-1B-Instruct-Q4_K_M.gguf", 807694464, "6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83"),
    ("mamba", "Mamba 130M", .13, "Q8_0", "Felladrin/gguf-mamba-130m-hf", "mamba-130m-hf.Q8_0.gguf", 155395936, "83b1700b3a89af61c2b903545cebd71b0107c4cd36c1efc6a2415663aeb32a97"),
    ("phi4", "Phi-4 Mini Instruct", 3.8, "Q4_K_M", "bartowski/microsoft_Phi-4-mini-instruct-GGUF", "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf", 2491874688, "01999f17c39cc3074afae5e9c539bc82d45f2dd7faa3917c66cbef76fce8c0c2"),
    ("phi3", "Phi-3.5 Mini Instruct", 3.8, "Q4_K_M", "bartowski/Phi-3.5-mini-instruct-GGUF", "Phi-3.5-mini-instruct-Q4_K_M.gguf", 2393232672, "e4165e3a71af97f1b4820da61079826d8752a2088e313af0c7d346796c38eff5"),
    ("mistral", "Mistral 7B Instruct", 7, "Q2_K", "bartowski/Mistral-7B-Instruct-v0.3-GGUF", "Mistral-7B-Instruct-v0.3-Q2_K.gguf", 2722877664, "6696020e424ccf3bc4ab6ac2bc639220f3d09ad6a225d5c3e16033a1ff9a4885"),
    ("vision", "SmolVLM 256M Instruct", .256, "Q8_0", "ggml-org/SmolVLM-256M-Instruct-GGUF", "SmolVLM-256M-Instruct-Q8_0.gguf", 175054528, "2a31195d3769c0b0fd0a4906201666108834848db768af11de1d2cef7cd35e65"),
    ("projector", "SmolVLM vision projector", 0, "F16", "ggml-org/SmolVLM-256M-Instruct-GGUF", "mmproj-SmolVLM-256M-Instruct-f16.gguf", 190031616, "0802360aca1748f112ea510b8ff277c65b1361c8ef30ed89b83c9c7a60d08e96"),
]
SPECS.append(("diffusion", "Stable Diffusion 1.5", 0, "FP16", "Comfy-Org/stable-diffusion-v1-5-archive",
              "v1-5-pruned-emaonly-fp16.safetensors", 2132696762, "e9476a13728cd75d8279f6ec8bad753a66a1957ca375a1464dc63b37db6e3916"))
CATALOG = {
    key: dict(id="preview-"+key, name=name, parameters_b=params, quantization=quant, repo_id=repo,
              filename=file, file_bytes=size, digest=digest, family=name.split()[0],
              preview=key, license="See model repository", context_default=2048,
              minimum_ram_gb=4, recommended_ram_gb=8, minimum_vram_gb=0, recommended_vram_gb=0,
              purpose={"diffusion":"Create image · local text to photo", "vision":"Image questions · requires projector", "projector":"Companion weights for SmolVLM",
                       "mamba":"Text completion · CPU preview"}.get(key, "Text · CPU preview"))
    for key, name, params, quant, repo, file, size, digest in SPECS
}
_verified = {}
_guard = threading.Lock()


def checked(root, key):
    if key not in CATALOG:
        raise ValueError("Unknown CPU preview")
    entry = CATALOG[key]
    path = root / entry["filename"]
    if not path.is_file() or path.is_symlink() or path.stat().st_size != entry["file_bytes"]:
        raise ValueError("Install the matching " + entry["name"] + " file in Model Setup.")
    stamp = (path, path.stat().st_mtime_ns, path.stat().st_ino)
    if _verified.get(key) != stamp:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != entry["digest"]:
                raise ValueError(entry["name"] + " failed the model checksum check.")
        _verified[key] = stamp
    return path


async def generate(root, exe, key, prompt, image, tokens):
    if key not in CATALOG or key in {"projector","diffusion"} or bool(image) != (key == "vision"):
        raise ValueError("Use SmolVLM with a photo, or select a text model for text only.")
    if not _guard.acquire(False):
        raise ValueError("Another CPU preview is running.")
    photo = None
    proc = None
    try:
        path = await asyncio.to_thread(checked, root, key)
        args = [str(exe), "--experimental-cpu", "-m", str(path), "--prompt-stdin",
                "-n", str(min(tokens, 256) if tokens > 0 else 256)]
        if image:
            projector = await asyncio.to_thread(checked, root, "projector")
            raw = base64.b64decode(image, validate=True)
            if len(raw) > 5000000 or not raw.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"BM")):
                raise ValueError("Choose a PNG, JPEG or BMP up to 5 MB.")
            with tempfile.NamedTemporaryFile(dir=root, suffix=".img", delete=False) as f:
                photo = Path(f.name)
                f.write(raw)
            args += ["--mmproj", str(projector), "--image", str(photo)]
        proc = await asyncio.create_subprocess_exec(
            *args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        proc.stdin.write(prompt.encode("utf8"))
        await proc.stdin.drain()
        proc.stdin.close()
        decoder = codecs.getincrementaldecoder("utf8")("replace")
        while chunk := await asyncio.wait_for(proc.stdout.read(1024), timeout=300):
            yield decoder.decode(chunk)
        yield decoder.decode(b"", final=True)
        if await proc.wait():
            raise ValueError((await proc.stderr.read()).decode("utf8", "replace")[-350:])
    finally:
        try:
            if proc and proc.returncode is None:
                proc.kill()
                await proc.wait()
            if photo:
                photo.unlink(missing_ok=True)
        finally:
            _guard.release()

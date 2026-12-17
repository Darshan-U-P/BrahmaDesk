"""Offline regression probes for native GGUF execution policy."""
from pathlib import Path
import os
import struct
import subprocess
import tempfile

exe = Path(os.environ.get("EXE", "build/phase14_cuda/Release/BhramaEngine.exe")).resolve()


def string(text):
    return struct.pack("<Q", len(text)) + text.encode()


with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "probe.gguf"
    for arch in ["gemma2", "gemma3", "qwen3moe", "mixtral", "llama", "gpt-oss", "deepseek2", "unknown_model", "qwen3"]:
        metadata = string("general.architecture") + struct.pack("<I", 8) + string(arch)
        tensor = string("probe") + struct.pack("<IQIQ", 1, 1, 0, 0)
        data = b"GGUF" + struct.pack("<IQQ", 3, 1, 1) + metadata + tensor
        path.write_bytes(data + bytes((-len(data)) % 32 + 4))
        status = "NativePartial" if arch == "qwen3" else "Unsupported"
        for args in [[], ["-p", "hello"]]:
            p = subprocess.run([exe, "-m", path, *args], capture_output=True, text=True, timeout=10)
            assert p.returncode and arch in p.stderr and status in p.stderr, p.stderr
            assert "External runtime delegation is disabled" in p.stderr, p.stderr
        print(arch, status)
    for args in [["--runtime", "native"], ["--task", "embed"]]:
        p = subprocess.run([exe, *args], capture_output=True, text=True, timeout=10)
        assert p.returncode == 2 and args[0] in p.stderr, p.stderr

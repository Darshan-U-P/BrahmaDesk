"""Native GGUF rejection checks with small synthetic headers."""
from pathlib import Path
import os
import struct
import subprocess
import tempfile

exe = Path(os.environ.get("EXE", Path(__file__).resolve().parents[1] / "build/phase14_cuda/Release/BhramaEngine.exe"))


def string(s):
    return struct.pack("<Q", len(s)) + s.encode()


def check(path, arch, width, kind, reason):
    meta = string("general.architecture")+struct.pack("<I",8)+string(arch)
    info = string("sample")+struct.pack("<IQIQ", 1, width, kind, 0)
    data = b"GGUF"+struct.pack("<IQQ",3,1,1)+meta+info
    path.write_bytes(data + bytes((-len(data))%32) + bytes(4))
    p = subprocess.run([exe, "-m", path, "-p", "hello"],
                       text=True, capture_output=True, timeout=10)
    assert p.returncode != 0 and reason in p.stderr, p.stderr
    print("OK", reason)


with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)/"bad.gguf"
    check(path,"qwen2moe",1,0,"External runtime delegation is disabled")
    check(path,"qwen2",32,19,"Unsupported native tensor type")
    check(path,"qwen2",0,0,"Invalid tensor dimensions")
    check(path,"qwen2",33,2,"Misaligned quantized row")
    check(path,"qwen2",256,0,"Truncated tensor")


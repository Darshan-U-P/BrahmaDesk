"""Native chat, streaming and shutdown checks."""
import os
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import Request, urlopen

root = Path(__file__).resolve().parents[1]
exe = Path(os.environ.get("EXE", Path(__file__).resolve().parents[1] / "build/phase14_cuda/Release/BhramaEngine.exe"))


def check(path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    address = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen([exe, "-m", path, "--port", str(port), "-c", "512", "-n", "8"],
                            stdout=subprocess.DEVNULL)
    try:
        for _ in range(300):
            if proc.poll() is not None:
                raise RuntimeError(proc.returncode)
            try:
                with urlopen(address+"/health", timeout=1) as r:
                    if r.status==200:
                        break
            except OSError:
                time.sleep(.1)
        else:
            raise RuntimeError("server startup timeout")
        assert json.load(urlopen(address+"/v1/models", timeout=5))["data"]
        for stream in (False, True):
            data = dict(model="local-model", max_tokens=4, stream=stream, temperature=0,
                        messages=[dict(role="user",content="Once upon a time")])
            req = Request(address+"/v1/chat/completions", data=json.dumps(data).encode(),
                          headers={"Content-Type":"application/json"})
            with urlopen(req,timeout=60) as res:
                body=res.read()
                if stream:
                    assert b"[DONE]" in body
                else:
                    assert "content" in json.loads(body)["choices"][0]["message"]
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    for _ in range(40):
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1",port)) != 0:
                print("OK HTTP and shutdown",path,flush=True)
                return
        time.sleep(.1)
    raise RuntimeError("orphan server")


check(Path(sys.argv[1]))

"""Check the primary engine separately from the preview decoder."""
import tempfile, subprocess
from pathlib import Path
exe=Path("build/Release/BhramaEngine.exe")
answers=[]
for mode in ("off","lookahead"):
    with tempfile.TemporaryDirectory(dir="build/kv5") as directory:
        result=subprocess.run([str(exe),"-m","D:/model/Qwen3-30B-A3B-Q4_K_M.gguf",
            "-p","What is two plus two?", "-n","3","--temp","0","-t","6","-c","128",
            "--load-mode","cpu","-ngl","0","--flash-kv","--kv-block-size","4",
            "--flash-kv-dir",str(Path(directory).resolve()),"--kv-prefetch",mode,
            "--kv-prefetch-stats"],capture_output=True,timeout=180)
        Path("build/kv5/main-"+mode+".log").write_bytes(result.stderr)
        result.check_returncode()
        print(mode,result.stdout,flush=True)
        if mode=="lookahead":assert b"lookahead selected=" in result.stderr
        answers.append(result.stdout)
assert answers[0].strip() and answers[0]==answers[1]

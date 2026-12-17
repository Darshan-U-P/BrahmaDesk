"""Sample GPU-wide occupancy during deterministic capacity and spill checks."""
import os
import subprocess
import tempfile
from pathlib import Path
from cpu_thread_sweep.strict_benchmark import DEFAULT_MODEL

with tempfile.TemporaryDirectory() as tmp:
    for context,n in [(512,17),(2048,64),(8192,128)]:
        for resident in [False,True]:
            args = ["build_step8_cuda/Release/BhramaEngine.exe","-m",str(DEFAULT_MODEL),
                    "-c",str(context),"-t","8","--load-mode","auto"]
            if resident:
                args += ["--flash-kv","--flash-kv-dir",tmp]
            gpu = Path(tmp)/"gpu.csv"
            with gpu.open("w") as f:
                sampler = subprocess.Popen(["nvidia-smi","--query-gpu=memory.used",
                                            "--format=csv,noheader,nounits","-lms","100"],stdout=f)
                try:
                    result = subprocess.check_output(args,env=dict(os.environ,BHRAMA_VALIDATE_TOKENS=str(n)),text=True)
                    assert "layers=36 " in result
                    if resident:
                        assert f"direct={36*n} " in result
                finally:
                    sampler.terminate()
                    sampler.wait()
            print(context,n,resident,max(map(float,gpu.read_text().split())),result.split(" H2D=")[0],flush=True)

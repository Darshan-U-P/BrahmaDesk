"""Run from engine root. Requires NumPy and the Step 8 CUDA Release build."""
import os, sys, subprocess, tempfile
from pathlib import Path
from collections import defaultdict
import numpy as np
from cpu_thread_sweep.strict_benchmark import DEFAULT_MODEL

def run(n, ctx, layers, trace=None, flags=()):
    env = dict(os.environ, BHRAMA_VALIDATE_TOKENS=str(n))
    if trace:
        env["BHRAMA_TRACE"] = str(trace)
    else:
        env["BHRAMA_PROFILE"] = "1"
    cmd = ["build_step8_cuda/Release/BhramaEngine.exe", "-m", str(DEFAULT_MODEL), "-t","8",
           "-ngl",str(layers), "-c",str(ctx), "--load-mode","auto" if layers else "cpu", *flags]
    print(ctx, layers, flags, flush=True)
    subprocess.run(cmd,env=env,check=True)

def tensor(f):
    n = int.from_bytes(f.read(4),"little")
    x = np.fromfile(f,"<f4",n).astype(float)
    assert n and len(x)==n and np.isfinite(x).all()
    return x

ops = "norm Q K V ropeQ ropeK attention O residual ffnNorm gate up siluMul down finalResidual".split()
with tempfile.TemporaryDirectory() as tmp:
    a,b = Path(tmp)/"cpu",Path(tmp)/"cuda"
    flags = sys.argv[1:]
    if "--flash-kv" in flags:
        flags += ["--flash-kv-dir",tmp]
    run(64,512,0,a)
    run(64,512,-1,b,flags)
    with a.open("rb") as cpu,b.open("rb") as gpu:
        print("length op maxAbs maxRel meanAbs")
        for length in [1,16,17,64]:
            stats=defaultdict(list)
            for op in ["embedding"]+ops*36+["finalNorm","logits"]:
                x,y=tensor(cpu),tensor(gpu)
                assert x.shape==y.shape
                d=np.abs(x-y)
                stats[op].append([d.max(),(d/np.maximum(abs(x),1e-8)).max(),d.mean()])
            for op,vals in stats.items():
                u,v,w=np.array(vals).T
                print(length,op,u.max(),v.max(),w.mean())
            print("top1",x.argmax(),y.argmax())
            assert np.allclose(x,y,atol=.01,rtol=.001)
        assert not cpu.read(1) and not gpu.read(1)
    if "--flash-kv-vram-mb" in flags:
        sys.exit(0)
    for ctx,n in [(512,17),(2048,64),(8192,128)]:
        run(n,ctx,-1,None,flags)

import os, subprocess, tempfile, json
from pathlib import Path
import numpy as np
from cpu_thread_sweep import strict_benchmark as bench

root=Path("benchmarks/step11_runs/check")
root.mkdir(exist_ok=True,parents=True)
results={}
with tempfile.TemporaryDirectory() as d:
    for mode in ["reference","64","17","on","spill","plain"]:
        args=["build_step8_cuda/Release/BhramaEngine.exe","-m",str(bench.DEFAULT_MODEL),"-c","128","-t","8",
              "--prefill-mode","reference" if mode=="reference" else "auto","--prefill-stats",
              "--prefill-chunk-size","17" if mode=="17" else "64"]
        if mode!="plain":
            args+=["--flash-kv","--flash-kv-dir",d,"--attention-backend","cuda",
                   "--kv-prefetch","on" if mode=="on" else "off","--flash-kv-vram-mb","1" if mode=="spill" else "640",
                   "--flash-kv-ram-mb","1" if mode=="spill" else "256"]
        path=Path(d)/"out.bin"
        with (root/(mode+".log")).open("w") as f:
            subprocess.run(args,env=dict(os.environ,BHRAMA_CHECK_PREFILL=str(path)),stdout=f,stderr=subprocess.STDOUT,check=True)
        data=np.fromfile(path,dtype=np.float32)
        logits=data[:-127*36*2*256].reshape(8,-1)
        assert logits.shape[1]==151936 and np.isfinite(data).all()
        if mode=="reference": ref=data; expected=logits
        err=abs(expected-logits)
        kv=abs(data[logits.size:]-ref[logits.size:])
        results[mode]=dict(max=float(err.max()),mean=float(err.mean()),greedy=int((expected.argmax(1)==logits.argmax(1)).sum()),kvmax=float(kv.max()),kvmean=float(kv.mean()))
        print(mode,results[mode],flush=True)
        (root/"results.json").write_text(json.dumps(results,indent=2))
        if mode!="plain": assert err.max()<1e-4 and results[mode]["greedy"]==8 and kv.max()<1e-4

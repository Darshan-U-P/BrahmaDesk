"""Compare dense CLI first/last flushed token times on both binaries.
Run from the engine root. Exclude samples with coalesced writes from decode rates.
"""
from pathlib import Path
import hashlib, json, os, random, subprocess, tempfile, time, re, sys
import psutil
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'llamacpp_comparison'))
from run import GPU, digest
model=Path('D:/model/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf')
sha=digest(model)
gpu=GPU()
prompt=Path('benchmarks/llamacpp_comparison/prompt_quick.txt').read_text(encoding='utf8')
rng=random.Random(13)
binaries=['build/v13/base.exe','build/phase14_cuda/Release/BhramaEngine.exe']
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--tag',default='dense')
parser.add_argument('--rounds',type=int,default=10)
parser.add_argument('--candidate-only',action='store_true')
args=parser.parse_args()
if args.candidate_only:binaries=binaries[1:]
with Path('benchmarks/v13',args.tag+'.jsonl').open('x',encoding='utf8') as f:
 for i in range(-1,args.rounds):
  for mode in rng.sample(['cpu','gpu'],2):
   for exe in rng.sample(binaries,len(binaries)):
    with tempfile.TemporaryDirectory(dir='build/v13') as folder, tempfile.TemporaryFile() as err:
     cmd=[exe,'-m',str(model),'-p',prompt,'-n','8','-c','256','-t','6','--flash-kv','--ssd-cache-dir',folder,
          '--prefill-mode','auto','--load-mode',mode,'-ngl','99' if mode=='gpu' else '0']
     start=time.perf_counter()
     times=[];pieces=[];peak=0;device={}
     with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=err,env=dict(os.environ,BHRAMA_METRICS='1')) as p:
      proc=psutil.Process(p.pid)
      while data:=os.read(p.stdout.fileno(),4096):
       times.append(time.perf_counter()-start);pieces.append(data)
       if len(times)==1:device=gpu.sample()
       try:peak=max(peak,proc.memory_info().peak_wset)
       except psutil.Error:pass
      p.wait()
     wall=time.perf_counter()-start
     err.seek(0);stderr=err.read().decode(errors='replace')
     metrics=re.search(r'METRICS length=(\d+) prompt=(\d+) prompt_s=([\d.e+-]+)',stderr)
     ok=p.returncode==0 and len(times)==9 and pieces[-1].strip()==b'' and metrics is not None
     record=dict(cmd=cmd,first_token_gpu=device,exe_sha=digest(Path(exe)),model_sha=sha,mode=mode,round=i,exit=p.returncode,wall=wall,
                 stderr=stderr,output=b''.join(pieces).hex(),times=times,peak=peak,
                 prefill=float(metrics[2])/float(metrics[3]) if metrics else None,
                 decode=7/(times[7]-times[0]) if ok else None)
     print(json.dumps(record),file=f,flush=True)
     print(mode,i,exe,record['decode'],flush=True)
     if p.returncode:sys.exit(stderr[-500:])

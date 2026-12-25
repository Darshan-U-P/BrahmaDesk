"""CPU dispatch and scalar parity check using the existing diagnostic target."""
from pathlib import Path
import subprocess,random,json,hashlib,argparse
parser=argparse.ArgumentParser()
parser.add_argument('--tag',default='dispatch')
args=parser.parse_args()
m=Path('D:/model/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf')
exe=Path('build/v13/diag-cpu/Release/BhramaEngineCpuDiagnostics.exe')
def sha(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
model_sha=sha(m)
cases=[(1,True)]+[(n,False) for n in [1,2,4,6,8]]
random.Random(13).shuffle(cases)
with Path('benchmarks/v13',args.tag+'.jsonl').open('x',encoding='utf8') as log:
 for n,scalar in cases:
    cmd=[str(exe),'-m',str(m),'--load-mode','cpu','-ngl','0','-c','256','-t',str(n),'--cpu-kernel-bench',
         '--cpu-bench-repetitions','10','--cpu-bench-iterations','20']
    if scalar:cmd+=['--cpu-force-scalar']
    p=subprocess.run(cmd,capture_output=True,text=True,timeout=60)
    print(json.dumps(dict(threads=n,scalar=scalar,cmd=cmd,exe_sha=sha(exe),model_sha=model_sha,
        exit=p.returncode,stdout=p.stdout,stderr=p.stderr)),file=log,flush=True)
    p.check_returncode()

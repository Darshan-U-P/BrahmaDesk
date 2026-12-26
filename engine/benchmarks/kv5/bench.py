"""Paired exact KV diagnostics. Run from engine root with an unused output name."""
from pathlib import Path
import hashlib,json,random,subprocess,tempfile,time,sys,re
sys.path.insert(0,'benchmarks/llamacpp_comparison')
import run
exe=Path('build/Release/BhramaEngine.exe').resolve()
model=Path('D:/model/Qwen3-30B-A3B-Q4_K_M.gguf')
prompt='Explain how a computer stores and retrieves data in a few clear sentences. Give a specific example.'
cases={'ordinary':None,'flash':(32,0,'off'),'spill':(4,0,'off'),'existing':(4,0,'on'),
       'lookahead':(4,0,'lookahead'),'gpu':(32,32,'lookahead')}
hybrid=len(sys.argv)>2 and sys.argv[2]=='hybrid'
if len(sys.argv)>2 and sys.argv[2]=='tiers':
 hybrid=True
 cases={'tiers_off':(1,4,'off'),'tiers_on':(1,4,'lookahead')}
elif hybrid:
 cases={'cap_off':(32,4,'off'),'cap_on':(32,4,'lookahead')}
rng=random.Random(501)
gpu=run.GPU()
sha=run.digest(exe)
with Path('benchmarks/kv5',sys.argv[1]+'.jsonl').open('x') as dest:
 for rep in range(-1,3):
  for case in rng.sample(list(cases),len(cases)):
   with tempfile.TemporaryDirectory(dir='build/kv5') as kv:
    cmd=[str(exe),'--experimental-cpu','-m',str(model),'-p',prompt,'-n','5','-t','6','--weight-stream-mb','8','--expert-vram-mb','512' if hybrid else '0','--weight-cache-mb','512','--flash-weight','full','--bench-flash']
    if cases[case]:
     ram,device,prefetch=cases[case]
     cmd+=['--flash-kv-dir',str(Path(kv).resolve()),'--kv-ram-mb',str(ram),'--kv-prefetch',prefetch]
     if device:cmd+=['--kv-vram-mb',str(device)]
    r=run.run(cmd,gpu,150,5)
    err=r['stderr']
    ids=re.search(r'greedy_ids(.*)',err)
    ids=list(map(int,ids[1].split())) if ids else []
    stats={}
    for line in err.splitlines():
     if line.startswith(('lookahead ','kv_io ','bench ','weight_bench ','flash ','phases ')):
      stats.update({k:float(v) for k,v in re.findall(r'\b(\w+)=([-+0-9.eE]+)(?=\s|$)',line) if k not in stats})
    if not r['exit_code'] and len(ids)==5 and stats.get('generated')==5:r['issue']=None
    r.update(case=case,rep=rep,cmd=cmd,sha=sha,ids=ids,stats=stats)
    print(json.dumps(r),file=dest,flush=True)
    print(rep,case,r['issue'],ids,stats.get('decode_s'),flush=True)

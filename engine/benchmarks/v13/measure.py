"""Run from engine root. Each output is exclusive. Use --full for 129/64."""
import argparse,sys,json,random,re,statistics as st,time,tempfile,subprocess,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'llamacpp_comparison'))
import run as monitor
import psutil
p=argparse.ArgumentParser()
p.add_argument('tag')
p.add_argument('--exe',default='build/phase14_cuda/Release/BhramaEngine.exe')
p.add_argument('--cases',nargs='+',default=['cpu','2g','max'])
p.add_argument('--rounds',type=int,default=10)
p.add_argument('--full',action='store_true')
p.add_argument('--warmups',type=int,default=1)
a=p.parse_args()
m=monitor.MODEL
sha=monitor.digest(m)
if sha!=monitor.EXPECTED:sys.exit('model mismatch')
prompt=(monitor.HERE/('prompt.txt' if a.full else 'prompt_quick.txt')).read_bytes().decode()
n=64 if a.full else 8
rng=random.Random(1300)
gpu=monitor.GPU()
exe=Path(a.exe).resolve()
with (Path(__file__).parent/(a.tag+'.jsonl')).open('x',encoding='utf8') as log:
 for i in range(-a.warmups,a.rounds):
  for case in rng.sample(a.cases,len(a.cases)):
   mode,_,threads=case.partition('/')
   reference=mode.startswith('ref-')
   mode=mode.removeprefix('ref-')
   budget={'max':3072,'2g':2048,'cpu':0,'auto':2048,'mapped':0,'small':512,'low':1024}[mode]
   with tempfile.TemporaryDirectory(dir='build/v13') as folder:
    cmd=[str(exe),'--experimental-cpu','-m',str(m),'-p',prompt,'-n',str(n),'-t',threads or '6','--weight-stream-mb','8',
         '--weight-cache-mb','128' if mode=='low' else '512','--expert-vram-mb',str(budget),'--flash-weight','full','--bench-flash',
         '--flash-kv-dir',folder,'--kv-ram-mb','512']
    if budget:cmd+=['--kv-vram-mb','256']
    if reference:cmd+=['--reference-prefill']
    if mode in ('auto','mapped'):cmd+=['--placement',mode]
    psutil.cpu_percent(percpu=True)
    start=time.perf_counter()
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE) as proc:
     info=psutil.Process(proc.pid);samples=[];disk=monitor.disk()
     while True:
      try:
       mem=info.memory_info()
       samples.append(dict(t=time.perf_counter()-start,cores=psutil.cpu_percent(percpu=True),rss=mem.peak_wset,
        private=mem.private,read=info.io_counters().read_bytes,threads=[(t.id,t.user_time+t.system_time) for t in info.threads()],
        **gpu.sample()))
      except psutil.Error:pass
      try:out,err=proc.communicate(timeout=.25);break
      except subprocess.TimeoutExpired:pass
    wall=time.perf_counter()-start
    err=err.decode(errors='replace')
    fields={k:float(v) for k,v in re.findall(r'\b(\w+)=([-+0-9.eE]+)(?=\s|$)',err)}
    ids=re.search(r'greedy_ids(.*)',err)
    intervals=re.search(r'interval_ms (.*)',err)
    ids=list(map(int,ids[1].split())) if ids else []
    ints=list(map(float,intervals[1].split())) if intervals else []
    valid=proc.returncode==0 and fields.get('generated')==n and len(ints)==n-1 and len(ids)==n
    row=dict(case=case,round=i,full=a.full,cmd=cmd,model_sha=sha,exe_sha=monitor.digest(exe),exit=proc.returncode,
      valid=valid,wall=wall,fields=fields,ids=ids,intervals=ints,stdout=out.decode(errors='replace'),stderr=err,
      samples=samples,disk_before=disk,disk_after=monitor.disk())
    print(json.dumps(row),file=log,flush=True)
    print(case,i,round(wall,2),valid,fields.get('decode_s'),ids[:4],flush=True)
    if not valid:print(err[-500:],flush=True)

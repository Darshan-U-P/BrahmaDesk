"""Controlled, fresh-process paired benchmark. Run from the engine root."""
import argparse, ctypes as C, hashlib, json, os, platform, random, re, shutil
import statistics as S, subprocess, tempfile, time
from datetime import datetime
from pathlib import Path
import psutil
import threading

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
MODEL=Path(r'D:\model\Qwen_Qwen3-30B-A3B-Q4_K_M.gguf')
B=ROOT/'build/comparison-harness/Release/bhrama_comparison.exe'
L=ROOT/'build/llama-cuda/bin/Release/llama_harness.exe'
EXPECTED='a015794bfb1d69cb03dbb86b185fb2b9b339f757df5f8f9dd9ebdab8f6ed5d32'
CONFIGS={'max_gpu':(3072,42),'gpu_2g':(2048,45),'cpu':(0,-1)}

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def command(args):
    try: return subprocess.check_output(args,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace').strip()
    except Exception as e: return str(e)

class Mem(C.Structure):
    _fields_=[(k,C.c_ulonglong) for k in ('total','free','used')]
class Util(C.Structure):
    _fields_=[('gpu',C.c_uint),('memory',C.c_uint)]
class GPU:
    def __init__(self):
        self.error=None
        self.process_sample_at=0.0
        self.process_memory={}
        try:
            self.n=C.CDLL('nvml.dll'); self.h=C.c_void_p()
            for code in (self.n.nvmlInit_v2(),): 
                if code: raise RuntimeError(code)
            code=self.n.nvmlDeviceGetHandleByIndex_v2(0,C.byref(self.h))
            if code: raise RuntimeError(code)
        except Exception as e: self.error=str(e)
    def sample(self, process_pid=None):
        if self.error: return {}
        m,u,t,w=Mem(),Util(),C.c_uint(),C.c_uint()
        result={}
        for name,fn,args in [('vram_bytes',self.n.nvmlDeviceGetMemoryInfo,(self.h,C.byref(m))),
                             ('util',self.n.nvmlDeviceGetUtilizationRates,(self.h,C.byref(u))),
                             ('temp_c',self.n.nvmlDeviceGetTemperature,(self.h,0,C.byref(t))),
                             ('power_w',self.n.nvmlDeviceGetPowerUsage,(self.h,C.byref(w)))]:
            if fn(*args)==0:
                result[name]={'vram_bytes':m.used,'util':u.gpu,'temp_c':t.value,'power_w':w.value/1000}[name]
        if process_pid is not None and time.perf_counter()-self.process_sample_at>=5.0:
            self.process_sample_at=time.perf_counter()
            self.process_memory={}
            try:
                text=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory',
                    '--format=csv,noheader,nounits'],stderr=subprocess.DEVNULL,text=True,timeout=2.0)
                for line in text.splitlines():
                    cols=[x.strip() for x in line.split(',')]
                    if len(cols)==2 and cols[0].isdigit() and cols[1].isdigit():
                        self.process_memory[int(cols[0])]=int(cols[1])*(1<<20)
            except Exception:
                self.process_memory={}
        result['process_vram_bytes']=self.process_memory.get(process_pid)
        return result

def disk():
    try:
        return {k:dict(read_bytes=v.read_bytes,read_count=v.read_count,read_time=v.read_time)
                for k,v in (psutil.disk_io_counters(perdisk=True) or {}).items()}
    except (OSError,RuntimeError): return {}

def parse_metrics(err):
    out={}
    for line in err.splitlines():
        if line.startswith(('pipeline ','forecast ','io_metrics ','weight ','stream ','kv_memory ')):
            prefix=line.split()[0]
            out[prefix]=dict(re.findall(r'(\w+)=([^\s]+)',line))
    return out

def run(args,gpu,timeout,expected_tokens,hard_deadline=False):
    start=time.perf_counter(); before=disk(); samples=[]; reason=None; heartbeat=start
    with tempfile.TemporaryFile() as so, tempfile.TemporaryFile() as se:
        p=subprocess.Popen(args,stdout=so,stderr=se,cwd=ROOT)
        # Sampling (including nvidia-smi) can block. Enforce the process limit
        # independently, leaving a small margin for Windows process shutdown.
        expired = threading.Event()
        def terminate_overdue():
            if p.poll() is None:
                expired.set()
                p.kill()
        if hard_deadline:
            guard = threading.Timer(max(0, start+timeout-min(1, timeout*.05)-time.perf_counter()), terminate_overdue)
            guard.daemon = True
            guard.start()
        proc=psutil.Process(p.pid)
        while p.poll() is None:
            try:
                mem=proc.memory_info(); cpu=proc.cpu_times(); io=proc.io_counters()
                samples.append(dict(t=time.perf_counter()-start,rss=mem.rss,
                    peak_wset=getattr(mem,'peak_wset',mem.rss),private=getattr(mem,'private',None),
                    cpu_s=cpu.user+cpu.system,process_read_bytes=io.read_bytes,
                    process_threads=proc.num_threads(),process_cpu_percent=proc.cpu_percent(interval=None),
                    system_used=psutil.virtual_memory().used,**gpu.sample(p.pid)))
            except (psutil.NoSuchProcess,psutil.AccessDenied): pass
            if time.perf_counter()-heartbeat>=30:
                heartbeat=time.perf_counter();print(f'  running {heartbeat-start:.0f}s',flush=True)
            if time.perf_counter()-start>timeout:
                reason='timeout';p.kill();break
            try: p.wait(timeout=.25)
            except subprocess.TimeoutExpired: pass
        p.wait(); wall=time.perf_counter()-start; after=disk()
        if hard_deadline:
            guard.cancel()
            guard.join()
            if expired.is_set():
                reason='timeout'
        so.seek(0);se.seek(0)
        stdout=so.read().decode('utf8','replace'); stderr=se.read().decode('utf8','replace')
    data=None
    for line in stdout.splitlines():
        if line.startswith('BENCH_JSON '):
            try: data=json.loads(line[11:])
            except ValueError: reason='invalid JSON'
    if p.returncode: reason=reason or f'exit {p.returncode}'
    if not data: reason=reason or 'missing result'
    elif data['generated']!=expected_tokens: reason=reason or 'early EOS or incomplete output'
    if data:
        try: data['text']=bytes.fromhex(data.get('text_hex','')).decode('utf8','replace')
        except ValueError: reason=reason or 'invalid text encoding'
    return dict(exit_code=p.returncode,issue=reason,wall_s=wall,data=data,stdout=stdout,stderr=stderr,
                engine_metrics=parse_metrics(stderr),samples=samples,disk_before=before,disk_after=after)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--preset',choices=['quick','full'],default='quick')
    ap.add_argument('--pairs',type=int);ap.add_argument('--warmups',type=int)
    ap.add_argument('--resume',type=Path,help='Continue an existing matching results directory')
    ap.add_argument('--configs',nargs='+',choices=CONFIGS,default=list(CONFIGS))
    ap.add_argument('--timeout',type=int,default=3600)
    a=ap.parse_args()
    if a.pairs is None: a.pairs=3 if a.preset=='quick' else 10
    if a.warmups is None: a.warmups=1 if a.preset=='quick' else 2
    tokens=8 if a.preset=='quick' else 64
    prompt=HERE/('prompt_quick.txt' if a.preset=='quick' else 'prompt.txt')
    for p in (MODEL,B,L,prompt):
        if not p.is_file(): raise SystemExit(f'Missing {p}')
    # Reuse a verified checksum only for the same file identity.
    stat=MODEL.stat(); sha=None
    if a.preset=='quick':
        for old in sorted((HERE/'results').glob('*/manifest.json'),reverse=True):
            try:
                m=json.loads(old.read_text(encoding='utf8'))
                if (m.get('model')==str(MODEL) and m.get('model_bytes')==stat.st_size and
                    m.get('model_mtime_ns')==stat.st_mtime_ns and m.get('model_sha256')==EXPECTED):
                    sha=EXPECTED;break
            except (OSError,ValueError): pass
    if sha is None: sha=digest(MODEL)
    if sha!=EXPECTED: raise SystemExit(f'Unexpected checkpoint hash {sha}')
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    dest=a.resume.resolve() if a.resume else HERE/'results'/stamp
    if not a.resume: dest.mkdir(parents=True,exist_ok=False)
    gpu=GPU(); rng=random.Random(14012)
    manifest=dict(created=stamp,model=str(MODEL),model_bytes=MODEL.stat().st_size,model_sha256=sha,
        model_mtime_ns=MODEL.stat().st_mtime_ns,platform=platform.platform(),cpu=platform.processor(),
        logical_cpus=psutil.cpu_count(),ram_bytes=psutil.virtual_memory().total,
        gpu=command(['nvidia-smi','-q']),cuda=command(['nvcc','--version']),
        git_head=command(['git','rev-parse','HEAD']),git_status=command(['git','status','--short']),
        llama_commit='868803eb50d0c014f8c68a6ab94a877e90920416',
        executables={str(p):digest(p) for p in (B,L)},prompt=prompt.read_text(encoding='utf8'),preset=a.preset,
        configs={k:CONFIGS[k] for k in a.configs},pairs=a.pairs,warmups=a.warmups,seed=14012,
        threads=6,context=256,output_tokens=tokens,gpu_monitor_error=gpu.error)
    completed=set()
    if a.resume:
        previous=json.loads((dest/'manifest.json').read_text(encoding='utf8'))
        for key in ('model','model_bytes','model_sha256','model_mtime_ns','executables','prompt',
                    'configs','pairs','warmups','threads','context','output_tokens','seed'):
            if previous.get(key)!=json.loads(json.dumps(manifest.get(key))): raise SystemExit(f'Resume mismatch: {key}')
        for line in (dest/'comparison_raw.jsonl').read_text(encoding='utf8').splitlines():
            row=json.loads(line)
            completed.add((row['config'],row['pair'],row['engine']))
    else:
        (dest/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    print(f'OUTPUT {dest}',flush=True)
    with (dest/'comparison_raw.jsonl').open('a' if a.resume else 'x',encoding='utf8') as log:
        for cfg in a.configs:
            v,cl=CONFIGS[cfg]
            for n in range(-a.warmups,a.pairs):
                order=['bhrama','llama'];rng.shuffle(order)
                for engine in order:
                    if (cfg,n,engine) in completed: continue
                    with tempfile.TemporaryDirectory(prefix='kv_',dir=dest) as kv:
                        argv=([str(B),str(MODEL),str(prompt),str(v),str(tokens),kv] if engine=='bhrama'
                              else [str(L),str(MODEL),str(prompt),str(cl),str(tokens)])
                        print(f'START {cfg} {n} {engine}',flush=True)
                        row=run(argv,gpu,a.timeout,tokens)
                        row.update(config=cfg,pair=n,warmup=n<0,engine=engine,argv=argv)
                        log.write(json.dumps(row,ensure_ascii=True)+'\n');log.flush()
                        print(f'DONE {cfg} {n} {engine} wall={row["wall_s"]:.1f}s issue={row["issue"]}',flush=True)
    subprocess.run([os.sys.executable,str(HERE/'summarize.py'),str(dest)],check=True)
    subprocess.run([os.sys.executable,str(HERE/'write_static.py'),str(dest)],check=True)

if __name__=='__main__': main()


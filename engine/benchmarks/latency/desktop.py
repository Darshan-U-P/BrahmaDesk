"""BrahmaDesk 2K HTTP/SSE profiling. Only synthetic prompts and a private test database."""
import argparse, ctypes as ct, hashlib, json, os, secrets, socket, statistics, subprocess, threading, time
from pathlib import Path
from urllib.request import Request, urlopen
import psutil

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT.parent / "desktop/release/v1.0.18/win-unpacked/resources"
clock = time.perf_counter
PROMPTS = [
    ("hello", "Hello! How are you today?"),
    ("repeat", "Hello! How are you today?"),
    ("code", "Write a Python function to check if a string is a palindrome."),
    ("chat", "Explain why the sky is blue in one sentence."),
    ("question", "What are two benefits of unit tests?"),
    ("medium", "A team has a small laptop with 32 GB of RAM and four GB of GPU memory. They need to run an offline assistant for a school. Compare the tradeoffs of quantization and offloading and propose a short test plan."),
    ("repeat_medium", "A team has a small laptop with 32 GB of RAM and four GB of GPU memory. They need to run an offline assistant for a school. Compare the tradeoffs of quantization and offloading and propose a short test plan."),
    ("math", "Solve 17 times 23 and explain your answer."),
    ("sql", "Write a SQL query to find the five most recent orders in an orders table."),
    ("story", "Tell a short story about a lighthouse keeper."),
    ("list", "List three indoor sports."),
    ("function", "Explain a recursive function."),
    ("long", "Summarize these notes.\n" + "The battery charges during the day and powers the lights at night. " * 130),
]

def gpu():
    try:
        lib = ct.WinDLL("nvml.dll")
        handle = ct.c_void_p()
        if lib.nvmlInit_v2() or lib.nvmlDeviceGetHandleByIndex_v2(0,ct.byref(handle)):
            raise RuntimeError("NVML initialization failed")
    except (OSError, AttributeError, RuntimeError) as exc:
        print(f"WARNING: GPU telemetry unavailable ({type(exc).__name__}); GPU columns will be blank.", flush=True)
        return lambda: (None,None,None)

    def sample():
        util, mem, temp = (ct.c_uint*2)(), (ct.c_ulonglong*3)(), ct.c_uint()
        if lib.nvmlDeviceGetUtilizationRates(handle,util) or lib.nvmlDeviceGetMemoryInfo(handle,mem):
            return (None,None,None)
        if lib.nvmlDeviceGetTemperature(handle,0,ct.byref(temp)):
            return util[0],mem[2],None
        return util[0],mem[2],temp.value
    return sample

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--exe',type=Path,default=PACK/'engine/BhramaEngine.exe')
    ap.add_argument('--model',type=Path,default=Path('D:/model/Qwen3-30B-A3B-Q4_K_M.gguf'))
    ap.add_argument('--cases',default=','.join(k for k,_ in PROMPTS))
    ap.add_argument('--tokens',type=int,default=8)
    ap.add_argument('--repeats',type=int,default=1,
                    help='Repeat the selected prompt sequence in the same warm engine process (1..10)')
    ap.add_argument('--limit',type=float,default=300)
    ap.add_argument('--reuse-expert-buffers', action='store_true')
    ap.add_argument('--counts-only',action='store_true')
    ap.add_argument('--q4-sums',action='store_true')
    ap.add_argument('--profile',action='store_true')
    ap.add_argument('--backend-python',type=Path,help='Run the source backend using this interpreter')
    ap.add_argument('--mode',choices=('off','mapped','blocks','hybrid2','hybrid4','grouped','full'),default='off')
    ap.add_argument('--cancel-check',action='store_true',
                    help='Interrupt a new prompt during prefill, then repeat the first turn')
    ap.add_argument('--layers',type=int,default=20)
    ap.add_argument('--threads',type=int,default=6,
                    help='CPU worker threads (default 6 to match the archived Qwen3-30B-A3B profile)')
    args=ap.parse_args()
    if not 1 <= args.limit <= 3600:
        ap.error('--limit must be between 1 and 3600 seconds')
    if not 1 <= args.repeats <= 10:
        ap.error('--repeats must be between 1 and 10')
    if not 1 <= args.threads <= 16:
        ap.error('--threads must be between 1 and 16')
    # Qwen3 desktop template and summary instruction contribute 43 tokens.
    for size, word in ((256, " day"), (512, " night"), (1024, " light")):
        PROMPTS.append((str(size), "Summarize these notes.\n" + word * (size - 43)))
    PROMPTS.append(("decode128", "Write a numbered list of 100 distinct Python programming tips with examples."))
    case_names=args.cases.split(',')
    unknown=sorted(set(case_names)-dict(PROMPTS).keys())
    if not case_names or unknown:
        ap.error('Unknown or empty --cases selection: '+', '.join(unknown))
    if not args.model.is_file() or not args.exe.is_file():
        ap.error('Both --exe and --model must point to existing files')
    if args.mode != 'off' and args.exe.resolve() == (PACK/'engine/BhramaEngine.exe').resolve():
        ap.error('Specify a locally built development-branch engine executable for experimental modes')
    sample_gpu=gpu()
    run=ROOT/'build/latency'/args.name
    run.mkdir(parents=True,exist_ok=False)
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        port=s.getsockname()[1]
    url=f'http://127.0.0.1:{port}/api/'
    token=secrets.token_hex(32)
    env=dict(os.environ,BRAHMA_DATA_DIR=str(run),BRAHMA_MODEL_DIR=str(args.model.resolve().parent),
             BRAHMA_PACKAGED_LLAMA_SERVER_EXE=str(args.exe.resolve()),BRAHMA_NATIVE_DESKTOP='1',
             BRAHMA_ENGINE_V1_ENABLED='1',BRAHMA_BACKEND_PORT=str(port),BRAHMA_SHUTDOWN_TOKEN=token,
             LLAMA_MODEL_PATH=str(args.model.resolve()),LLAMA_THREADS=str(args.threads),LLAMA_CONTEXT_SIZE='2048',
             LLAMA_LOAD_MODE='cpu+ram+ssd+gpu',LLAMA_GPU_LAYERS=str(args.layers))
    if args.profile:
        env.update(BHRAMA_LATENCY_LOG=str(run/'engine.jsonl'),
                   BRAHMA_LATENCY_LOG=str(run/'backend.jsonl'),
                   BHRAMA_ENGINE_LOG=str(run/'engine-server.log'),
                   BHRAMA_METRICS='1',BHRAMA_MOE_STATS='1',BHRAMA_PROFILE='1')
    if args.counts_only:
        env.pop("BHRAMA_PROFILE", None)
    env["BHRAMA_REUSE_EXPERT_BUFFERS"] = "1" if args.reuse_expert_buffers else "0"
    env["BHRAMA_DECODE_Q4_SUMS"] = "1" if args.q4_sums else "0"
    # Keep transport reuse identical in the baseline and experimental modes.
    # BHRAMA_DESKTOP_LATENCY controls engine experiments only.
    env['BHRAMA_HTTP_REUSE']='1'
    env['BHRAMA_DESKTOP_LATENCY']=args.mode
    t0=clock()
    log=(run/'service.log').open('wb')
    command=([args.backend_python, ROOT.parent/'backend/run_backend.py'] if args.backend_python
             else [PACK/'backend/brahma-backend.exe'])
    proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,
                          creationflags=subprocess.CREATE_NO_WINDOW)
    owner=psutil.Process(proc.pid)
    engine=None
    done=threading.Event()
    samples=[]
    def monitor():
        psutil.cpu_percent()
        while not done.wait(.25):
            try:
                cpu=engine.cpu_percent()/psutil.cpu_count() if engine else None
                rss=engine.memory_info().rss if engine else None
                samples.append((clock(),psutil.cpu_percent(),cpu,rss,psutil.virtual_memory().used,*sample_gpu()))
            except psutil.Error:
                pass
    worker=threading.Thread(target=monitor,daemon=True)
    worker.start()
    def stop():
        try:
            for child in reversed(owner.children(recursive=True)):
                try: child.kill()
                except psutil.Error: pass
            owner.kill()
        except psutil.Error: pass
    try:
        while clock()-t0 < args.limit:
            if proc.poll()!=None: raise RuntimeError('Backend failed')
            if engine is None:
                for p in owner.children(recursive=True):
                    if p.name().lower()=='bhramaengine.exe' and '--port' in p.cmdline():
                        engine=p
                        spawn=clock()
                        print('Engine spawned',round(spawn-t0,3),p.pid,p.cmdline()[3:],flush=True)
                        break
            try:
                h=json.load(urlopen(url+'health',timeout=.4))
                if h.get('startup_error'): raise RuntimeError(h['startup_error'])
                if h.get('engine_state')=='ready' and engine: break
            except (OSError, ValueError): pass
            time.sleep(.1)
        else: raise TimeoutError('Startup exceeded limit')
        ready=clock()
        print('Ready',round(ready-t0,3),h,flush=True)
        (run/'startup.json').write_text(json.dumps(dict(launch_s=spawn-t0,init_s=ready-spawn,ready_s=ready-t0,
              pid=engine.pid,argv=engine.cmdline(),tokens=args.tokens,model=args.model.name,
              sha256=hashlib.sha256(args.exe.read_bytes()).hexdigest(),mode=args.mode,reuse_expert_buffers=args.reuse_expert_buffers,q4_sums=args.q4_sums,counts_only=args.counts_only,
              backend="source" if args.backend_python else "packaged",
              repeats=args.repeats,threads=args.threads,profile=args.profile),indent=2))
        if args.cancel_check:
            assert args.profile and args.mode in ('full','hybrid2','hybrid4') and args.cases.startswith("hello,repeat")
        case_order=case_names * args.repeats
        for index,key in enumerate(case_order):
            if args.cancel_check and index == 1:
                # Wait until the engine itself confirms prefill has started.
                count = len((run/'engine.jsonl').read_text().splitlines())
                payload = dict(messages=[dict(role="user",content="Describe a bicycle. "*140)],
                               temperature=0,max_tokens=8,reasoning_budget="off")
                req=Request(url+'chat/stream',json.dumps(payload).encode(),{'Content-Type':'application/json'})
                with urlopen(req,timeout=10) as r:
                    for _ in range(100):
                        if len((run/'engine.jsonl').read_text().splitlines()) > count: break
                        time.sleep(.05)
                    else: raise RuntimeError("Engine never started cancellation test")
                    time.sleep(.65)
                cancelled_at=clock()
                for _ in range(50):
                    if json.load(urlopen(url+'health',timeout=1)).get('engine_state')=='ready': break
                    time.sleep(.05)
                else: raise RuntimeError("Backend did not recover from cancellation")
            prompt=dict(PROMPTS)[key]
            body=dict(messages=[dict(role='user',content=prompt)],temperature=0,max_tokens=args.tokens,reasoning_budget='off')
            req=Request(url+'chat/stream',json.dumps(body).encode(),{'Content-Type':'application/json'})
            times=[]; answer=''; status='incomplete'; headers=None; request_id=None
            print('Starting',key,flush=True)
            timer=threading.Timer(args.limit,stop)
            begin=clock()
            timer.start()
            try:
                with urlopen(req,timeout=args.limit) as r:
                    headers=clock()-begin
                    for line in r:
                        if not line.startswith(b'data: '): continue
                        if line.strip()==b'data: [DONE]': break
                        d=json.loads(line[6:])
                        if d.get('error'): raise RuntimeError(d['error'])
                        if d.get('delta'):
                            times.append(clock()-begin)
                            answer+=d['delta']
                            if len(times)==1: print('First',times[0],flush=True)
                        if d.get('done'):
                            status='ok'
                            request_id=d.get('request_id')
            except Exception as exc:
                status=str(exc)
            finally:
                timer.cancel()
            end=clock()
            if end-begin>=args.limit-.1: status='timeout'
            rows=[s for s in samples if begin<=s[0]<=end]
            vals=lambda j:[s[j] for s in rows if s[j]!=None]
            metrics={name:fn(vals(j)) if vals(j) else None for j,name,fn in [
                (1,'system_cpu_pct',statistics.mean),(2,'engine_cpu_pct',statistics.mean),(3,'rss_bytes',max),
                (4,'system_ram_bytes',max),(5,'gpu_pct',statistics.mean),(6,'vram_bytes',max),(7,'gpu_c',max)]}
            info=dict(case=key,index=index,repeat=index//len(case_names)+1,status=status,
                      request_id=request_id,wall_s=end-begin,ttft_s=times[0] if times else None,
                      headers_s=headers,arrivals=times,answer_chars=len(answer),
                      answer_sha256=hashlib.sha256(answer.encode('utf-8')).hexdigest(),pid=engine.pid,**metrics)
            print(json.dumps(info),flush=True)
            with (run/'results.jsonl').open('a') as f: print(json.dumps(info),file=f)
            if status!='ok': raise RuntimeError(status)
            if args.cancel_check and index == 1:
                events=[json.loads(line) for line in (run/'engine.jsonl').read_text().splitlines()]
                assert len(events)==6 and events[-2]["prefix"]==0 and events[-1]["ids"]==events[2]["ids"]
                print("Cancelled prefill, clean restart, token parity, recovery to next TTFT (s)",
                      begin-cancelled_at+times[0],flush=True)
    finally:
        done.set()
        worker.join(1)
        (run/'samples.json').write_text(json.dumps(samples))
        if proc.poll() is None:
            try:
                urlopen(Request(url+'shutdown',b'',{'X-Brahma-Shutdown-Token':token}),timeout=4).close()
                proc.wait(timeout=6)
            except Exception: stop()
        if engine and engine.is_running():
            try:engine.kill()
            except psutil.Error:pass
        log.close()

if __name__=='__main__': main()

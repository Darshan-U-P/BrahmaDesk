"""Run from the engine directory on Windows. Only temporary KV files are created."""
import json, re, statistics, subprocess, tempfile, time, sys
from pathlib import Path
exe=Path('build/phase14_cuda/Release/BhramaEngine.exe').resolve()
model=Path('D:/model/Llama-3.2-1B-Instruct-Q4_K_M.gguf')
budget=int(sys.argv[1])
n=int(sys.argv[2])
pairs=int(sys.argv[3])
dest=Path(f'benchmarks/flash_{budget}_{n}.json')
rows=[]
for pair in range(pairs+1):
    for mode in (['off','on'] if pair%2==0 else ['on','off']):
        with tempfile.TemporaryDirectory(dir=exe.parents[2]) as cache:
            flags=['--experimental-cpu','-m',str(model),'-p','The capital of France is','-n',str(n),'-t','6',
                   '--weight-stream-mb','4','--weight-cache-mb','128','--expert-vram-mb',str(budget),
                   '--kv-ram-mb','1','--kv-vram-mb','1','--mtp','1','--kv-prefetch',mode,'--bench-flash']
            start=time.perf_counter()
            with subprocess.Popen([exe,*flags,'--flash-kv-dir',cache],stdout=subprocess.PIPE,stderr=subprocess.PIPE) as p:
                first=p.stdout.read(1)
                ttft=time.perf_counter()-start
                out,err=p.communicate(timeout=240)
                wall=time.perf_counter()-start
            text=(first+out).decode()
            err=err.decode()
            assert p.returncode==0,err
            stats={k:float(v) for k,v in re.findall(r'(\w+)=([0-9.e+-]+)',err)}
            assert stats['generated']==n and stats['restorations'] and stats['cuda_kernels'],err
            assert not rows or text==rows[0]['output'],text
            speed=(n-1)/stats['decode_s']
            rows.append(dict(pair=pair,warmup=not pair,mode=mode,flags=flags,ttft=ttft,wall=wall,
                             decode_tps=speed,output=text,stats=stats))
            dest.write_text(json.dumps(rows,indent=2),encoding='utf8')
            print(pair,mode,round(speed,3),stats['reads'],stats['useful'],flush=True)
for mode in ['off','on']:
    data=[r for r in rows if r['pair'] and r['mode']==mode]
    print(mode,{k:statistics.median(r[k] for r in data) for k in ['ttft','wall','decode_tps']})

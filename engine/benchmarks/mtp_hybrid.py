"""Run from engine root after a Release CUDA build. Timings use flushed CLI output."""
from pathlib import Path
import json, re, statistics, subprocess, tempfile, time

root = Path('benchmarks')
exe = Path('build/phase14_cuda/Release/BhramaEngine.exe').resolve()
model = Path('D:/model/Llama-3.2-1B-Instruct-Q4_K_M.gguf')
prompt = 'The capital of France is'
expected = ' Paris. The capital of Germany is Berlin. The capital of Italy is Rome.'
results = []
for budget in (256, 640):
    for pair in range(7):
        for width in ((1,4) if pair%2==0 else (4,1)):
            with tempfile.TemporaryDirectory(dir=exe.parents[2]) as tmp:
                args = ['--experimental-cpu','-m',str(model),'-p',prompt,'-n','16','-t','6',
                        '--weight-stream-mb','4','--weight-cache-mb','128','--expert-vram-mb',str(budget),
                        '--kv-ram-mb','1','--kv-vram-mb','1','--mtp',str(width)]
                start = time.perf_counter()
                with subprocess.Popen([str(exe),*args,'--flash-kv-dir',tmp],stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE,bufsize=0) as p:
                    data = bytearray()
                    while b := p.stdout.read(1):
                        now = time.perf_counter()
                        if not data:
                            first = now
                        if b not in (b'\r',b'\n'):
                            last = now
                        data.extend(b)
                    err = p.stderr.read().decode()
                    assert p.wait(timeout=60)==0,err
                    wall = time.perf_counter()-start
                counters = {k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',err)}
                # Known 16-token completion. 16 layers x 4 kernels x (5 prompt + 15 decode).
                assert data.decode().rstrip()==expected and counters['cuda_kernels']==1280, (data,err)
                assert counters['evictions'] and counters['restorations'] and counters['gpu_upload']
                if width==4:
                    assert 'draft mode=prompt-lookup' in err,err
                row = dict(pair=pair,warmup=pair==0,vram_mib=budget,width=width,args=args,
                           output=data.decode(),stats=err,ttft=first-start,wall=wall,decode_tps=15/(last-first))
                results.append(row)
                (root/'mtp_hybrid.json').write_text(json.dumps(results,indent=2),encoding='utf8')
                print(budget,pair,width,round(first-start,3),round(wall,3),round(row['decode_tps'],3),flush=True)
    for width in (1,4):
        rows = [r for r in results if r['vram_mib']==budget and r['width']==width and not r['warmup']]
        print(width, {k:statistics.median(r[k] for r in rows) for k in ('ttft','wall','decode_tps')},flush=True)

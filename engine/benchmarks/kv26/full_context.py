"""Actual full-model context matrix. One warmup plus 10 measured runs per mode/context."""
from pathlib import Path
import sys,tempfile,json,random,re,math
from run_limit import run, run_engine
out=Path('benchmarks/kv26')
exe=Path('build/Release/BhramaEngine.exe').resolve()
model=Path('D:/model/Qwen3-30B-A3B-Q4_K_M.gguf')
contexts=[int(x) for x in sys.argv[2:]] or [2048,4096,8192,16384]
modes=['on','lookahead','pipeline','adaptive']
rng=random.Random(260)
gpu=run.GPU(); digest=run.digest(exe)
with (out/(sys.argv[1]+'.jsonl')).open('x') as dest:
 for context in contexts:
  pattern=[840,20772,1246,264,6366,10533,323,70671]
  prompt=','.join(map(str,(pattern*((context+7)//8))[:context]))
  active=math.ceil(context*4096*48/(1<<20))+64
  if active>3200: active=3200
  answers=None
  for rep in range(-1,10):
   order=modes.copy();rng.shuffle(order)
   for mode in order:
    with tempfile.TemporaryDirectory(dir='build/kv26') as d:
     id_file=Path(d)/'prompt.ids'
     id_file.write_text(prompt)
     limit='48' if mode=='adaptive' else ('32' if mode=='pipeline' else '4')
     cmd=[str(exe),'--experimental-cpu','-m',str(model),'--token-ids-file',str(id_file),
       '-n','11','-t','6','--weight-stream-mb','8','--expert-vram-mb','256',
       '--weight-cache-mb','256','--flash-weight','full','--bench-flash',
       '--flash-kv-dir',str(Path(d).resolve()),'--kv-ram-mb','256','--kv-vram-mb',str(active),
       '--kv-block-size','16','--kv-prefetch',mode,'--kv-prefetch-max-inflight',limit,
       '--kv-pinned-mb','16','--kv-prefetch-vram-mb','8','--kv-reserve-mb','128']
     if rep<0:cmd.append('--kv-timeline')
     row=run_engine(cmd,gpu,11)
     ids=re.search(r'greedy_ids(.*)',row['stderr'])
     ids=list(map(int,ids[1].split())) if ids else []
     stats={}
     for line in row['stderr'].splitlines():
      prefix=line.split(' ')[0]
      if prefix in ('pipeline','lookahead','kv_io','bench','flash','kv_cache','stream','phases'):
       for key,value in re.findall(r'\b(\w+)=([-+0-9.eE]+)(?=\s|$)',line):stats[prefix+'.'+key]=float(value)
     intervals=next((line for line in row['stderr'].splitlines() if line.startswith('interval_ms')), '')
     vals=list(map(float,intervals.split()[1:])) if intervals else []
     if len(ids)==11 and answers is None:answers=ids
     valid=not row['exit_code'] and len(ids)==11 and ids==answers and stats.get('bench.generated')==11
     row.update(context=context,rep=rep,case=mode,ids=ids,cmd=cmd,sha=digest,
       stats=stats,token_intervals_ms=vals,issue=None if valid else row['issue'] or 'parity or token count failure')
     print(json.dumps(row),file=dest,flush=True)
     print(context,rep,mode,row['issue'],'wall',round(row['wall_s'],1),
       'prefill',round(stats.get('bench.prefill_s',0),1),'decode',round(stats.get('bench.decode_s',0),1),flush=True)
     if row['issue']=='timeout': raise SystemExit('Stopped at the benchmark deadline')
     if row['issue'] and rep>=0: break
  if answers is None: break

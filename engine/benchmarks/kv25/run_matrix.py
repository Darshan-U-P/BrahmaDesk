"""Run from engine root. Fresh process and private KV directory per row."""
from pathlib import Path
import sys, tempfile, json, re, random
sys.path.insert(0,'benchmarks/llamacpp_comparison')
import run
root=Path('build/kv25')
exe=(root/'measure.exe').resolve()
model=Path('D:/model/Qwen3-30B-A3B-Q4_K_M.gguf')
cases=['on','lookahead','async','batch','pipeline']
rng=random.Random(250)
gpu=run.GPU()
sha=run.digest(exe)
answers={}
patterns={'mixed':'840,20772,1246,264,6366,10533,323,70671','repeat':','.join(['840']*8)}
with Path('benchmarks/kv25',sys.argv[1]+'.jsonl').open('x') as out:
    for rep in range(-1,10):
        label='repeat' if rep>=0 and rep%2 else 'mixed'
        for mode in rng.sample(cases,len(cases)):
            with tempfile.TemporaryDirectory(dir=root) as d:
                cmd=[str(exe),'--experimental-cpu','-m',str(model),'--token-ids',patterns[label],
                     '-n','3','-t','6','--weight-stream-mb','8','--expert-vram-mb','512',
                     '--weight-cache-mb','512','--flash-weight','full','--bench-flash',
                     '--flash-kv-dir',str(Path(d).resolve()),'--kv-ram-mb','1','--kv-vram-mb','1',
                     '--kv-block-size','4','--kv-prefetch',mode]
                if rep<0:cmd.append('--kv-timeline')
                r=run.run(cmd,gpu,150,3)
                err=r['stderr']
                ids=re.search(r'greedy_ids(.*)',err)
                ids=list(map(int,ids[1].split())) if ids else []
                stats={}
                for line in err.splitlines():
                    prefix=line.split(' ')[0]
                    if prefix in ('phases','pipeline','kv_io','lookahead','bench','kv_cache','flash','stream'):
                        for key,value in re.findall(r'\b(\w+)=([-+0-9.eE]+)(?=\s|$)',line):
                            stats[prefix+'.'+key]=float(value)
                valid=not r['exit_code'] and len(ids)==3 and ids==answers.setdefault(label,ids)
                if mode in cases[2:]:valid=valid and stats.get('pipeline.used',0)>0
                r.update(rep=rep,pattern=label,case=mode,sha=sha,ids=ids,cmd=cmd,stats=stats,issue=None if valid else 'failed parity or execution')
                print(json.dumps(r),file=out,flush=True)
                print(rep,label,mode,ids,stats.get('pipeline.used'),stats.get('bench.decode_s'),flush=True)
                if not valid:raise RuntimeError(err[-1000:])

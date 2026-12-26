"""Additional checks against a preserved pre-change executable, plus main path."""
from pathlib import Path
import subprocess, tempfile, re, json
base=Path('build/kv25')
exe=Path('build/Release/BhramaEngine.exe')
common=['-m','D:/model/Qwen3-30B-A3B-Q4_K_M.gguf','-t','6','-n','3']
rows=[json.loads(line) for line in Path('benchmarks/kv25/qwen.jsonl').read_text().splitlines()]
for pattern in ('mixed','repeat'):
    row=next(r for r in rows if r['pattern']==pattern)
    cmd=row['cmd'][:row['cmd'].index('--flash-kv-dir')]
    cmd[0]=str(base/'before.exe')
    r=subprocess.run(cmd,capture_output=True,timeout=120,check=True)
    ids=list(map(int,re.search(rb'greedy_ids(.*)',r.stderr)[1].split()))
    assert all(ids==x['ids'] for x in rows if x['pattern']==pattern)
    print(pattern,ids,flush=True)
answers=[]
for mode in ('off','pipeline'):
    with tempfile.TemporaryDirectory(dir=base) as d:
        args=[str(exe),*common,'-p','What is two plus two?','--temp','0','-c','128',
            '--load-mode','cpu','-ngl','0','--flash-kv','--kv-block-size','4',
            '--flash-kv-dir',str(Path(d).resolve()),'--kv-prefetch',mode,'--kv-prefetch-stats']
        r=subprocess.run(args,capture_output=True,timeout=180,check=True)
        print(mode,r.stdout,flush=True)
        answers.append(r.stdout)
assert answers[0].strip() and answers[0]==answers[1]

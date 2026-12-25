"""Verify final CPU and GPU placement and prompt order using local checkpoints."""
import hashlib,json,os,re,subprocess,tempfile,time
from pathlib import Path
root=Path(__file__).resolve().parent
exe=Path('build/phase14_cuda/Release/BhramaEngine.exe')
sha=hashlib.sha256(exe.read_bytes()).hexdigest()
dense=Path('D:/model/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf')
with (root/'placement.jsonl').open('x',encoding='utf8') as log:
 def run(case,cmd,env=None):
    start=time.perf_counter()
    p=subprocess.run(cmd,capture_output=True,text=True,timeout=120,env=env)
    print(json.dumps(dict(case=case,cmd=cmd,exe_sha=sha,stdout=p.stdout,stderr=p.stderr,exit=p.returncode,
                          wall=time.perf_counter()-start)),file=log,flush=True)
    p.check_returncode()
    return p
 for mode in ['gpu','cpu']:
    with tempfile.TemporaryDirectory(dir='build/v13') as folder:
        cmd=[str(exe),'-m',str(dense),'-p','Hello','-n','2','-t','6','-c','256','--flash-kv',
             '--ssd-cache-dir',folder,'--load-mode',mode,'-ngl','99' if mode=='gpu' else '0']
        p=run(mode,cmd,dict(os.environ,BHRAMA_VALIDATE_TOKENS='2'))
        print(p.stdout,flush=True)
        assert ('layers=24 ' if mode=='gpu' else 'layers=0 ') in p.stdout
        if mode=='cpu':
            for key in ['vram','H2D','D2H','kernels']:assert re.search(r'\b'+key+r'=0\b',p.stdout),key
 rows=list(map(json.loads,(root/'final.jsonl').read_text().splitlines()))
 for case in ('2g','cpu/4','auto'):
    src=next(r for r in rows if r['case']==case)
    for reference in ([True,False] if case=='2g' else [False]):
        cmd=src['cmd'].copy()
        with tempfile.TemporaryDirectory(dir='build/v13') as folder:
            cmd[cmd.index('--flash-kv-dir')+1]=folder
            if reference:cmd.append('--reference-prefill')
            p=run(case+('-ref' if reference else ''),cmd)
            ids=list(map(int,re.search(r'greedy_ids(.*)',p.stderr)[1].split()))
            assert ids==src['ids']
            print(case,reference,ids,re.search(r'prompt_ms=(\S+)',p.stderr)[1],flush=True)

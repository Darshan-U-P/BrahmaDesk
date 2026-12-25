"""Replay the 5/6 FlashWeight control with independent warmups and random order."""
from pathlib import Path
import json, random, subprocess,time,re,hashlib
root=Path(__file__).resolve().parent
rng=random.Random(1300)
rows=list(map(json.loads,(root/'fw12.jsonl').read_text().splitlines()))
exe='build/phase14_cuda/Release/BhramaEngine.exe'
with (root/'fw13.jsonl').open('x',encoding='utf8') as f:
 for rep in range(-1,3):
  for r in rng.sample(rows,len(rows)):
   cmd=[exe,*r['command'][1:]]
   start=time.perf_counter()
   p=subprocess.run(cmd,capture_output=True,text=True,timeout=120)
   wall=time.perf_counter()-start
   fields={k:float(v) for k,v in re.findall(r'\b(\w+)=([-+0-9.eE]+)(?=\s|$)',p.stderr)}
   ok=p.returncode==0 and p.stdout==r['stdout'] and fields.get('generated')==6 and fields.get('input')==5
   print(json.dumps(dict(round=rep,case=r['mode'],cmd=cmd,exit=p.returncode,valid=ok,fields=fields,
                         exe_sha=hashlib.sha256(Path(exe).read_bytes()).hexdigest(),stdout=p.stdout,stderr=p.stderr,wall=wall)),file=f,flush=True)
   print(rep,r['mode'],ok,wall,flush=True)

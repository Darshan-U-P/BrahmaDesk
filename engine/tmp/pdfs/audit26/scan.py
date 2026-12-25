from pathlib import Path
from collections import Counter
import re,json,hashlib,statistics as st
work=Path('tmp/pdfs/audit26')
out=Path('documentation')
out.mkdir(exist_ok=True)
def paths():
 return sorted(p for d in ['core','storage','backends','benchmarks','tests','docs'] for p in Path(d).rglob('*') if p.is_file() and '__pycache__' not in p.parts)+sorted(p for p in Path('.').glob('*') if p.is_file() and p.suffix!='.exe')
def scan():
 inv={}
 for p in paths():
    data=p.read_bytes()
    rec=dict(size=len(data),sha=hashlib.sha256(data).hexdigest())
    if p.suffix!='.bin':
        s=data.decode('utf-8-sig',errors='replace')
        rec.update(lines=len(s.splitlines()))
        if p.suffix in ('.json','.jsonl'):
            try:
                j=json.loads(s) if p.suffix=='.json' else [json.loads(t) for t in s.splitlines()]
                rec.update(schema=','.join(list(j)[:10]) if isinstance(j,dict) else str(type(j).__name__),items=len(j))
            except Exception:rec['schema']='nonstandard'
        if p.suffix=='.sse':rec.update(events=s.count('data:'),complete='[DONE]' in s)
        if p.suffix in ('.md','.txt','.csv','.log','.py','.ps1'):
            rec['header']=s.strip().split('\n')[0][:96]
    inv[p.as_posix()]=rec
 return inv
if __name__=='__main__':
 inv=scan()
 (work/'snapshot.json').write_text(json.dumps(inv))
 print(len(inv),Counter(p.split('/')[0] for p in inv))
 print(Counter(r.get('schema') for r in inv.values()).most_common(9))
 print(sum(r.get('complete',False) for r in inv.values()))
 for p in Path('benchmarks').glob('flash_*.json'):
    data=json.loads(p.read_text())
    print(p,len(data),len(set(r['output'] for r in data)))
    for m in ('off','on'):
        a=[r for r in data if not r['warmup'] and r['mode']==m]
        print(m,*[round(st.median(r[k] for r in a),5) for k in ('decode_tps','ttft','wall')],a[0]['stats'])

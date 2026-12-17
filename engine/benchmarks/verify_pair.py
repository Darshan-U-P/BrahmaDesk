"""Audit original/final benchmark records against the preserved raw runs."""
from pathlib import Path
import json, statistics as st, hashlib, re
root=Path('.runtimes/speed')
out=Path('benchmarks/verification')
dirs=[root/('20261217_'+tag) for tag in ('090324','091051')]
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
summary={}
for label,d in zip(('before','after'),dirs):
    rows=load(d/'rows.json')
    assert rows==load(Path('benchmarks/compat_results')/(label+'.json'))
    batch=d/'batch'
    args=load(batch/'args.json')
    telemetry=[line.split(',') for line in (batch/'gpu.csv').read_text().splitlines() if line.count(',')==2]
    temp=[float(row[2]) for row in telemetry if float(row[1])>2000]
    metrics=[dict(item.split('=') for item in line.split()[1:]) for line in (batch/'server.log').read_text().splitlines() if line.startswith('METRICS ')]
    cases={}
    for n in (128,512,1024,2048,4096):
        group=[r for r in rows if r['length']==n]
        assert len(group)==5
        assert all(r["direct"]==36*(r["prompt"]+12) and r["reads"]==r["writes"]==0 for r in group)
        for i,r in enumerate(group):
            assert r['digest']==sha(batch/f"{n}_{i}.sse")
            assert (batch/f"{n}_{i}.sse").read_bytes().count(b'"content":')==12
        cases[n]=dict(uncached=[r['prompt'] for r in group],blocks=[r['lookups'] for r in group],
                      hits=[r['hits'] for r in group],mean=st.mean(r["tps"] for r in group))
    summary[label]=dict(args=args,run=d.name,temperature=[min(temp),st.mean(temp),max(temp)],
                        full_placement="gpu_layers=36/36" in (batch/'server.log').read_text(),
                        request_order=[(int(m['length']),int(m['prompt']),int(m['direct'])//36-int(m['prompt'])) for m in metrics],
                        cases=cases,requests={p.name:sha(p) for p in batch.glob('*.json') if p.name!='args.json'})
a,b=summary.values()
assert a['request_order']==b['request_order'] and a['requests']==b['requests']
assert len(a['requests'])==len(a['request_order'])==31
for k in a['cases']:
    for field in ['hits','blocks','uncached']:
        assert a['cases'][k][field]==b['cases'][k][field],(k,field)
print([a['temperature'],b['temperature']],a['request_order'])
(out/'pair.json').write_text(json.dumps(summary,indent=2))


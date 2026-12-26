from pathlib import Path
import json,math,statistics as st,csv
root=Path('benchmarks/kv26')
rows=[json.loads(x) for x in (root/'full.jsonl').read_text().splitlines()]
def pct(xs,p):
 if not xs:return None
 xs=sorted(xs);return xs[math.ceil(p*len(xs))-1]
def median(xs):return st.median(xs) if xs else None
def add(row,key,v):row[key]=v
out=[]
groups={}
for c in sorted(set(x['context'] for x in rows)):
 for mode in ('on','lookahead','pipeline','adaptive'):
  rs=[x for x in rows if x['context']==c and x['case']==mode and x['rep']>=0 and not x['issue']]
  if not rs:continue
  samples=[]
  for x in rs:
   s=x['stats']; intervals=x['token_intervals_ms']; generated=int(s.get('bench.generated',0)); inp=int(s.get('bench.input',0)); prompt=s.get('bench.prefill_s',0); decode=s.get('bench.decode_s',0)
   peak=lambda k:max((z.get(k,0) or 0 for z in x['samples']),default=0)
   samples.append(dict(prefill_tok_s=inp/prompt if prompt else None,ttft_ms=1000*(prompt+s.get('phases.first_select_ms',0)/1000),decode_tok_s=(generated-1)/decode if decode and generated>1 else None,token_p50_ms=median(intervals),token_p95_ms=pct(intervals,.95),request_s=s.get('phases.request_ms',0)/1000,peak_ram_mib=peak('peak_wset')/2**20,peak_gpu_mib=peak('vram_bytes')/2**20,kv_vram_mib=s.get('flash.vram',0)/2**20,kv_ram_mib=s.get('flash.ram',0)/2**20,kv_ssd_mib=s.get('flash.ssd',0)/2**20,expert_hit_rate=s.get('weight.gpu_hit_ratio'),logical_read_mib=s.get('kv_io.kv_read_bytes',0)/2**20,logical_read_mib_s=(s.get('kv_io.kv_read_bytes',0)*1000/2**20/s['kv_io.kv_read_ms'] if s.get('kv_io.kv_read_ms') else None),kv_h2d_mib=s.get('pipeline.kv_h2d',0)/2**20,late_rate=s.get('lookahead.late_rate'),unused_rate=s.get('lookahead.unused_rate'),copy_ops=s.get('pipeline.copies'),input_tokens=inp,output_tokens=generated))
  if len(samples)<10:continue
  record={'context':c,'mode':mode,'n':len(samples)}
  for field in samples[0]:
   vals=[s[field] for s in samples if s[field] is not None]
   record[field+'_median']=round(median(vals),4) if vals else ''
   record[field+'_sd']=round(st.stdev(vals),4) if len(vals)>1 else ''
  out.append(record)
with (root/'full-summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]) if out else ['context','mode','n']);w.writeheader();w.writerows(out)
print('complete groups',len(out),'of',len(set(x['context'] for x in rows))*4)
for x in out:print(x['context'],x['mode'],x['n'],x.get('decode_tok_s_median'),x.get('ttft_ms_median'))

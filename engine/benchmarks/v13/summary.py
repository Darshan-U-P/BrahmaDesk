"""Run from the engine root after measure.py and dense.py."""
from pathlib import Path
from collections import defaultdict
from statistics import median,mean
import csv,json,sys
root=Path(__file__).resolve().parent
def read(name):
    return list(map(json.loads,(root/name).read_text().splitlines()))
def pct(xs,p):
    a=sorted(xs)
    i=(len(a)-1)*p
    lo=int(i)
    return a[lo]+(i-lo)*(a[min(len(a)-1,lo+1)]-a[lo])
def stats(rows):
    out={}
    for k in sorted(set().union(*(r.keys() for r in rows))):
        xs=[r[k] for r in rows if r.get(k) is not None]
        if xs:out[k]=[len(xs),median(xs),pct(xs,.9),pct(xs,.95)]
    return out
def process(r):
    d=r['fields'];s=r['samples']
    threads=defaultdict(float)
    for sample in s:
        for tid,t in sample['threads']:threads[tid]=max(threads[tid],t)
    def peak(key):
        return max((v[key] for v in s if v.get(key)!=None),default=0)/(1<<20) or None
    return dict(**d,decode_tps=(d['generated']-1)/d['decode_s'],prompt_tps=d['input']*1000/d['prompt_ms'],
                wall=r['wall'],token_median=median(r['intervals']),token_p95=pct(r['intervals'],.95),
                cpu_equivalents=sum(threads.values())/r['wall'],threads_10ms=sum(t>=.01 for t in threads.values()),
                peak_ram_mib=peak('rss'),peak_vram_mib=peak('vram_bytes'),
                gpu_util=mean([v['util'] for v in s if v.get('util')!=None] or [0]))
def main():
    by=defaultdict(list)
    control=[362,6366,10533,821,1667,7868,2038,11]
    for file in sys.argv[1:] or ['final.jsonl','dense.jsonl']:
        for r in read(file):
            if r['round']<0:continue
            if 'fields' in r:
                if not r['valid']:
                    print('FAILED',file,r['case'],r['round']);continue
                if not r['full'] and r['ids']!=control: print('DIFFERENT IDS',file,r['case'])
                by[file+'/'+r['case']].append(process(r))
            else:
                by[file+'/'+r['mode']+'/'+Path(r['cmd'][0]).stem].append({k:r[k] for k in ('prefill','decode','wall','peak')})
    with (root/'metrics.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['case','metric','n','median','p90','p95'])
        for name,rows in sorted(by.items()):
            m=stats(rows)
            for k,v in m.items():w.writerow([name,k,*v])
            print(name,*(k+'='+str(round(m[k][1],3)) for k in ('prefill','decode','wall','prompt_tps','decode_tps','cpu_equivalents','peak_ram_mib','gpu_chains','cpu_chains') if k in m))
if __name__=='__main__':main()

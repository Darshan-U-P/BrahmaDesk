"""Median and sample SD. Undefined metrics are left empty."""
import csv,json,statistics as st,sys
from collections import defaultdict
from pathlib import Path

root=Path(__file__).parent
modes=['on','lookahead','async','batch','pipeline']
def write(name,rows):
    with (root/name).open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)

def summarize(groups,name):
    rows=[]
    for (workload,mode),records in sorted(groups.items(),key=lambda x:(x[0][0],modes.index(x[0][1]))):
        row=dict(workload=workload,mode=mode,n=len(records))
        for key in records[0]:
            values=[r[key] for r in records if r[key]!=None]
            for suffix,fn in [('median',st.median),('sd',st.stdev)]:
                row[key+'_'+suffix]=round(fn(values),5) if len(values)>1 else ''
        rows.append(row)
    write(name,rows)

def qwen(path):
    groups=defaultdict(list)
    traces=[]
    answers={}
    for line in path.read_text().splitlines():
        r=json.loads(line)
        m=r['case']
        p=r['pattern']
        s=r['stats']
        assert not r['issue'] and s['bench.generated']==3 and s['bench.input']==8 and not s['kv_io.kv_read_errors']
        assert answers.setdefault(p,r['ids'])==r['ids']
        if r['rep']<0:
            for entry in r['stderr'].splitlines():
                if entry.startswith('kv_event '):
                    traces.append(dict(mode=m,**dict(zip(
                        'id layer position block_start predict read_start read_end pinned_ready upload_start upload_end demand consumed used failed late'.split(),
                        entry.split()[1:],strict=True))))
            continue
        def peak(key):
            seq=[row[key] for row in r['samples'] if row.get(key)!=None]
            return max(seq)/2**20 if seq else None
        def percent(a,b):
            return 100*a/b if b else None
        n=s.get('lookahead.submitted')
        reads=s['kv_io.kv_reads']
        duration=s['kv_io.kv_read_ms']
        # Primary hit counter excludes replicas, but includes resident legacy promotions.
        record=dict(tok_s=2/s['bench.decode_s'],ttft_ms=s['bench.prefill_s']*1000,
            request_ms=s['phases.request_ms'],wall_ms=r['wall_s']*1000,
            read_MiB_s=1000*s['kv_io.kv_read_bytes']/2**20/duration if duration else None,
            mean_read_ms=duration/reads if reads else None,reads=reads,
            kv_h2d_MiB=s['pipeline.kv_h2d']/2**20,kv_h2d_bytes_token=s['pipeline.kv_h2d']/3,
            kv_d2h_MiB=s['kv_cache.d2h']/2**20,expert_upload_MiB=s['stream.gpu_upload']/2**20,
            expert_hits=s['stream.gpu_hits'],peak_RAM_MiB=peak('peak_wset'),board_MiB=peak('vram_bytes'),
            late_pct=percent(s.get('lookahead.late'),n),unused_pct=percent(s.get('lookahead.unused'),n),
            legacy_late_count=s['bench.late'] if m=='on' else None,
            ready_hit_pct=percent(s['kv_cache.primary_hits']+s.get('pipeline.used',0)-s.get('pipeline.late',0),s['kv_cache.lookups']),
            copies=s.get('pipeline.copies'),uploads=s.get('pipeline.uploads'),staging_ms=s['kv_cache.staging_ms'],
            ssd_pinned_ms=s.get('pipeline.ssd_ram_ms'),pinned_device_ms=s.get('pipeline.ram_vram_ms'),
            lead_ms=s.get('pipeline.lead_ms'),upload_lead_ms=s.get('pipeline.upload_lead_ms'))
        for workload in [p,'combined']:
            groups[workload,m].append(record)
    assert all(len(groups['combined',m])==10 for m in modes)
    write('timeline.csv',traces)
    summarize(groups,'qwen-summary.csv')

def contexts(stem='contexts'):
    groups=defaultdict(list)
    with (root/(stem+'.csv')).open() as f:
        for r in csv.DictReader(f):
            key=(int(r.pop('context')),r.pop('mode'))
            r.pop('rep')
            groups[key].append({k:float(v) for k,v in r.items()})
    assert len(groups)==(15 if stem=='contexts' else 2) and all(len(g)==10 for g in groups.values())
    summarize(groups,'context-summary.csv' if stem=='contexts' else 'deep-summary.csv')
if __name__=='__main__':
    qwen(root/'qwen.jsonl')
    if (root/'contexts.csv').exists():contexts()
    if (root/'deep.csv').exists():contexts('deep')

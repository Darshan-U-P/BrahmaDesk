"""Summarize per-case medians. Never substitute physical disk counters."""
import json, csv, sys
from pathlib import Path
from statistics import median
root=Path(__file__).parent
groups={}
for name in sys.argv[1:]:
    for line in (root/(name+'.jsonl')).read_text().splitlines():
        r=json.loads(line)
        assert not r['issue'] and r['ids']==[7281,11,10339,279,6672],(r['case'],r['ids'])
        if r['rep']<0:continue
        s=r['stats']
        # The legacy 'bench' record also names late and rejected.
        for line in r['stderr'].splitlines():
            if line.startswith('lookahead '):
                for pair in line.split()[1:]:
                    key,value=pair.split('=')
                    s[key]=float(value)
        assert s['input']==20 and s['generated']==5 and not s.get('kv_read_errors')
        def peak(k):
            values=[v[k] for v in r['samples'] if v.get(k)!=None]
            return max(values)/2**20 if values else None
        def ratio(a,b):
            return a/b if b else None
        a=s.get('submitted',0)
        rows=groups.setdefault(r['case'],[])
        rows.append(dict(tok_s=4/s['decode_s'],ms_tok=s['decode_s']*250,
            request_s=s['request_ms']/1000,wall_s=r['wall_s'],peak_MiB=peak('peak_wset'),
            system_GPU_MiB=peak('vram_bytes'),reads=s.get('kv_reads'),ms_read=ratio(s.get('kv_read_ms',0),s.get('kv_reads')),
            MiB_s=ratio(s.get('kv_read_bytes',0)*1000/2**20,s.get('kv_read_ms')),
            precision=ratio(s.get('matched',0),s.get('selected')),recall32=ratio(s.get('matched',0),s.get('required')),
            submitted=s.get('submitted'),resident=s.get('resident'),used=ratio(s.get('used',0),a),
            late=ratio(s.get('late',0),a),unused=ratio(s.get('unused',0),a),wait_ms=s.get('wait_ms')))
if not groups:
    sys.exit("No measured runs")
if any(len(rows)!=3 for rows in groups.values()):
    sys.exit("Expected three measured runs per case")
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow(['case','n',*next(iter(groups.values()))[0]])
for case,rows in groups.items():
    w.writerow([case,len(rows),*(round(median(col),3) if None not in col else '' for col in zip(*(row.values() for row in rows)))])

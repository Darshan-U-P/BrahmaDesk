"""Align Windows process and device counters with each request and its idle interval."""
import csv, json, statistics
from pathlib import Path
from datetime import datetime
from itertools import groupby

out=sorted(Path("benchmarks/verification").glob("*/rows.json"))[-1].parent
rows=json.loads((out/"rows.json").read_text())
process=[(int(ts)/1000,int(b)/2**20) for ts,b in csv.reader((out/"process.csv").open()) if b]
gpu=[(datetime.strptime(t,"%Y/%m/%d %H:%M:%S.%f").timestamp(),float(m),float(temp),float(power),float(clock))
     for t,m,temp,power,clock,state in csv.reader((out/"gpu.csv").open())]
details=[]
for row in rows:
    def values(series,column,lo,hi):
        return [s[column] for s in series if lo<=s[0]<hi]
    def peak(series):
        return max(values(series,1,row["start"],row["end"]+1.4),default=None)
    end=row["end"]
    proc=values(process,1,end,end+1.45)
    video=values(gpu,1,end,end+1.45)
    if not proc or not video:continue
    details.append(dict(name=row['name'],context=row["length"],new=row["prompt"],pid_peak_mib=peak(process),
                  pid_end_mib=proc[-1],device_peak_mib=peak(gpu),device_end_mib=video[-1],
                  same_prompt=row["prompt"]==0,skipped=row["skipped"],reads=row['reads'],writes=row['writes'],
                  direct=row['direct'],retries=row["retries"],digest=row["digest"]))
with (out/"memory.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=details[0].keys())
    writer.writeheader()
    writer.writerows(details)
for group,records in groupby(details,key=lambda d:d["name"].split('_')[0]):
    cases=list(records)
    print(group,int(cases[0]["context"]),[r["pid_end_mib"] for r in cases],
          max(r["pid_peak_mib"] for r in cases),max(r["device_peak_mib"] for r in cases),
          len({r["digest"] for r in cases}))
print("Overall process / device peaks, before / last device MiB",max(t[1] for t in process),
      max(t[1] for t in gpu),gpu[0][1],gpu[-1][1])


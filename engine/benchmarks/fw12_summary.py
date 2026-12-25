"""Summarize native FlashWeight 1.2 JSONL without equating file reads with disk IO."""
import argparse,json,re,statistics
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("files",nargs="+")
a=p.parse_args()
for file in a.files:
 print("\n##",file)
 for line in Path(file).read_text(encoding="utf8").splitlines():
  r=json.loads(line)
  print("\n###",r["mode"],"round",r["round"],"exit",r["exit"],"wall",round(r["wall"],3),"s")
  for line in r["stderr"].splitlines():
   if line.startswith(("io_metrics ","pipeline ","weight ","stream ","bench ","resources ")): print(line)
  print("Physical disk",r["disk_meta"],"samples",len(r["disk_samples"]))
  if r["disk_samples"]:
   valid=[s["rate"] for s in r["disk_samples"] if s["status"] in (0,1)]
   if valid: print("Mean sampled whole-disk read rate",round(statistics.mean(valid)/2**20,3),"MiB/s")

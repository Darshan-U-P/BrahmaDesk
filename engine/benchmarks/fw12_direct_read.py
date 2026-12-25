"""Windows aligned, unbuffered read probe. Read-only. Device caches may still serve reads."""
import argparse,ctypes as c,json,random,statistics,time
from ctypes import wintypes as w
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("--model",required=True)
p.add_argument("--output",required=True)
p.add_argument("--reads",type=int,default=256)
a=p.parse_args()
k=c.WinDLL("kernel32",use_last_error=True)
k.CreateFileW.argtypes=[w.LPCWSTR,w.DWORD,w.DWORD,c.c_void_p,w.DWORD,w.DWORD,w.HANDLE]
k.CreateFileW.restype=w.HANDLE
k.VirtualAlloc.argtypes=[c.c_void_p,c.c_size_t,w.DWORD,w.DWORD]
k.VirtualAlloc.restype=c.c_void_p
k.SetFilePointerEx.argtypes=[w.HANDLE,c.c_longlong,c.c_void_p,w.DWORD]
k.ReadFile.argtypes=[w.HANDLE,c.c_void_p,w.DWORD,c.POINTER(w.DWORD),c.c_void_p]
k.CloseHandle.argtypes=[w.HANDLE]
k.VirtualFree.argtypes=[c.c_void_p,c.c_size_t,w.DWORD]
def check(ok):
 if not ok:raise c.WinError(c.get_last_error())
size=1<<20
blocks=Path(a.model).stat().st_size//size
if not blocks or a.reads<1:raise SystemExit("Invalid size")
h=k.CreateFileW(str(Path(a.model).resolve()),0x80000000,7,None,3,0x30000000,None)
if h==c.c_void_p(-1).value:raise c.WinError(c.get_last_error())
buf=k.VirtualAlloc(None,size,0x3000,4)
try:
 check(buf)
 rng=random.Random(12)
 offsets=[i*size for i in rng.sample(range(blocks),min(a.reads,blocks))]
 samples=[]
 for offset in offsets:
  check(k.SetFilePointerEx(h,offset,None,0))
  done=w.DWORD()
  start=time.perf_counter_ns()
  check(k.ReadFile(h,buf,size,c.byref(done),None))
  elapsed=(time.perf_counter_ns()-start)/1e6
  if done.value!=size:raise IOError("Short read")
  samples.append(dict(offset=offset,bytes=done.value,ms=elapsed))
 values=sorted(s["ms"] for s in samples)
 import math
 result=dict(method="Windows unbuffered synchronous random reads; 1 MiB aligned; seed 12",
  model=str(Path(a.model).resolve()),p50_ms=statistics.median(values),
  p95_ms=values[math.ceil(.95*len(values))-1],samples=samples,
  physical_device_bytes="unavailable",queue_wait="no application queue")
 with Path(a.output).open("x",encoding="utf8") as f:json.dump(result,f,indent=2)
 print(len(values),result["p50_ms"],result["p95_ms"])
finally:
 if buf:k.VirtualFree(buf,0,0x8000)
 k.CloseHandle(h)

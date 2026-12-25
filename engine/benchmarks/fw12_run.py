"""Run native weight benchmarks with optional Windows physical-disk sampling."""
import argparse
import json
import os
import re
import random
from pathlib import Path
import subprocess
import tempfile
import time

parser=argparse.ArgumentParser()
parser.add_argument("--model",required=True)
parser.add_argument("--exe",default="build/phase14_cuda/Release/BhramaEngine.exe")
parser.add_argument("--output",required=True)
parser.add_argument("--tokens",type=int,default=4)
parser.add_argument("--rounds",type=int,default=1)
parser.add_argument("--vram",type=int,default=2048)
parser.add_argument("--ram",type=int,default=512)
parser.add_argument("--disk",action="store_true")
parser.add_argument("--compare-admission",action="store_true")
parser.add_argument("--control-exe",help="Compare full mode with a saved control binary in randomized pairs")
args=parser.parse_args()
if not Path(args.model).is_file(): raise SystemExit("Model not found")
if args.tokens<2 or args.rounds<1: raise SystemExit("Need at least two tokens and one round")
out=Path(args.output).resolve()
reference=None
with out.open("x",encoding="utf8") as log:
    for iteration in range(args.rounds):
        cases=[("residency",args.exe),("full",args.exe)]
        if args.control_exe or args.compare_admission:
            cases=[("control",args.control_exe or args.exe),("full",args.exe)]
            random.Random(1200+iteration).shuffle(cases)
        for mode,exe in cases:
            with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
                folder=Path(tmp)
                stop=folder/"stop"
                disk=folder/"disk.jsonl"
                sampler=None
                if args.disk:
                    sampler=subprocess.Popen(["powershell","-NoProfile","-ExecutionPolicy","Bypass","-File",
                        str(Path("benchmarks/fw12_disk.ps1").resolve()),"-Drive",Path(args.model).drive[0],
                        "-StopFile",str(stop),"-Output",str(disk)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                    deadline=time.monotonic()+20
                    while not Path(str(disk)+".meta").exists() and sampler.poll() is None and time.monotonic()<deadline:
                        time.sleep(.1)
                command=[exe,"--experimental-cpu","-m",args.model,"-p","The capital of France is",
                         "-n",str(args.tokens),"-t","6","--weight-stream-mb","8",
                         "--weight-cache-mb",str(args.ram),"--expert-vram-mb",str(args.vram),
                         "--flash-weight","full" if mode=="control" else mode,"--bench-flash"]
                if args.compare_admission:
                    command += ["--weight-host-admission","always" if mode=="control" else "adaptive"]
                start=time.time()
                try:
                    run=subprocess.run(command,capture_output=True,text=True,timeout=7200)
                finally:
                    end=time.time()
                    if sampler:
                        stop.touch()
                        try: sampler.wait(timeout=8)
                        except subprocess.TimeoutExpired: sampler.terminate();sampler.wait()
                meta=Path(str(disk)+".meta")
                samples=[json.loads(s) for s in disk.read_text(encoding="utf-8-sig").splitlines()] if disk.exists() else []
                # Keep raw device samples. Rates include all processes and volumes on the disk.
                row=dict(round=iteration,mode=mode,command=command,wall=end-start,exit=run.returncode,
                         stdout=run.stdout,stderr=run.stderr,disk_meta=json.loads(meta.read_text(encoding="utf-8-sig"))
                         if meta.exists() else {"status":"not collected"},disk_samples=samples)
                print(json.dumps(row),file=log,flush=True)
                print(mode,run.returncode,round(end-start,2),flush=True)
                if run.returncode: raise SystemExit("Inference failed; see raw output")
                trace=re.search(r"^trace .*$",run.stderr,re.M)
                if not trace: raise SystemExit("Missing token trace")
                result=(run.stdout,trace.group())
                if reference is None: reference=result
                elif result!=reference: raise SystemExit("Token trace mismatch; raw output preserved")

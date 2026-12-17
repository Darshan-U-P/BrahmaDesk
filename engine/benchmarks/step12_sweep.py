"""Reproduce the measured series from the engine root, one server at a time."""
import os,sys,subprocess

def run(label,mode,**options):
    env=dict(os.environ,SELECT=mode.removesuffix("25"),PERCENT="25" if mode.endswith("25") else "50",**options)
    subprocess.run([sys.executable,"benchmarks/step12_compare.py",label],env=env,check=True)

modes=["exact","recent","importance","hybrid","hybrid25"]
for mode in ["exact","exact_on",*modes[1:]]:
    run(mode,mode.removesuffix("_on"),EVAL="1")
for mode in ["exact","exact_on","recent","importance","hybrid","hybrid_on"]:
    run("spill_"+mode,mode.removesuffix("_on"))
for mode in modes:
    run(mode,mode,TASKS="1")
for i in range(4):
    for mode in modes:
        run(f"probe{i}{mode}",mode,PROBE=str(i))
subprocess.run([sys.executable,"benchmarks/step12_summary.py"],check=True)

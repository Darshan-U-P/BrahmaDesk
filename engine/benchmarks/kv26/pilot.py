from pathlib import Path
import sys, tempfile, json
from run_limit import run, run_engine
root=Path('build/kv26'); model=Path('D:/model/Qwen3-30B-A3B-Q4_K_M.gguf')
context=int(sys.argv[1]) if len(sys.argv)>1 else 2048
mode=sys.argv[2] if len(sys.argv)>2 else 'pipeline'
pattern=[840,20772,1246,264,6366,10533,323,70671]
ids=','.join(map(str,(pattern*((context+len(pattern)-1)//len(pattern)))[:context]))
kv=min(3200,((context*4096*48+(1<<20)-1)//(1<<20))+64)
with tempfile.TemporaryDirectory(dir=root) as d:
 cmd=[str(Path('build/Release/BhramaEngine.exe').resolve()),'--experimental-cpu','-m',str(model),'--token-ids',ids,'-n','11','-t','6','--weight-stream-mb','8','--expert-vram-mb','256','--weight-cache-mb','256','--flash-weight','full','--bench-flash','--flash-kv-dir',str(Path(d).resolve()),'--kv-ram-mb','256','--kv-vram-mb',str(kv),'--kv-block-size','16','--kv-prefetch',mode,'--kv-prefetch-max-inflight','32','--kv-pinned-mb','16','--kv-reserve-mb','128']
 print('START',context,mode,'active_kv_mib',kv,flush=True)
 r=run_engine(cmd,run.GPU(),11)
 Path('build/kv26/pilot.json').write_text(json.dumps(r,indent=2))
 print('END',r['issue'],r['wall_s'],flush=True)
 if r['issue']:print(r['stderr'][-3000:])

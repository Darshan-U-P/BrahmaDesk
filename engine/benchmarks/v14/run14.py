from pathlib import Path
import subprocess,sys,os,random,tempfile,json,re,hashlib,time,statistics
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'llamacpp_comparison'))
import run
rng=random.Random(14)
mode=sys.argv[1]
tag=sys.argv[2]
dense=mode in ('gpu','cpu')
m=Path('D:/model/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf') if dense else run.MODEL
prompt=run.HERE/('prompt.txt' if mode=='full' else 'prompt_quick.txt')
n=64 if mode=='full' else 8
sha=run.digest(m)
if not dense:assert sha==run.EXPECTED
programs={'13':Path('build/v14/v13.exe') if dense else Path('build/v14/v13_harness.exe'),
          '14':Path('build/phase14_cuda/Release/BhramaEngine.exe') if dense else run.B,
          'llama':run.L}
if tag.startswith('tile'):programs={'13':programs['13'],'tile':Path('build/v14/tile.exe')}
gpu=run.GPU()
os.environ['BHRAMA_METRICS']='1'
with (root/(tag+'.jsonl')).open('x',encoding='utf8') as f:
 for i in range(-int(sys.argv[4]),int(sys.argv[3])):
  for name in rng.sample(list(programs),len(programs)):
   exe=programs[name].resolve()
   with tempfile.TemporaryDirectory(dir='build/v14') as folder:
    cmd=[str(exe),str(m),str(prompt)]
    if name=='llama':cmd+=[str({'cpu':-1,'gpu':0,'moecpu':-1,'2g':45}.get(mode,42)),str(n)]
    elif not dense:cmd+=[str({'moecpu':0,'2g':2048}.get(mode,3072)),str(n),str(Path(folder).resolve())]
    else:cmd=[str(exe),'-m',str(m),'-p',prompt.read_text(),'-n',str(n),'-c','256','-t','6','--flash-kv','--ssd-cache-dir',folder,'--prefill-mode','auto','--load-mode',mode,'-ngl','99' if mode=='gpu' else '0']
    row=run.run(cmd,gpu,360,n)
    if dense and name!='llama' and not row['exit_code']:
     s=row['stderr']
     data=dict(re.findall(r'(\w+)=([\d.e+-]+)',re.search('dense input=.*',s)[0]))
     row['data']={k:(int(v) if k in ['input','generated','uncached'] else float(v)) for k,v in data.items()}
     row['data']['interval_ms']=list(map(float,re.search('interval_ms (.*)',s)[1].split()))
     row['data']['text']=row['stdout'].rstrip('\r\n')
     if row['data']['generated']==n:row['issue']=None
    row.update(engine=name,mode=mode,rep=i,cmd=cmd,sha=sha,exe_sha=run.digest(exe))
    print(json.dumps(row),file=f,flush=True)
    d=row['data'] or {}
    print(name,i,row['issue'],d.get('input'),d.get('prefill_s'),d.get('decode_s'),flush=True)

"""Dense CPU placement must skip FlashKV CUDA work even in a CUDA build."""
from pathlib import Path
import os,sys,subprocess,re,tempfile
def check(exe,model):
    with tempfile.TemporaryDirectory() as cache:
        outputs=[]
        for backend in ('cpu','auto'):
            p=subprocess.run([exe,'-m',model,'-c','128','-n','3','-p','The capital of France is',
                              '-t','4','--load-mode','cpu','-ngl','0','--attention-backend',backend,
                              '--flash-kv','--ssd-cache-dir',cache],
                             capture_output=True,timeout=120,env=dict(os.environ,BHRAMA_METRICS='1'))
            assert p.returncode==0,p.stderr
            assert re.search(rb'METRICS .* h2d=0 d2h=0 ',p.stderr),p.stderr
            assert p.stdout.strip(),p.stderr
            outputs.append(p.stdout)
        assert outputs[0]==outputs[1],outputs
if __name__=='__main__':
    check(sys.argv[1],sys.argv[2])

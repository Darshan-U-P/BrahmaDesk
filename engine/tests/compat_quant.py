"""Compare native packed weights with independent GGUF expansion on CPU and CUDA."""
import os
import subprocess
import tempfile
from pathlib import Path
import gguf
import numpy as np

rng=np.random.default_rng(100)
exe = Path(os.environ.get("EXE", Path(__file__).resolve().parents[1] / "build/phase14_cuda/Release/BhramaEngine.exe"))


def weights(kind,rows):
    width,size=gguf.GGML_QUANT_SIZES[kind]
    raw=rng.integers(0,256,(rows*256//width,size),np.uint8)
    if kind.value==39:
        raw[:,0]=rng.integers(117,123,len(raw))
    elif kind.value==15:
        raw[:,:4]=np.frombuffer(np.float32(2**-12).tobytes(),np.uint8)
        sums=raw[:,4:260].view(np.int8).reshape(-1,16,16).sum(-1).astype(np.int16)
        raw[:,260:]=sums.view(np.uint8)
    else:
        offsets={3:[0,2],6:[0],7:[0,2],10:[80,82],11:[108],13:[0,2]}
        for offset in offsets[kind.value]:
            raw[:,offset:offset+2]=np.frombuffer(np.float16(2**(-14 if kind.value==13 else -11)).tobytes(),np.uint8)
    if kind.value==15:
        ref=raw[:,4:260].view(np.int8).astype(np.float32)*2**-12
    else:
        ref=gguf.dequantize(raw,kind)
    return raw.reshape(rows,-1),ref.reshape(rows,-1)


def create(path,kind,arrays,packed):
    w=gguf.GGUFWriter(path,"qwen2")
    w.add_context_length(128)
    w.add_embedding_length(256)
    w.add_head_count(2)
    w.add_head_count_kv(2)
    w.add_feed_forward_length(256)
    w.add_block_count(1)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_tokenizer_model("gpt2")
    w.add_token_list([f"tok{i}" for i in range(64)])
    for name in ("output_norm","blk.0.attn_norm","blk.0.ffn_norm"):
        w.add_tensor(name+".weight",np.ones(256,np.float32))
    for name,(raw,ref) in arrays.items():
        w.add_tensor(name+".weight",raw if packed else ref,raw_dtype=kind if packed else None)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def run(path,device):
    trace=path.with_suffix(".bin")
    cmd=[exe,"-m",path,"-c","128","-t","2","--load-mode",device,
         "--prefill-mode","auto","--prefill-stats","--flash-kv","--flash-kv-dir",path.parent/"kv",
         "--flash-kv-vram-mb","32","--attention-backend","cuda" if device=="gpu" else "cpu"]
    p=subprocess.run(cmd,env=dict(os.environ,BHRAMA_CHECK_PREFILL=str(trace)),capture_output=True,text=True,timeout=60)
    assert p.returncode==0,p.stderr
    if device=="gpu":
        assert "max_batch=33" in p.stderr,p.stderr
    return np.fromfile(trace,np.float32)


with tempfile.TemporaryDirectory() as tmp:
    folder=Path(tmp)
    for code in (3,6,7,10,11,13,15,39):
        kind=gguf.GGMLQuantizationType(code)
        arrays={"token_embd":weights(kind,64)}
        for op in ["attn_q","attn_k","attn_v","attn_output","ffn_gate","ffn_up","ffn_down"]:
            arrays["blk.0."+op]=weights(kind,256)
        paths=[folder/f"{code}_{i}.gguf" for i in range(2)]
        for i,path in enumerate(paths):
            create(path,kind,arrays,bool(i))
        for device in ("cpu","gpu"):
            ref,out=[run(p,device) for p in paths]
            assert np.isfinite(out).all() and len(out)==8*64+127*512
            print(kind.name,device,float(abs(ref-out).max()),flush=True)
            np.testing.assert_allclose(ref,out,atol=1e-4,rtol=1e-5)


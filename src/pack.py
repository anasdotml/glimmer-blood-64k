from pathlib import Path
import json,torch,sys,struct,os,shutil
from safetensors.torch import load_file
from safetensors import safe_open
torch.set_num_threads(3)
base=Path('../champions/b16-s108000.gguf')
index=json.load(open('layout.json'))
def export(dest,kind):
    dest=Path(dest)
    tmp=dest.with_suffix('.tmp')
    ck=Path(kind)/'best.safetensors'
    params=load_file(str(ck))
    if kind in ('reuse','hybrid'):
        params={**load_file('fused/best.safetensors'),**params}
    if kind in ('mixed','pure'):
        params={**load_file('warm/best.safetensors'),**params}
    with safe_open(str(ck),framework='pt') as f:step=f.metadata()['step']
    print(kind,step,flush=True)
    extra={}
    for name in ('neo_gain','neo_mix','neo_ab'):
        if name in params:
            w=params.pop(name).float().contiguous()
            assert torch.isfinite(w).all()
            if name=='neo_mix':w[0,:9]=w[0,:9].softmax(0)
            extra[name]=w
    with base.open('rb') as src,tmp.open('wb') as dst:
        h=bytearray(src.read(max(t['header'] for t in index)+12))
        struct.pack_into('<Q',h,8,len(index)+len(extra))
        off=0
        for t in index:
            name=t['name'];struct.pack_into('<Q',h,t['header']+4,off)
            if name in params and t['dtype']=='Q4_K':
                assert name.endswith(('.k_proj.weight','.v_proj.weight'))
                struct.pack_into('<I',h,t['header'],30)
                off+=params[name].numel()*2
            else:off+=t['size']
            off+=-off%32
        for name,w in extra.items():
            h+=struct.pack('<Q',len(name))+name.encode()+struct.pack('<IQQIQ',2,w.size(1),w.size(0),0,off)
            off+=w.numel()*4
        h+=bytes(-len(h)%32)
        dst.write(h)
        for t in index:
            name=t['name'];src.seek(t['offset'])
            assert dst.tell()-len(h)==struct.unpack_from('<Q',h,t['header']+4)[0]
            if name in params:
                w=params.pop(name)
                assert list(w.shape)==t['shape'] and torch.isfinite(w).all()
                dst.write(w.to(torch.float32 if t['dtype']=='F32' else torch.bfloat16).contiguous().view(torch.uint8).numpy().tobytes())
            else:dst.write(src.read(t['size']))
            dst.write(bytes(-dst.tell()%32))
        assert not params,params.keys()
        for w in extra.values():dst.write(w.numpy().tobytes())
        assert dst.tell()==len(h)+off
    os.replace(tmp,dest)
    return step

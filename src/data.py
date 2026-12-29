import numpy as np,torch
from pathlib import Path
from safetensors.torch import save_file
torch.set_num_threads(3)
for group in range(4):
 part=0
 def emit():
    global part
    rows=[(p,y,d) for p,y,d in memory if p+16<=len(ids)]
    ix,states,positions=zip(*rows)
    out=dict(ids=torch.tensor(ids),tap=torch.stack(taps),ix=torch.tensor(ix),rejected=torch.stack(states),depth=torch.stack(positions))
    save_file(out,f'raw/s{group}{part}.safetensors')
    print(group,part,len(ids),len(ix),flush=True)
    part+=1
 with open(f'raw/cal{group}.bin','rb') as f:
    ids=[];taps=[];memory=[];expected=None
    while len(a:=np.fromfile(f,'i',4)):
        p,n,e,b=map(int,a)
        tok=np.fromfile(f,'i',n).tolist()
        if e:pred=np.fromfile(f,'i',n).tolist()
        if b:parent=np.fromfile(f,'i',n).tolist()
        tap=torch.from_numpy(np.fromfile(f,'uint16',n*9*6656)).view(torch.bfloat16).view(9,n,-1).transpose(0,1)
        if not e:
            if ids:emit()
            assert p<=len(ids)
            ids=ids[:p]+tok;taps=taps[:p]+list(tap);memory=[];expected=None
            continue
        assert p==len(ids) and (expected is None or tok[0]==expected)
        path=[0];depth=[0]
        for i in range(1,n):
            depth.append(depth[parent[i]]+1)
            if parent[i]==path[-1] and tok[i]==pred[path[-1]]:path.append(i)
        expected=pred[path[-1]]
        for i in path:ids.append(tok[i]);taps.append(tap[i])
        # After compaction only untouched, non-path suffix rows remain available.
        y=torch.zeros((16,9,6656),dtype=tap.dtype)
        d=torch.full((16,),-1)
        for i in range(len(path),n):
            if i not in path:y[i-len(path)]=tap[i];d[i-len(path)]=p+depth[i]
        memory.append((len(ids),y,d))
    emit()
    assert part==6

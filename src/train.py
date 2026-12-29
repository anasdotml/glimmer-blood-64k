import os,sys,torch,math,time,signal,json,random
from pathlib import Path
from safetensors.torch import load_file,save_file
from torch.nn import functional as F
from draft import Draft
kind=sys.argv[1]; assert kind in ['fused','prefix','memory','mixed']
root=Path(kind);root.mkdir(exist_ok=True)
assert not (root/'state.json').exists()
seed=92007
torch.manual_seed(seed);rng=random.Random(seed)
torch.set_num_threads(3)
started=time.monotonic();stop=False
def end(*args):
    global stop
    stop=True
signal.signal(signal.SIGTERM,end)
def log(event,**data):
    m=dict(event=event,kind=kind,elapsed=round(time.monotonic()-started,2),**data)
    with (root/'history.jsonl').open('a') as f:print(json.dumps(m),file=f)
    (root/'tmp.json').write_text(json.dumps(m))
    os.replace(root/'tmp.json',root/'state.json')
    print(json.dumps(m),flush=True)
def table(name):
    return torch.from_file(name+'.weight.bf16',dtype=torch.bfloat16,size=202048*6656).reshape(202048,6656).cuda()
def main():
    log('init',device=torch.cuda.get_device_name())
    m=Draft('paired.safetensors',table('token_embd'),table('output'),16,gradient_checkpointing=False,logit_chunk=80)
    m.load_state_dict(load_file('seed.safetensors'),strict=False)
    prefix=kind in ('prefix','mixed')
    m.configure('small' if prefix else 'selector_all')
    if prefix:
        for layer in m.layers:layer.self_attn.prefix=True
    if kind in ('fused','mixed'):
        m.neo_ab=torch.nn.Parameter(torch.stack([torch.ones(16),torch.zeros(16)]).cuda())
    params={k:p for k,p in m.named_parameters() if p.requires_grad}
    groups=[dict(params=[p for k,p in params.items() if 'codebook' in k],lr=8e-5),
            dict(params=[p for k,p in params.items() if 'codebook' not in k and not k.startswith('neo')],lr=5e-5 if prefix else 1.5e-5),
            dict(params=[p for k,p in params.items() if k.startswith('neo')],lr=.002)]
    for g in groups:g['peak']=g['lr']
    opt=torch.optim.AdamW(groups,weight_decay=0.0,betas=(.9,.95),eps=1e-8,fused=True)
    pools={s:sorted(Path('features').glob(s+'-*.safetensors')) for s in ['train','teacher','valid','vteacher']}
    assert all(pools.values())
    def sample(path,training):
        r=load_file(str(path));a=int(r['start']);b=len(r['ids'])-16
        ix=torch.tensor(rng.choices(range(a,b+1),k=8)) if training else torch.linspace(a,b,16).round().long()
        return m.loss(r['x'],r['ids'],ix)
    @torch.no_grad()
    def evaluate():
        m.eval();result={}
        for split in ['valid','vteacher']:
            rows=[sample(f,False)[1] for f in pools[split]]
            for k in ['accept15','first','ce']+(['proxy'] if kind=='policy' else []):
                result[split+'_'+k]=torch.stack([r[k] for r in rows]).mean().item()
        m.train()
        if not all(math.isfinite(v) for v in result.values()):raise ValueError('nonfinite validation')
        return result
    def score(r):
        perf=.35*r['valid_accept15']+.65*r['vteacher_accept15']
        if kind=='policy':return .2*perf+10*(.35*r['valid_proxy']+.65*r['vteacher_proxy'])
        if kind=='selector':return .5*perf+.5*r['replay_prefix']+.5*r['rejection_recovery']
        return perf-.1*r['vteacher_ce']
    def save(name,step,r):
        save_file({k:p.detach().to(device='cpu',dtype=torch.float32 if k.startswith('neo') or 'norm' in k or 'base_kernel' in k else torch.bfloat16).contiguous() for k,p in params.items()},str(root/'scratch.tmp'),metadata={'kind':kind,'step':str(step)})
        os.replace(root/'scratch.tmp',root/(name+'.safetensors'))
        (root/'metrics.tmp').write_text(json.dumps(dict(step=step,score=score(r),metrics=r)))
        os.replace(root/'metrics.tmp',root/(name+'.json'))
    base=evaluate();best=score(base);bstep=0;step=0;stale=0
    log('baseline',metrics=base,score=best,params=sum(p.numel() for p in params.values()),fit_files={k:len(pools[k]) for k in pools})
    until=int(sys.argv[2])
    while not stop and time.monotonic()-started<until and not Path('STOP').exists() and stale<6 and step<12000:
        step+=1
        for g in opt.param_groups:g['lr']=g['peak']*min(step/80,1.)*max(.1,1-(time.monotonic()-started)/until)*(.5**(stale//3))
        opt.zero_grad(set_to_none=True)
        if kind=='selector' and step%2:
            loss,_=replay('fit',torch.randint(len(traces['fit']['count']),(48,),device='cuda'))
        else:
            loss,_=sample(rng.choice(pools['teacher' if rng.random()<.75 else 'train']),True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True)
        opt.step()
        if step in (1,10) or step%100==0:log('progress',step=step,loss=loss.item(),norm=norm.item(),peak_mib=torch.cuda.max_memory_allocated()//1048576,best_step=bstep)
        if step in [100,500] or step%1000==0:
            r=evaluate()
            if step==100 or step==1000:save('pilot',step,r)
            if score(r)>best:
                best=score(r);bstep=step;stale=0;save('best',step,r)
            else:stale+=1
            log('validation',step=step,metrics=r,score=score(r),best_step=bstep,stale=stale)
    log('finished',step=step,best_step=bstep,stale=stale)
try:main()
except Exception as e:log('error',reason=str(e)[:500]);raise

from pathlib import Path
s=Path('draft.py').read_text().replace('if getattr(self,\'prefix\',False):','''if getattr(self,'reject',False):
            k,v=old_k[prefix_idx].transpose(1,2),old_v[prefix_idx].transpose(1,2)
        elif getattr(self,'prefix',False):''')
s=s.replace('        context = self.hidden_norm(rows)','''        def mix(raw):
            blend=(raw.float()*self.neo_mix[0,:9].softmax(0)[None,:,None]).sum(1)
            return F.rms_norm(blend,(H,),eps=1e-5)*self.neo_gain
        raw,rx,rt,depth=self.record
        rows=rows.float()+mix(raw[first:hi])
        if rx is not None:
            reject=rx.float()+mix(rt)
            rows=torch.cat([rows,reject],0)
        context=self.hidden_norm(rows.bfloat16())''').replace('        width = (min','''        if rx is not None:
            prefix_trig=self._trig(torch.cat([torch.arange(first,hi,device=device),depth.clamp_min(0).flatten()]))
        width = (min''').replace('        truth = tokens[block_pos]','''        if rx is not None:
            prefix_idx=torch.cat([prefix_idx,hi-first+torch.arange(depth.numel(),device=device).reshape_as(depth)],1)
            mask[..., -n:]=torch.where(depth[:,None,None,:]>=0,-1.5,-torch.inf)
        truth = tokens[block_pos]''')
Path('draftlocal.py').write_text(s)
s=Path('train.py').read_text().replace('from draft import','from draftlocal import')
i=s.index('    prefix=')
j=s.index('    for g in groups',i)
s=s[:i]+'''    reject=kind=='mixed'
    if reject:m.load_state_dict(load_file('warm/best.safetensors'),strict=False)
    m.configure('tiny' if reject else 'selector')
    for layer in m.layers:layer.self_attn.reject=reject
    m.neo_mix=torch.nn.Parameter(torch.zeros(1,16,device='cuda'))
    m.neo_gain=torch.nn.Parameter(torch.zeros(1,6656,device='cuda'))
    if reject:m.neo_ab=torch.nn.Parameter(torch.stack([torch.ones(16),torch.zeros(16)]).cuda())
    params={k:p for k,p in m.named_parameters() if p.requires_grad}
    groups=[dict(params=[p for k,p in params.items() if not k.startswith('neo')],lr=1e-5),
            dict(params=[m.neo_mix],lr=.015),dict(params=[m.neo_gain],lr=.005)]
    if reject:groups.append(dict(params=[m.neo_ab],lr=.001))
'''+s[j:]
i=s.index('    pools=')
j=s.index('    @torch.no_grad()',i)
s=s[:i]+'''    pools={k:sorted(Path('raw').glob('s'+g+'?.safetensors')) for k,g in zip(['train','teacher','valid','vteacher'],['0','[12]','30','31'])}
    pools['valid']=sorted(Path('raw').glob('s3[012].safetensors'))
    pools['vteacher']=sorted(Path('raw').glob('s3[345].safetensors'))
    assert all(pools.values())
    cache={}
    def sample(path,training):
        if path not in cache:
            r=load_file(str(path),device='cuda:0')
            def fc(x):return m.fc(x[:,:5,:].flatten(1))
            r['x']=fc(r['tap'])
            if reject:r['rx']=fc(r['rejected'].flatten(0,1)).unflatten(0,(-1,16))
            else:del r['rejected']
            cache[path]=r
        r=cache[path]
        ix=torch.tensor(rng.choices(range(len(r['ix'])),k=8),device='cuda') if training else torch.linspace(0,len(r['ix'])-1,16,device='cuda').round().long()
        m.record=(r['tap'],r['rx'][ix].flatten(0,1),r['rejected'][ix].flatten(0,1),r['depth'][ix]) if reject else (r['tap'],None,None,None)
        return m.loss(r['x'],r['ids'],r['ix'][ix])
'''+s[j:]
s=s.replace('step<12000','step<1800').replace('step%1000','step%200').replace("if step==100 or step==1000:save","if step==100:save").replace('stale<6','stale<4')
Path('runlocal.py').write_text(s)

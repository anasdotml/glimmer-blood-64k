"""One locked challenger, one previously sealed edit split. No score-driven reruns."""
import json,os,sys,hashlib,shutil
from pathlib import Path
D=Path(__file__).resolve().parent
P=D.parent
sys.path.insert(0,str(P/'sprint4'))
import edits
edits.D=D
edits.E=D/'audit'
from pack import export
def digest(f):
    with open(f,'rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()
def main():
    tag=sys.argv[1]
    trial=json.loads((D/'audit'/tag/'trial.json').read_text())
    assert trial['mode']=='full' and trial['correct']==trial['total']==40 and trial['tools_passed']==2
    assert edits.suite_digest()==(D/'sealed.sha256').read_text().strip()
    c=P/'bw120/candidate/llama-blood-server'
    n=D/'engine/llama-blood-server'
    draft=edits.CHAMPION
    ck=D/'audit'/tag/'checkpoint.json'
    if ck.exists():
        draft=D/'raw/locked.gguf'
        ref=json.loads(ck.read_text())
        assert str(export(draft,ref['kind']))==str(ref['step'])
    params=dict(GL_PAR='5',GL_SHARE_PACK='1',GL_PREFILL_MASK='31',GL_HOPPER='0')
    opts={k:str(v) for k,v in trial['flags'].items()}
    lock=dict(trial=tag,control=digest(c),engine=digest(n),draft=digest(draft),base=digest(edits.CHAMPION),tasks=edits.suite_digest(),params=params,extra=opts)
    f=D/'locked.json'
    if f.exists():assert json.loads(f.read_text())==lock
    else:
        with f.open('x') as out:json.dump(lock,out,indent=2)
    for name,exe,model,env in [('held-control',c,edits.CHAMPION,params),('held-neo',n,draft,{**params,**opts})]:
        r=edits.benchmark(name,'held',model,env,exe)
        assert sum(t['n'] for t in r['metrics'].values())==40
        print(name,r['metrics'],flush=True)
    if ck.exists():draft.unlink()
if __name__=='__main__':main()

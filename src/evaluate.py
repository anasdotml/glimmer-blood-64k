from benchlive import *
from pack import export
import traceback
def testneo(spec):
    tag,kind,*flags=spec.split(',')
    dest=D/'raw'/(tag+'.gguf')
    opts={}
    if kind in ('prefix','mixed','pure'):opts['NEO_PREFIX']=1
    if kind in ('mixed','pure','reuse','hybrid') and 'off' not in flags or 'rm' in flags:opts['NEO_REJECT']=1
    if 'global' in flags:opts['NEO_FULL']=1
    step=export(dest,kind)
    try:
        v=trial(tag,'engine',mode='full' if 'long' in flags else 'short',draft=dest,**opts)
        log=(D/'audit'/tag/'server.log').read_text()
        assert 'DNeo prefix=' in log
        if 'NEO_REJECT' in opts:assert re.search(r'memory used in [1-9]',log)
        (D/'audit'/tag/'checkpoint.json').write_text(json.dumps(dict(step=step,kind=kind)))
    finally:dest.unlink(missing_ok=True)
if __name__=='__main__':
    for spec in sys.argv[1:]:
        try:testneo(spec)
        except Exception:traceback.print_exc()

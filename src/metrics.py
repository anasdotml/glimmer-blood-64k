import json
from pathlib import Path
def gather():
 results={}
 for file in sorted(Path('audit').glob('*/trial.json')):
    t=json.loads(file.read_text())
    m=t['stats']
    results[t['name']]=dict(short=m['short']['tps'],long=m['long'].get('tps'),pooled=m['pooled']['tps'],ms=m['pooled']['ms'],yield_tokens=m['pooled']['yield_tokens'],correct=t['correct'],total=t['total'],tools=t['tools_passed'],peak=t['peak_mib']/1024,changed=len(t['changed']))
 return results
if __name__=='__main__':
 for k,v in sorted(gather().items(),key=lambda t:-t[1]['short']):
    print(k,*[round(x,2) if x else '-' for x in list(v.values())[:5]])

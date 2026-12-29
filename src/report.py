from metrics import *
from pathlib import Path
from statistics import median
labels={
'control':'Blood DFlash2 control','memory-tree':'Residual MoFA','reuse-long':'Rejection memory alone','fused-tree':'Fused causal head, tree',
'prefix-final':'Prefix only, step 12,000','prefix-tree':'Prefix only, step 5,000','prefix-reject':'Prefix only plus rejection memory','pure-full2':'Direct MoFA, rejection memory, full head','pure-tree2':'Direct MoFA, rejection memory, tree','clean-tree':'Direct MoFA, original attention','mixed-tree2':'Residual MoFA, prefix only, rejection memory and fused tree','hybrid-tree':'Residual MoFA, original attention, rejection memory and fused tree','fused-full':'Full causal head alone','reuse-tree':'Trained rejection memory and fused tree','reuse-baseline':'Rejection memory alone, first pass','pure-off':'Direct MoFA tree, rejection memory disabled'}
def read(file):return json.loads(Path(file).read_text())
def write():
 m=gather()
 c=m['control']
 n=m['memory-tree']
 summary=['# Glimmer 1.5 on Blood · DNeo experiments','',
 'One RTX 5090 served a single agent at a time. All experiments used the same Ora 3.1 bpw target, greedy verification, context capacity 73,728 and up to 15 proposals. Three RTX 4090s and the 5090 trained draft variants across two hosts. No H100 run or deployment took place.','',
 '## Coding and tool qualification','',
 'Each row is one fresh Blood server over HTTP. Decode throughput counts generated tokens after the first streamed burst and divides by elapsed decode time. Pooled throughput combines token counts and seconds. Prefill and tool wall time are excluded. A dash means the longer suite was skipped for that trial. Round times and yields cover the same prompts as the displayed pooled measurement, or only short prompts when the long suite was skipped. Peak device memory is sampled.','',
 '| Variant | Short tok/s | 64K tok/s | Pooled tok/s | ms/round | Tokens/round | Checks | Tool flows | Peak GiB |',
 '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for k,v in sorted(m.items(),key=lambda pair:(-bool(pair[1]['long']),-pair[1]['short'])):
    fmt=lambda x:f'{x:.1f}' if x else '—'
    summary.append(f"| [{labels[k]}](audit/{k}/trial.json) | {fmt(v['short'])} | {fmt(v['long'])} | {fmt(v['pooled']) if v['long'] else '—'} | {v['ms']:.3f} | {v['yield_tokens']:.3f} | {v['correct']}/{v['total']} | {v['tools']}/{v['total']//20} | {v['peak']:.2f} |")
 summary+=['',f"The residual MoFA checkpoint was the fastest trained challenger across both lengths. Its pooled rate was {(n['pooled']/c['pooled']-1)*100:.1f}% relative to control. It changed {n['changed']} recorded responses relative to the archived comparison, excluding speculative counters. Passing the checks does not establish identical output or equivalent general coding accuracy.",
 '',f"At the control’s {c['ms']:.3f} ms per cycle, reaching 1,000 tok/s requires {c['ms']:.3f} delivered tokens per cycle. With its observed {c['yield_tokens']:.3f} tokens, the whole cycle would have to take {c['yield_tokens']:.3f} ms. These are one-variable break-even calculations, with no extrapolation to other GPUs.",'']
 held={}
 if Path('audit/held-neo/report.json').exists():
    summary+=['## Locked evaluation on 40 module edits','', 'The [selection record](locked.json) freezes the checkpoint and challenge digest before comparison. Each task requires a tool call, a real source file lookup, and a complete Python module tested in an isolated container. The 20 short and 20 long edits are separate tasks. Speed measures code after the search, excluding the first streamed burst. Each arm ran once.','', '| Variant | Prompt | Edits passed | Searches | Code tok/s | Mean agent seconds |','|---|---|---:|---:|---:|---:|']
    for k,name in [('held-control','Control'),('held-neo','Residual MoFA')]:
        r=read(f'audit/{k}/report.json')
        assert r['digest']==read('locked.json')['tasks'] and r['split']=='held'
        d=r['metrics']
        held[k]=dict(throughput=sum(b['tokens'] for b in d.values())/sum(b['seconds'] for b in d.values()),**r)
        for length in ('short','long'):
            b=d[length]
            summary.append(f"| [{name}](audit/{k}/report.json) | {length} | {b['passed']}/{b['n']} | {b['tools']}/{b['n']} | {b['decode_tps']:.1f} | {b['wall']/b['n']:.2f} |")
    a,b=held.values()
    summary+=['',f"Pooled edit decode was {a['throughput']:.1f} tok/s for the control and {b['throughput']:.1f} for residual MoFA. The challenger lost {len(set(a['passed'])-set(b['passed']))} previously passing edits and gained {len(set(b['passed'])-set(a['passed']))}. This synthetic workload only tests focused Python edits. The reserved split has now been evaluated.",'']
 summary+=['## Training record','', '| Variant | GPU | Updates | Selected step |','|---|---|---:|---:|']
 for kind,device in [('fused','Remote 4090 A'),('prefix','Remote 4090 B'),('mixed','Local 4090'),('memory','5090'),('pure','Local 4090'),('clean','5090'),('reuse','Local 4090'),('hybrid','Local 4090')]:
    r=read(kind+'/state.json')
    assert r['event']=='finished'
    summary.append(f"| [{kind}]({kind}/history.jsonl) | {device} | {r['step']} | {r['best_step']} |")
 summary+=['','## Scope and limitations','',
 'This is a Glimmer adaptation of [DNeo](https://arxiv.org/html/2611.21925v1#S4). It starts from the existing DFlash2 assistant. The remote jobs used 2,656 training records and 1,500 teacher records with disjoint validation files. The local jobs used 24 separate synthetic coding generations from Blood, split by prompt into 18 for optimization and 6 for validation. The validation metrics in those histories refer to two groups of three prompts each. Training diagnostics from the two datasets cannot be compared directly.','',
 'The feature gate mixes residual streams entering layers 2, 14, 26, 38, 50, 1, 6, 46 and 51. Direct MoFA skips the dense encoder at inference. Its K/V projections are fitted from training activations, fine-tuned, and exported in BF16. The unused original dense weights remain in that GGUF. Residual MoFA keeps the original encoder and adds a learned channel-scaled mixture. Layer membership is fixed. The importance weights are learned.','',
 'The prefix-only path removes draft self K/V. Rejection memory reuses surviving non-path rows from the preceding verification at their original tree depths, masks them from the target, and expires them after one proposal or a request or window reset. Tree compaction can discard rejected rows. In the original-attention hybrid it skips reuse near bucket boundaries. The full causal head scores all 202,048 tokens from left to right with CUDA. The faster tree variant limits correction to the existing shortlist. These choices differ from training a complete DNeo drafter from scratch.', '',
 'The early prefix trials encountered an unused cache-slot buffer. Subsequent trials use a dedicated CUDA mask that needs no slot writes in prefix-only mode. Only completed HTTP runs enter the tables. The early local mixed-precision failure was corrected before optimization. No generated code, request traces, logs, model weights or endpoints were committed to the forms repository.', '',
 'Key sources include [training](train.py), [direct mixer](fitpure.py), [capture](trace.py), [trace preparation](data.py), [CUDA](engine/neo.cu), [Blood integration](engine/native.cpp), [draft graph](engine/native_draft.hpp), [export](pack.py), [qualification](evaluate.py), and [held evaluation](held.py).']
 Path('REPORT.md').write_text('\n'.join(summary)+'\n')
 Path('scores.json').write_text(json.dumps(dict(bench=m,edits=held),indent=2))
if __name__=='__main__':write()

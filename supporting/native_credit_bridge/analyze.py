"""Rescore saved raw token IDs, pair positive and negative judges, and summarize by held-out initialization."""
import itertools,json,hashlib,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
prog=ROOT/'run.py'
if '--retention' in sys.argv:
    prog=ROOT/'retention.py';ROOT=ROOT/'retention'
if '--stability' in sys.argv:
    prog=ROOT/'stability.py';ROOT=ROOT/'stability'
spec=json.loads((ROOT/'frozen.json').read_text())
scores=json.loads((ROOT/'confirmation.json').read_text())
assert spec['run_sha']==hashlib.sha256(prog.read_bytes()).hexdigest()
groups={'one':(0,1,2),'two':(3,4,5),'three':(6,),'yz_minus_xyz':(7,),'random':tuple(range(8,8+spec['mixes']))}
out={}
for label,cfg in spec['arms'].items():
    if cfg not in scores: continue
    ticks={}
    for step in spec['retention_steps']:
        per={}; flips={}
        for g,ks in groups.items():
            vals=[]; both=[]
            for seed in spec['seeds']:
                samples={k:[] for k in ks}
                for item in scores[cfg][str(seed)]:
                    if item['t']!=step or item['k'] not in ks:continue
                    credit=np.array(item['target']);nz=np.abs(credit)>1e-8
                    prediction=np.array(item['gen'])[:,nz]
                    correct=(prediction==np.where(credit[nz]>0,66,67))
                    assert abs(correct.mean()-item['greedy'])<1e-12
                    samples[item['k']].append(correct)
                vals.append(float(np.mean([np.mean(v) for v in samples.values()])))
                both.append(float(np.mean([np.logical_and(*v).mean() for v in samples.values()])))
            per[g]=vals;flips[g]=both
        arith=[[q['continuation_acc'] for q in ss if q['t']==step] for ss in scores[cfg].values()]
        ticks[str(step)]={'per_seed_native':per,'per_seed_correct_both_signs':flips,'mean_native':{k:float(np.mean(v)) for k,v in per.items()},'mean_both_signs':{k:float(np.mean(v)) for k,v in flips.items()},'continuation_task_acc':float(np.mean(arith))}
    out[label]=ticks
for e in ('E','EP'):
    if e not in out:continue
    for label in ('A','B','C','C_old','D','E'):
        if label==e:continue
        if label not in out:continue
        for step in spec['retention_steps']:
            t=str(step); estimates={}
            for g,ee in out[e][t]['per_seed_native'].items():
                d=np.array(ee)-out[label][t]['per_seed_native'][g]
                estimate=float(d.mean()); rng=np.random.default_rng(123)
                ci=np.quantile(d[rng.integers(len(d),size=(5000,len(d)))].mean(1),[.025,.975])
                estimates[g]={'points':estimate,'per_seed':d.tolist(),'paired_seed_percentile_95':ci.tolist()}
            out[e][t][f'difference_{label}']=estimates
(ROOT/'summary.json').write_text(json.dumps(out,indent=2))
for lab, ticks in out.items():
    print(lab,[(t, {g:round(v,3) for g,v in ticks[t]['mean_native'].items()},round(ticks[t]['continuation_task_acc'],3)) for t in ticks])

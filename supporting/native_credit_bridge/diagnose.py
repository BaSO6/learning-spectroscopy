"""Separate the signed response that flips with credit and the common native-logit offset."""
import json,itertools,sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
if '--retention' in sys.argv:root=root/'retention'
if '--stability' in sys.argv:root=root/'stability'
spec=json.loads((root/'frozen.json').read_text())
source=json.loads((root/'confirmation.json').read_text())
x,y,z=np.array(list(itertools.product((-1,1),repeat=3))).T
h=np.column_stack((np.ones(8),x,y,z,x*y,x*z,y*z,x*y*z))
summary={}
for arm,cfg in spec["arms"].items():
    if cfg not in source:continue
    out={}
    for step in [0,64]:
        metrics=[]
        for seed,records in source[cfg].items():
            maps=[];prior=[];changes=[];columns=[]
            for k in range(7):
                ss=[q for q in records if q['t']==step and q['k']==k]
                plus,minus=[np.array(next(q['f'] for q in ss if q['sgn']==s)) for s in (1,-1)]
                d=(plus-minus)/2
                prior.append(np.abs((plus+minus)/2).mean());changes.append(np.abs(d).mean())
                columns.append(h.T@d.mean(0)/(8*spec['eta']))
            T=np.array(columns).T;diag=np.diag(T[1:]);off=T[1:]-np.diag(diag)
            metrics.append(dict(seed=int(seed),abs_offset=float(np.mean(prior)),abs_response=float(np.mean(changes)),constant_from_credit=float(np.abs(T[0]).mean()),matched=float(diag.mean()),last=float(diag[-1]),cross=float(np.linalg.norm(off)/np.sqrt(7)),T=T.tolist()))
        out[str(step)]={'records':metrics,'mean':{k:np.mean([m[k] for m in metrics]) for k in metrics[0] if k not in ('seed','T')}}
    summary[arm]=out
(root/'signed_modes.json').write_text(json.dumps(summary,indent=2))
for arm,value in summary.items():print(arm,[(t,tuple(round(v,3) for v in value[t]['mean'].values())) for t in ('0','64')])

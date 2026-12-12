import sys,json,itertools,math
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
name=sys.argv[1]
p=json.loads((D/(name+('_frozen.json' if (D/(name+'_frozen.json')).exists() else '.json'))).read_text())
rs=[json.loads(f.read_text()) for f in sorted(D.glob(name+'_test*.json'))]
print('seeds', [r['seed'] for r in rs], 'which', p['which'])
def native(seed, arm, stage, subset, key):
    name=p['which'][arm]
    data=seed['groups'][name]['native']
    return np.mean([rec[key] for rec in data if rec['step']==stage and (subset=='all' or rec['name'].startswith(subset))])
def signed_p(d):
    d=np.asarray(d)
    dif=[(np.asarray(s)*d).mean() for s in itertools.product([-1,1],repeat=len(d))]
    return float(np.mean(np.array(dif)>=d.mean()-1e-12))
out={}
for stage in (0,8,64):
    out[stage]={}
    for arm in p['which']:
        out[stage][arm]={k:float(np.mean([native(r,arm,stage,k,'greedy') for r in rs])) for k in ('order1','order2','order3','legacy','novel','all')}
        out[stage][arm]['ordinary']=float(np.mean([native(r,arm,stage,'all','ordinary') for r in rs]))
        print(stage,arm,' '.join(f'{k}={v:.3f}' for k,v in out[stage][arm].items()))
    diffs=np.array([[native(r,'E',stage,'all','greedy')-native(r,a,stage,'all','greedy') for a in 'ABCD'] for r in rs])
    print('E gains over A/B/C/D on all', np.round(diffs.mean(0),3),'min',np.round(diffs.min(0),3),'P', [signed_p(d) for d in diffs.T])
(D/(name+'_summary.json')).write_text(json.dumps(dict(seeds=[r['seed'] for r in rs],groups=p['which'],results=out),indent=2))

import json,sys,itertools,numpy as np
from isotropic import activate
activate()
import cards
from pilot import *
for pfx in sys.argv[1:]:
    p=json.loads((HERE/f'{pfx}_frozen.json').read_text()); rows=[]
    axes={tuple((v>0).int().tolist()) for v in H.T};axes|={tuple(1-i for i in v) for v in list(axes)}
    boards=set()
    for name in set(p['which'].values()):
        for tab in cards.fact_tables(name):
            for v in tab:
                s=tuple(v.int().tolist());boards.update((s,tuple(1-i for i in s)))
    arr=[]
    for file in sorted(HERE.glob(f'{pfx}_test*.json')):
        d=json.loads(file.read_text()); recs=d['groups'][p['which']['E']]['native']; seed=d['seed']
        for r in recs:
            if r['step']!=0 or not r['name'].startswith('novel') or not r['name'].endswith(':1'):continue
            b=torch.tensor(r['beta']); sign=tuple(((H@b)>0).int().tolist())
            arr.append(dict(seed=seed,rule=r['name'],beta=r['beta'],axis=sign in axes,panel=sign in boards))
    print(pfx,len(arr),'axis',sum(x['axis'] for x in arr),'board',sum(x['panel'] for x in arr),'neither',sum(not x['axis'] and not x['panel'] for x in arr))
    (HERE/f'{pfx}_truth_overlap.json').write_text(json.dumps(arr,indent=1))

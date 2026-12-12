"""Check raw record cardinality and native terminal answers; identify the weakest paired contrast."""
import itertools,json,hashlib
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
sp=json.loads((p/'frozen.json').read_text());d=json.loads((p/'confirmation.json').read_text());s=json.loads((p/'summary.json').read_text())
assert sp['run_sha']==hashlib.sha256((p.parent/'stability.py').read_bytes()).hexdigest()
assert set(d)==set(sp['arms'].values()) and len(sp['seeds'])==8
assert all(len(d[c])==8 and all(len(vals)==48 for vals in d[c].values()) for c in d)
out={}
for arm in ['E','EP','C','C_old','D','A','B']:
    cfg=sp['arms'][arm];info={}
    for t in ['0','64']:
        ev=[q for v in d[cfg].values() for q in v if q['t']==int(t)]
        info[t]={'initial_original_acc':float(np.mean([q['base_ordinary_acc'] for q in ev])),'original_task_acc':float(np.mean([q['ordinary_acc'] for q in ev]))}
    if arm in ['E','EP']:
        groups=['one','two','three','yz_minus_xyz','random']
        for t in ['0','64']:
            margins={f'{a}/{g}':s[arm][t]['mean_native'][g]-s[a][t]['mean_native'][g] for a in ['A','B','C','C_old','D'] for g in groups}
            worst=min(margins,key=margins.get)
            info[t]['worst_including_prior_C']=(worst,margins[worst])
        ex=[q for q in d[cfg][str(sp['seeds'][0])] if q['k']==6 and q['t']==64]
        info['three_way_first_held_seed_first_problem_+++']=[{'sign':q['sgn'],'emitted':q['gen'][0][7],'native_H_minus_L':q['f'][0][7]} for q in ex]
    out[arm]=info
(p/'checks.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

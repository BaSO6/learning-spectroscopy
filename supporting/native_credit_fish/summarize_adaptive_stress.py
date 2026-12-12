"""Summarize hard new learning for the per-initialization selector with blockwise pairing."""
from pathlib import Path
import hashlib,json,numpy as np,itertools
D=Path(__file__).resolve().parent
plan=D/'adaptive_stress_protocol.json'
seed_rows={}
for fi in sorted(D.glob('adaptstress*.json')):
    v=json.loads(fi.read_text());seed=v['seed'];conf=D/f'adaptive_freeze{seed}.json'
    assert v['freeze']==hashlib.sha256(conf.read_bytes()).hexdigest()
    assert v['protocol']==hashlib.sha256(plan.read_bytes()).hexdigest()
    select=json.loads(conf.read_text())['selectors']
    rows={}
    for a in 'CDE':
        arr=v['groups'][select[a]]; rs=[]
        for i in (0,1):
            s={}
            for k in ('greedy','ordinary_new_accuracy','ordinary_new_nll','old_skill'):
                s[k]=np.mean([r['snapshots'][i][k] for r in arr])
            for typ in ('order1','order2','order3','novel','legacy'):
                s[typ]=np.mean([r['snapshots'][i]['greedy'] for r in arr if r['name'].startswith(typ)])
            rs.append(s)
        rows[a]=rs
    seed_rows[seed]=rows
if seed_rows:
    means={a:[{m:float(np.mean([r[a][i][m] for r in seed_rows.values()])) for m in next(iter(seed_rows.values()))[a][i]} for i in (0,1)] for a in 'CDE'}
    print('n',len(seed_rows),{a:(round(r[0]['greedy'],4),round(r[1]['greedy'],4),round(r[0]['ordinary_new_accuracy'],3),round(r[1]['ordinary_new_accuracy'],3)) for a,r in means.items()})
    (D/'adaptive_stress_summary.json').write_text(json.dumps(dict(by_seed=seed_rows,means=means),indent=1))

from pathlib import Path
import numpy as np,json,itertools
d=Path(__file__).resolve().parent
frozen=json.loads((d/'iso_frozen.json').read_text())
bits=np.array(list(itertools.product((-1,1),repeat=3)))
h=np.stack([bits[:,s].prod(-1) for s in [(0,),(1,),(2,),(0,1),(0,2),(1,2),(0,1,2)]],-1)
result={}
for sf in sorted(d.glob('stress_new*.json')):
    s=int(sf.stem[len('stress_new'):]);r=json.loads(sf.read_text())['results']
    result[s]={}
    for arm in 'CDE':
        rows=r[frozen['which'][arm]]; ps={v['name']:v for v in rows};out={}
        for i in (0,1):
            parts=[]
            for name,row in ps.items():
                if not name.endswith(':1'):continue
                inv=ps[name.split(':')[0]+':-1'];q=row['snapshots'][i];qi=inv['snapshots'][i]
                ff=np.array(q['logits']); fi=np.array(qi['logits'])
                raw=np.tile(h@np.array(row['beta']),2); mask=abs(raw)>1e-7
                common=(ff+fi)/2; signed=(ff-fi)/2
                correct=lambda t,sg:np.mean((t[mask]>0)==((sg*raw[mask])>0))
                v=dict(pair_diagnostic=correct(signed,1),forced=(correct(ff,1)+correct(fi,-1))/2,greedy=(q['greedy']+qi['greedy'])/2,mean_abs_even=np.mean(abs(common)),mean_abs_odd=np.mean(abs(signed)),normal=(q['ordinary_new_accuracy']+qi['ordinary_new_accuracy'])/2)
                parts.append(v)
            out[i]={k:float(np.mean([v[k] for v in parts])) for k in parts[0]}
        result[s][arm]=out
allm={}
for a in 'CDE':
    allm[a]=[{k:float(np.mean([result[s][a][i][k] for s in result])) for k in next(iter(result.values()))[a][i]} for i in (0,1)]
print('seeds',len(result));print(allm)
(d/'stress_audit.json').write_text(json.dumps(dict(seeds=result,means=allm),indent=2))

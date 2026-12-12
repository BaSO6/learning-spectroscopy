"""Re-score the generated token IDs and the generated eight-cell names from saved endpoints."""
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
def main():
    spec=json.loads((ROOT/'frozen.json').read_text())
    assert hashlib.sha256((ROOT/'run.py').read_bytes()).hexdigest()==spec['src']
    rs=json.loads((ROOT/'results.json').read_text())
    x,y,z=np.array(list(itertools.product((-1,1),repeat=3))).T
    H=np.stack((x,y,z,x*y,x*z,y*z,x*y*z),axis=1)
    categories={'one':(0,1,2),'two':(3,4,5),'three':(6,),'counter':(7,),'mixed':(8,9,10,11),'all':tuple(range(12))}
    summary={}
    for arm,name in spec['arms'].items():
        summary[arm]={}
        for tick in spec['t']:
            t=str(tick)
            per_seed={}
            for seed in spec['seeds']:
                pts=rs[name][str(seed)]
                per_seed[seed]={}
                for g,order in categories.items():
                    native=[];paired=[];parser=[];ordinary=[]
                    for k in order:
                        pair=[]
                        for v in (1,-1):
                            item=next(a for a in pts if a['k']==k and a['o']==v)
                            obs=item['e'][t];cred=H@np.array(item['beta'])
                            keep=np.abs(cred)>1e-6
                            good=np.array(obs['gen'])[:,keep]==np.where(cred[keep]>0,66,67)[None,:]
                            assert np.isclose(good.mean(),obs['native'])
                            assert np.isclose(np.mean(np.array(obs['code'])==44+np.arange(8)),obs['parse'])
                            pair.append(good);native.append(good.mean());parser.append(obs['parse']);ordinary.append(obs['normal'])
                        paired.append((pair[0]&pair[1]).mean())
                    per_seed[seed][g]={'native':np.mean(native),'both':np.mean(paired),'code':np.mean(parser),'ordinary':np.mean(ordinary)}
            mean={g:{k:float(np.mean([w[g][k] for w in per_seed.values()])) for k in ('native','both','code','ordinary')} for g in categories}
            summary[arm][t]=dict(mean=mean,seeds=per_seed)
    comp={}
    rng=np.random.default_rng(5547)
    for t in map(str,spec['t']):
        comp[t]={}
        for g in categories:
            vec=np.array([[summary[a][t]['seeds'][s][g]['native'] for a in 'ABCDE'] for s in spec['seeds']])
            d=vec[:,-1:]-vec[:,:-1];idx=rng.integers(len(vec),size=(10000,len(vec)))
            comp[t][g]={'difference_to_best_other_mean':float(d.mean(0).min()),'percentile_ci':np.quantile(d[idx].mean(1).min(1),[.025,.975]).tolist()}
    (ROOT/'summary.json').write_text(json.dumps({'arms':summary,'comparison':comp},indent=2))
    for a,data in summary.items():
        print(a,*[[round(z['native'],3) for z in obs['mean'].values()] for obs in data.values()],round(data['64']['mean']['all']['code'],3))
if __name__=='__main__':main()

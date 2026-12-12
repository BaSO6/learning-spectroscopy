"""Recompute ranks, seed-cluster paired differences and judge-reversal accuracy."""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
def group(name):
    if name in ('x','y','z'):return 'order1'
    if name in ('xy','xz','yz'):return 'order2'
    if name=='xyz':return 'order3'
    if name=='yz-xyz':return 'collision'
    return 'new_mixture'
def main():
    d=json.loads((ROOT/'results.json').read_text())
    seed_results={}
    for seed,run in d['runs'].items():
        seed_results[seed]={}
        for arm,key in d['protocol']['arms'].items():
            logs=run[key]['endpoints']; per={}
            for t in ('0','64'):
                for g in ('order1','order2','order3','collision','new_mixture','all'):
                    subset=[s for s in logs if g=='all' or group(s['judge'])==g]
                    per[f'{g}_{t}']=float(np.mean([s['eval'][t]['greedy'] for s in subset]))
                    per[f'{g}_binary_{t}']=float(np.mean([s['eval'][t]['binary'] for s in subset]))
            per['ordinary64']=float(np.mean([s['retained_task_accuracy'] for s in logs]))
            seed_results[seed][arm]=per
    mean={arm:{k:float(np.mean([v[arm][k] for v in seed_results.values()])) for k in list(seed_results.values())[0][arm]} for arm in d['protocol']['arms']}
    rng=np.random.default_rng(4139)
    comparisons={}
    for metric in ('all_0','all_64','order3_0','order3_64','new_mixture_0','new_mixture_64'):
        comparisons[metric]={}
        mat=np.array([[v[a][metric] for a in 'ABCDE'] for v in seed_results.values()])
        ds=mat[:,-1:]-mat[:,:4]
        idx=rng.integers(len(mat),size=(10000,len(mat)))
        simultaneous=ds[idx].mean(1).min(1)
        comparisons[metric]={'E_minus_strongest':float(ds.mean(0).min()),'paired_bootstrap_interval':np.quantile(simultaneous,[.025,.975]).tolist(),'n_seeds':len(mat)}
    o=dict(means=mean,paired=comparisons,seeds=seed_results)
    (ROOT/'summary.json').write_text(json.dumps(o,indent=2))
    print('arm | O1 O2 O3 collision mixture | repeat after 64 | ordinary')
    for a,v in mean.items():
        print(a,' '.join(f'{v[g+"_"+t]:.3f}' for t in ('0','64') for g in ('order1','order2','order3','collision','new_mixture')),f'{v["ordinary64"]:.3f}')
    print(comparisons)
if __name__=='__main__':main()

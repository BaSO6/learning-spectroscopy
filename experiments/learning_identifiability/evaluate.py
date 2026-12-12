"""Recompute outcomes from all archived conditions, including failed comparisons."""
import json, hashlib
from pathlib import Path
import numpy as np

R=Path(__file__).resolve().parent/'results'
def read(n):return json.loads((R/n).read_text())
def r2(t,p):return float(1-np.square(t-p).sum()/np.square(t-t.mean()).sum())
def nr(t,p):return float(np.linalg.norm(t-p)/np.linalg.norm(t))
def summarise():
    out={}
    cases=read('p0.json')['scores']
    out['gauge']={k:{c:{name:r[name] for name in ('initial_max_logit_difference','ordinary_final_max_logit_difference',
        'equivalent_max_logit_difference','old_credit_mae','recalibrated_credit_mae','alarm_count','forecast_relative_l2')}
        for c,r in data.items()} for k,data in cases.items()}
    p1=read('p1.json')
    out['probes']={}
    z=np.array(p1['test_targets'])
    for arm,rows in p1['arms'].items():
        scores={}
        for label,x in rows.items():
            pred=np.array(x['pred'])
            sse=np.square(pred-z).sum()
            assert np.isclose(sse,x['test_sse'])
            scores[label]=1-sse/np.square(z-z.mean(axis=0)).sum()
        out['probes'][arm]=scores
    def condition_sse(arm,method):
        return np.square(np.array(p1['arms'][arm][method]['pred'])-z).sum(axis=1)
    rng=np.random.default_rng(6302)
    paired_indices=rng.integers(0,len(z),size=(10000,len(z)))
    pairs=[('structured','learned',a,'learned') for a in ('untouched','task_only')]
    pairs.extend((a,'learned',a,'manual') for a in out['probes'])
    comparisons={}
    for a,m,b,n in pairs:
        err1,err0=condition_sse(a,m),condition_sse(b,n)
        diffs=(err0-err1)
        boot=1-err1[paired_indices].sum(axis=1)/err0[paired_indices].sum(axis=1)
        comparisons[f'{a}.{m}_over_{b}.{n}']=dict(relative_sse_reduction=float(1-err1.sum()/err0.sum()),
            conditional_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),paired_wins=int(np.sum(diffs>0)),n=len(z))
    out['probe_comparisons']=comparisons
    out['rollout']={}
    budgets=[]
    for arm in ('untouched','task_only','structured'):
        data=read('p3_'+arm+'.json')
        if arm!='untouched': budgets.append(data['token_slots_per_step'])
        vals={'lambda_hat':data['lambda_hat'],'token_slots':sum(data['token_slots_per_step'])}
        for method in ('gp','lin','no_hist'):
            raw=[rec for rec in data['episodes'] if rec['horizon']==16 and rec['method']==method]
            assert len(raw)==3 and len({row['ep'] for row in raw})==3
            yt=np.array([row['own_start_true'] for row in raw]);yp=np.array([row['own_start_pred'] for row in raw])
            vals[method]={'own_start_r2':r2(yt,yp),'by_ep_r2':[r2(t,p) for t,p in zip(yt,yp)],
                'by_ep_full_rel':[row['full_rel_l2'] for row in raw],
                'mean_full_rel':float(np.mean([row['full_rel_l2'] for row in raw])),
                'archival_r2':data['horizons']['16'][method]['unseen_probe_R2']}
        out['rollout'][arm]=vals
    assert budgets[0]==budgets[1]
    key=read('p2_key.json')
    assert hashlib.sha256(json.dumps(key,sort_keys=True,separators=(',',':')).encode()).hexdigest()==read('p2_commit.json')['sha256']
    manifest=read('p2_freeze_receipt.json')
    for f in ('p2_frozen.json','p2_library.json','p2_support.json','p2_commit.json'):
        assert hashlib.sha256((R/f).read_bytes()).hexdigest()==manifest[f]
    frozen=read('p2_frozen.json'); actual=read('p2_future_private.json')
    assert set(actual)==set(frozen)==set(key['specs'])
    out['blind']={}
    for mode in ('equal','varied'):
        scored=[]
        for token, (m,truth) in key['specs'].items():
            if mode!=m:continue
            rec=frozen[token]; selected=[json.loads(s) for s in rec['selected']]
            errors={field:nr(np.array(actual[token][field]),np.array(rec['prediction'][field]))
                    for field in ('coordinates','readouts')}
            scored.append(dict(correct_set=truth in selected,unique=len(selected)==1 and truth in selected,
                normalization_unique=len({v[2] for v in selected})==1,number_compatible=len(selected),**errors))
        out['blind'][mode]=dict(n=len(scored),contains_truth=sum(s['correct_set'] for s in scored),
            uniquely_correct=sum(s['unique'] for s in scored),normalization_unique=sum(s['normalization_unique'] for s in scored),
            compatible_counts=[s['number_compatible'] for s in scored],
            median_forecast_rel={field:float(np.median([s[field] for s in scored])) for field in ('coordinates','readouts')})
    (R/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':
    summarise()

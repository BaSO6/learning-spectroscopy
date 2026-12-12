"""Post-reveal replay via optimizer.step in float64 and paired design sensitivity."""
import collections
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'observer'))
import shared
from cases import EPISODES, LAWS, QUERIES, objective, transform
from score import bins, crossed_ci, enrich, read_rows


def cast(b):
    return {k:v.double() if v.dtype.is_floating_point else v for k,v in b.items()}


def train(start,batch,obj):
    theta=torch.nn.Parameter(start.clone())
    opt=torch.optim.SGD([theta],lr=.35)
    obj(theta,batch).backward()
    opt.step()
    return theta.detach()-start


def ci_contrast(rows):
    cells=collections.defaultdict(dict)
    for r in rows:
        p=r['p']
        i,e=r['init'],r['episode']
        vals=cells[i,e].setdefault(r['arm'],[])
        vals.append([abs(p['d_only'][0]-r['rho'])-abs(p['rho']-r['rho']),
                     abs(p['rho']-r['rho']),int(r['report_ok'])])
    grid=np.array([[np.mean(cells[i,e]['prospective'],axis=0)-np.mean(cells[i,e]['posthoc'],axis=0)
                   for e in EPISODES] for i in shared.INITS])
    rng=np.random.default_rng(831097)
    ii=rng.integers(5,size=(2000,5)); ee=rng.integers(12,size=(2000,12))
    sim=grid[ii[:,:,None],ee[:,None,:]].mean(axis=(1,2))
    return {name:{'diff':float(grid[:,:,j].mean()),'ci95':np.quantile(sim[:,j],[.025,.975]).tolist()}
            for j,name in enumerate(['rho_incremental_value','rho_mae','semantic_accuracy'])}


def verify():
    files=json.loads((HERE/'prediction-seals.json').read_text())
    truth=read_rows(HERE/'truth.jsonl')
    allmain=enrich([r for r in truth if r['d'] is not None],read_rows(ROOT/files['main_predictions']))
    main=[r for r in allmain if any(r['d'])]
    by_key={(r['arm'],r['init'],r['episode'],r['law'],r['query']):r for r in truth}
    assert len(by_key)==2*5*12*5*8
    err=np.zeros(2); mismatches=0; clean_actual={}
    for arm in ['posthoc','prospective']:
        for init in shared.INITS:
            for ep in EPISODES:
                origin=shared.start(init,ep,arm).double()
                data=cast(shared.make_batch(ep))
                clean=cast(shared.make_batch(ep+67000000))
                for law in LAWS:
                    loss=objective(law,data)
                    u=train(origin,data,loss)
                    cl=(shared.numeric(origin+u,clean['x'])[0].argmax(-1)==clean['y']).double().mean().item()
                    clean_actual.setdefault(arm+'|'+law,[]).append(cl)
                    for q in QUERIES:
                        v=train(origin,transform(q,data),loss)
                        rho=float(torch.linalg.norm(v-u)/(torch.linalg.norm(u)+1e-8))
                        cos=float(F.cosine_similarity(v,u,dim=0,eps=1e-8).clamp(-1,1))
                        r=by_key[arm,init,ep,law,q]
                        assert cl==r['ordinary_accuracy']
                        err=np.maximum(err,[abs(rho-r['rho']),abs(cos-r['cosine'])])
                        mismatches+=bins(rho,cos)!=bins(r['rho'],r['cosine'])
    assert max(err)<2.e-5 and mismatches==0
    gain={}
    for arm in ['posthoc','prospective']:
        a=[r for r in main if r['arm']==arm]
        gain[arm]={'dedup_equivalent':crossed_ci([r for r in a if not r['equiv_copy']]),
                   'full_panel':crossed_ci(a)}
    out={'replayed_rows':len(truth),'distinct_episodes':12,'initialization_centers':5,
         'float64_independent_optimizer_step_max_rho_error':float(err[0]),
         'float64_independent_optimizer_step_max_cosine_error':float(err[1]),
         'semantic_bin_mismatches':mismatches,'clean_accuracy':{k:float(np.mean(v)) for k,v in clean_actual.items()},
         'arm_difference_prospective_minus_posthoc':ci_contrast(main),
         'deduplicated_difference':ci_contrast([r for r in main if not r['equiv_copy']]),
         'incremental_gains':gain}
    with (HERE/'verification.json').open('x') as f:
        json.dump(out,f,indent=2)
        f.write('\n')
    print(err,mismatches,out['arm_difference_prospective_minus_posthoc'])

if __name__=='__main__':
    torch.set_num_threads(1)
    verify()

"""Public diagnostic identification. No access to the secret trainer, rewards or test states."""
import sys
import numpy as np
from scipy.optimize import minimize_scalar
import torch
from protocol import DATA, ARMS, ETA, load, save, sha, design, inputs, features
from policy import Policy

def fit(x,y):
    scale=np.linalg.norm(x,axis=0)
    assert np.all(scale>0)
    xn=x/scale
    return np.linalg.solve(xn.T@xn+1e-8*np.eye(x.shape[1]),xn.T@y)/scale

def identify(arm):
    src=DATA/'public'/f'{arm}.json'
    records=load(src)
    p=Policy(arm)
    assert p.start_hash==records['start']
    design_rows=[]
    observed=[]
    calibrations=[]
    for ep,(record,) in enumerate(records['single']):
        p.set(p.base)
        rows=design(ep,0,'single')
        acts=record['actions']
        k=p.unit_columns(rows,acts)
        phi=features(inputs(rows,acts))
        design_rows.append(k@phi)
        observed.extend(record['response'])
        calibrations.append(dict(k=k.tolist(),features=phi.tolist()))
    x=np.vstack(design_rows)
    y=np.array(observed)
    coef=fit(x,y)
    linear=fit(x[:,:3],y)
    # Cache the two newly computed gradients. The first predicted step is
    # independent of momentum when effective one-step credit is held fixed.
    cached=[]
    for ep,records2 in enumerate(records['pair']):
        p.set(p.base)
        steps=[]
        for t,rec in enumerate(records2):
            rows=design(ep,t,'pair')
            acts=rec['actions']
            b=features(inputs(rows,acts))@coef
            d=ETA*p.gradient(rows,acts,b)
            steps.append(d)
            if t==0:
                p.set(p.base+d)
        cached.append((*steps, np.array(records2[-1]['response'])))
    losses={}
    def objective(lam):
        errors=[]
        for d0,d1,target in cached:
            p.set((p.base+d0)+(lam*d0+d1))
            errors.extend(p.read('support')-np.array(records['baseline'])-target)
        val=float(np.mean(np.square(errors)))
        losses[str(lam)]=val
        return val
    coarse=np.linspace(0,.95,11)
    idx=int(np.argmin([objective(float(l)) for l in coarse]))
    refined=minimize_scalar(objective,bounds=(coarse[max(0,idx-1)],coarse[min(len(coarse)-1,idx+1)]),
                            method='bounded',options={'xatol':0.0003})
    lam=min(map(float,losses),key=lambda l:losses[str(l)])
    out=dict(arm=arm,start=p.start_hash,eta=ETA,fit=coef.tolist(),linear=linear.tolist(),momentum=lam,
             support_sha=sha(src),momentum_losses=losses,rank=int(np.linalg.matrix_rank(x)),
             singular=np.linalg.svd(x,compute_uv=False).tolist(),calibration=calibrations)
    save(DATA/'frozen'/f'{arm}.json',out)
    print(arm,'fit frozen',flush=True)

if __name__=='__main__':
    if sys.argv[1]=='freeze':
        receipt=DATA/'laws_frozen.json'
        if receipt.exists():
            raise RuntimeError('already frozen')
        save(receipt,{a:sha(DATA/'frozen'/f'{a}.json') for a in ARMS})
    else:
        identify(sys.argv[1])

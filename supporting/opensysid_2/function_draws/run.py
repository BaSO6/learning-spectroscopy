"""Predict responses of held-out random sampling functions with frozen corpus and readers."""
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/"main"))
import model
sys.path.insert(0,str(BASE/"observer"))
from evaluate import add_features, product

SEEDS=range(703810,703816)
EPISODES=range(101621000,101621008)
LAWS=12

def policy_gradient(theta,x,surface,beta_action):
    margin=model.logits(theta,x)
    y=model.labels(x)
    difficulty=(-(2*y-1)*margin).tanh()
    ak,dk=torch.linspace(-1,1,6),torch.linspace(-1,1,5)
    ka=(-(beta_action[:,None]-ak).square()/(2*.34**2)).exp()
    kd=(-(difficulty[:,:,None]-dk).square()/(2*.41**2)).exp()
    ka=ka/ka.square().sum(-1,keepdim=True).sqrt()
    kd=kd/kd.square().sum(-1,keepdim=True).sqrt()
    coef=(ka[:,:,None]*surface).sum(1)
    pref=(kd*coef[:,None,:]).sum(2)
    weights=(1.25*pref).softmax(1)*x.shape[1]
    return model.core.numeric_gradient(theta,x,y,weights)


def make_data():
    design=json.loads((BASE/"main/design.json").read_text())
    count=torch.tensor(design["frequencies"],dtype=torch.float)
    rules=torch.randn(LAWS,6,5,generator=model.core.gen(6912735))
    out={};probes=model.PROBES
    with torch.no_grad():
        for i in SEEDS:
            rows=list(itertools.product([i],EPISODES,range(LAWS)))
            ids=[(s,e,0,2) for s,e,l in rows]
            origin,bank,beta,actions,_,task,_=model.sample_state(ids)
            surfaces=rules[[l for s,e,l in rows]]
            for arm in ("A","B","C"):
                theta=model.prepare(origin,arm,count)
                for t,x in enumerate(bank):
                    batch=model.transform(x,task)
                    if t<4:
                        grad=policy_gradient(theta,batch,surfaces,actions[:,t])
                        theta=model.core.old.train_step(theta,batch,beta,False)-.20*grad
                    else:
                        theta=model.core.old.train_step(theta,batch,beta,True)
                z=model.logits(theta,probes)
                future=[]
                for action in model.ACTIONS:
                    update=policy_gradient(theta,model.AUDIT_X.expand(len(theta),-1,-1),surfaces,
                                           action.expand(len(theta)))
                    future.append(model.logits(theta-.40*update,probes[:4])-z[:,:4])
                values=dict(z=z,curve=torch.stack(future,1))
                for name,v in values.items():
                    out.setdefault(arm+"_"+name,[]).append(v.numpy().reshape(len(EPISODES),LAWS,-1))
    save={k:np.stack(v) for k,v in out.items()}
    save["surfaces"]=rules.numpy()
    return save


def predict(data):
    r=np.load(BASE/"observer/readers.npz")
    for arm in ("A","B","C"):
        z=data[arm+"_z"]
        for target in ("curve","curve_ref"):
            p=f"{arm}/{target}/z/"
            x=(z.reshape(-1,8)-r[p+"mu"])/r[p+"sd"]
            f=add_features(x,r[p+"projection"])-r[p+"fmean"]
            y=product(f,r[p+"coef"])+r[p+"ym"]
            data[f"{arm}_pred_{target}"]=y.reshape(*z.shape[:3],36)


def score(data):
    rng=np.random.default_rng(71413)
    weights=[]
    for n in (len(SEEDS),len(EPISODES),LAWS):
        weights.append(np.vstack([np.full(n,1/n),rng.multinomial(n,np.full(n,1/n),2000)/n]))
    wi,we,wl=weights
    def risks(v):
        result,center=[],[]
        for idx in np.array_split(np.arange(len(wi)),64):
            mean=np.einsum("bl,ijlk->bijk",wl[idx],v,optimize=False)
            msq=np.einsum("bl,ijl->bij",wl[idx],np.square(v).mean(-1),optimize=False)
            w=wi[idx,:,None]*we[idx,None,:]
            result.extend((w*msq).sum((1,2)))
            center.extend((w*(msq-np.square(mean).mean(-1))).sum((1,2)))
        return np.asarray(result),np.asarray(center)
    def row(x,alpha=.05):
        return [float(x[0]),*np.quantile(x[1:],[alpha/2,1-alpha/2]).tolist()]
    base=data["A_curve"].astype(float)
    _,energy=risks(base)
    scores={}; summary={}
    for arm in ("A","B","C"):
        for target in ("curve","curve_ref"):
            actual=base if target=="curve_ref" else data[arm+"_curve"].astype(float)
            mse,cmse=risks(actual-data[f"{arm}_pred_{target}"])
            _,signal=risks(actual) if target=="curve" else (0,energy)
            scores[arm,target]=mse,cmse
            summary[f"{arm}/{target}"]={"mse":row(mse),"centered_mse":row(cmse),"rule_centered_skill":row(1-cmse/signal)}
    diffs={}
    for ctrl in ("A","B"):
        a,b=scores[ctrl,"curve_ref"];c,d=scores["C","curve_ref"]
        diffs[ctrl]=dict(mse_reduction=row(a-c,.025),centered_mse_reduction=row(b-d,.025),
                         relative_centered_reduction=row(1-d/b,.025))
    passed=all(v["centered_mse_reduction"][1]>0 for v in diffs.values()) and summary["C/curve_ref"]["rule_centered_skill"][1]>0
    return dict(shape=[len(SEEDS),len(EPISODES),LAWS],mse_in_squared_logit=True,summary=summary,common_target_advantage=diffs,
                interval_order="estimate, lower, upper",gate=bool(passed))


if __name__=="__main__":
    receipt={str(p.relative_to(BASE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
             [HERE/"protocol.md",Path(__file__),BASE/"main/design.json",BASE/"observer/readers.npz"]}
    (HERE/"seal.json").write_text(json.dumps(receipt,indent=2))
    values=make_data()
    predict(values)
    np.savez_compressed(HERE/"traces.npz",**values)
    result=score(values)
    (HERE/"results.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result["common_target_advantage"]))

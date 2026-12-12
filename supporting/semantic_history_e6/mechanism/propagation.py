"""Propagate small changes in the preparation corpus to the final semantic log loss."""
from pathlib import Path
import itertools
import json
import sys

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
import core
from teacher import data as td
from geometry import hull_distance

CENTERS = [5804700 + 1231*i for i in range(4)]
EPISODES = [97202601 + 941*i for i in range(8)]


def response(theta, assets):
    probe = core.old.probes().to(theta)
    w = theta[:,:24].reshape(-1,4,6)
    h = torch.tanh(probe @ w.transpose(1,2) + theta[:,None,24:28])
    values = (h * theta[:,None,28:]).sum(-1)
    raw = (values - assets["reference"]) @ assets["semantic_matrix"]
    prev = torch.full_like(raw, core.BOS, dtype=torch.long)
    for pos in range(3):
        logits = core.word_logits(raw, prev, pos, assets)
        prev = logits.argmax(-1)
    return logits[:,:,7] - logits[:,:,6]


def empirical(arm, assets, init, eps):
    if arm.startswith("D_"):
        x,y = td.preparation(arm, [init]*len(eps),eps,split="test")
    else:
        x,y = assets["qa_x"], assets["qa_y"]
        if arm in ("C", "C_shuffled"):
            counts = assets["qweight"].round().long()
            assert counts.sum()==core.N and torch.equal(counts.double(),assets["qweight"])
            ids = torch.arange(len(x)).repeat_interleave(counts)
            x,y=x[ids],y[ids]
            if arm=="C_shuffled":
                y=y[torch.randperm(len(y),generator=core.gen(516149))]
        x=x.expand(len(eps),-1,-1)
        y=y.expand(len(eps),-1)
    return x.double(), y.double()


def contrast(state, tasks, beta, regime, left, right, alpha, assets):
    def prepare(theta):
        g0=core.numeric_gradient(theta,*left)
        g1=core.numeric_gradient(theta,*right)
        return core.SFT_LR*((1-alpha)*g0+alpha*g1)
    if regime=="pre":
        for _ in range(4):
            state = state-prepare(state)
    for t in range(4):
        extra=prepare(state) if regime=="mixed" else 0
        state=core.old.train_step(state,tasks[t],beta,False)-extra
    for x in tasks[4:]:
        state=core.old.train_step(state,x,beta,True)
    score=response(state,assets)
    return F.binary_cross_entropy_with_logits(score,(beta>.5).to(score),reduction="none").mean(1)


def audit_center(init, assets):
    eps = np.repeat(EPISODES,8).tolist()
    original = torch.stack([core.initial(init,e) for e in EPISODES]).double()
    states = original.repeat_interleave(8,0)
    xs=core.bank(EPISODES).double().repeat_interleave(8,1)
    bits=torch.tensor(list(itertools.product([0,1],repeat=3)),dtype=torch.bool)
    beta=[]
    for e in EPISODES:
        v=torch.rand((4,3),generator=core.gen(init+e),dtype=torch.float64)*.49+.005
        low=torch.cat([v,v.flip([0])],0)
        beta.append(torch.where(bits,1-low,low))
    b=torch.cat(beta)
    designs={arm:empirical(arm,assets,init,eps) for arm in ("B","C","C_shuffled",*td.ARMS)}
    out={}
    for regime in ("pre","mixed"):
        for lhs,rhs in (("B","C"),("D_base","D_raw"),("D_shuffle","D_raw"),("C_shuffled","C")):
            def run(alpha):
                return contrast(states,xs,b,regime,designs[lhs],designs[rhs],alpha,assets)
            a=torch.zeros((len(states),1),dtype=torch.float64,requires_grad=True)
            start=run(a)
            deriv,=torch.autograd.grad(start.sum(),a)
            with torch.no_grad():
                change=run(1)-start.detach()
                eps_fd=1e-4
                numerical=(run(eps_fd)-run(-eps_fd))/(2*eps_fd)
            out[f"{regime}/{rhs}_minus_{lhs}"]={
                "observed":change.reshape(-1,8).mean(1).tolist(),
                "tangent":deriv.reshape(-1,8).mean(1).tolist(),
                "max_fd_error":float((deriv.flatten()-numerical).abs().max())}
    bounds=[]
    for theta in original:
        x,y=assets["qa_x"],assets["qa_y"]
        state=theta.expand(len(x),-1)
        vertices=(-4*core.SFT_LR*core.numeric_gradient(state,x[:,None,:],y[:,None])).numpy()
        target=assets["delta"].numpy()
        lo,hi=hull_distance(vertices,target)
        normal=-4*core.SFT_LR*core.numeric_gradient(theta[None],assets["normal_x"],assets["normal_y"])[0].numpy()
        lo_e,hi_e=hull_distance(vertices,target+normal)
        bounds.append(dict(lower=lo,upper=hi,relative_lower=lo/np.linalg.norm(target),
                           relative_upper=hi/np.linalg.norm(target),normal_plus_delta_lower=lo_e,
                           normal_plus_delta_upper=hi_e))
    return out,bounds


def main():
    src=torch.load(BASE/"design.pt",weights_only=True)
    assets={k:(v.double() if torch.is_tensor(v) else v) for k,v in src.items()}
    records, certificates=zip(*(audit_center(i,assets) for i in CENTERS))
    rng=np.random.default_rng(250921)
    wi=rng.multinomial(4,[.25]*4,1800)[:,:,None]
    we=rng.multinomial(8,[.125]*8,1800)[:,None,:]
    summary={}
    for k in records[0]:
        delta=np.array([rec[k]["observed"] for rec in records])
        tangent=np.array([rec[k]["tangent"] for rec in records])
        summary[k]=dict(actual_mean=float(delta.mean()),actual_ci95=np.quantile((wi*we*delta).sum((1,2))/32,[.025,.975]).tolist(),
                        tangent_mean=float(tangent.mean()),mean_linearization_error=float(abs(tangent-delta).mean()),
                        max_fd_error=max(rec[k]["max_fd_error"] for rec in records))
    assert max(r["max_fd_error"] for r in summary.values())<1e-5
    cb={k:[float(t[k]) for group in certificates for t in group] for k in certificates[0][0]}
    result=dict(centers=CENTERS,episodes=EPISODES,suffix_steps=64,records=records,summary=summary,
                hull=cb,delta_norm=float(torch.linalg.norm(assets["delta"])))
    (HERE/"propagation.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(summary)
    print({k:np.mean(v) for k,v in cb.items()})


if __name__=="__main__":
    main()

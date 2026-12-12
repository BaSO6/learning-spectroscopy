"""Controlled response experiment with ordinary SFT preparation and actual future gradient updates."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"semantic_history_e6"))
import core

torch.set_num_threads(1)
ACTIONS=torch.linspace(-1,1,9)
PROBES=core.old.probes()[:8]
ASSETS=torch.load(HERE.parents[1]/"semantic_history_e6/design.pt",weights_only=True)
PRE_X,PRE_Y=core.make_normal()
OBS_X,OBS_Y,QUESTIONS=core.make_questions()


def logits(theta,x):
    weights=theta[:,:24].reshape(-1,4,6)
    h=(x@weights.transpose(1,2)+theta[:,None,24:28]).tanh()
    return (h*theta[:,None,28:]).sum(-1)


def transform(x,task):
    # Three distinct generative rules for class-conditioned observations.
    altered=x.clone()
    form=task.to(x)
    altered[...,0]=x[...,0]+(form==1)[:,None]*(.85*x[...,2]+.30*x[...,4])
    altered[...,0]+= (form==2)[:,None]*(1.05*torch.tanh(x[...,2]*x[...,3])+.50*x[...,4])
    altered[...,3]+=(form==2)[:,None]*.35*x[...,1].abs()
    return altered


def sample_state(rows):
    # The 68 true batches are cached once per episode; task warp is applied at read time.
    seeds, eps, fam, task = zip(*rows)
    unique, inv=np.unique(eps,return_inverse=True)
    x = core.bank([int(e) for e in unique])[:,torch.from_numpy(inv)]
    origin=torch.stack([core.initial(int(i),int(e)) for i,e in zip(seeds,eps)])
    beta=torch.stack([torch.rand(3,generator=core.gen(int(e)*379+13411)) for e in eps])
    a_early=torch.stack([torch.rand(4,generator=core.gen(int(e)*757+6741))*1.8-.9 for e in eps])
    return origin,x,beta,a_early,torch.tensor(fam),torch.tensor(task),list(eps)


def subset(state, ix):
    origin,x,beta,a,family,task,eps=state
    return origin[ix],x[:,ix],beta[ix],a[ix],family[ix],task[ix],[eps[i] for i in ix]


def pairs(n, seed, episodes):
    rng=np.random.default_rng(seed)
    return [(int(i),int(e),int(f),int(t)) for i,e,f,t in
            zip(rng.integers(seed+900,seed+960,n),rng.choice(episodes,size=n),rng.integers(2,size=n),rng.integers(2,size=n))]


def labels(x):
    return (torch.arange(x.shape[-2])//2%2).to(x)


def update(theta,m,x,beta,a,family):
    # A family specifies its data or optimizer rule. Importance weights depend on
    # current margins; the gradient is taken for the sampled/reweighted CE, with
    # those probabilities fixed at the current state (no score-gradient term).
    y=labels(x)
    sign=2*y-1
    difficulty=-(logits(theta,x)*sign)
    aa=a[:,None]
    gain=.6+.8*beta[:,0,None]
    lin=1+.65*aa*gain*sign
    smooth=(2.5*aa*gain*torch.tanh(difficulty)+.55*(beta[:,1,None]-.5)*sign).softmax(1)*x.shape[1]
    weight=torch.where((family==1)[:,None],smooth,lin)
    if (family==2).any():
        # Genuine thresholded sample selection; small exploration mass preserves support.
        hard=.06+(difficulty > (-.8+1.8*aa*gain)).to(x)
        weight=torch.where((family==2)[:,None],hard/hard.mean(1,keepdim=True),weight)
    grad=core.numeric_gradient(theta,x,y,weight)
    if (family==3).any():
        # Continuous trust/saturation, slow history state and diagonal preconditioning.
        scaling=.22+m.abs().sqrt()
        proposal=(.7*grad+.3*m)/scaling
        bound=.16+.65*(aa+1)/2
        transformed=bound*(proposal/bound).tanh()
        grad=torch.where((family==3)[:,None],transformed,grad)
    return grad


def prepare(theta,arm,counts):
    px,py=(PRE_X,PRE_Y) if arm=="A" else (OBS_X,OBS_Y)
    wt=counts if arm=="C" else None
    for _ in range(4):
        theta=theta-.28*core.numeric_gradient(theta,px,py,wt)
    return theta


def states(state, arm, counts, keep=False):
    origin,x,beta,a,family,task,eps=state
    theta=prepare(origin,arm,counts)
    m=torch.zeros_like(origin)
    hist=[]
    for t in range(68):
        batch=transform(x[t],task)
        if t<4:
            common=core.old.train_step(theta,batch,beta,False)
            extra=update(theta,m,batch,beta,a[:,t],family)
            nxt=common-.20*extra
        else:
            nxt=core.old.train_step(theta,batch,beta,True)
        m=.96*m+.04*((theta-nxt)/(.35 if t<4 else .08))
        theta=nxt
        if t==67 or (keep and t in (3,35)):
            hist.append(logits(theta,PROBES))
    return theta,m,torch.stack(hist,dim=1)


AUDIT_X=core.old.shared.make_batch(34020383)["x"]
def responses(theta,m,state,actions=ACTIONS):
    origin,x,beta,early,family,task,eps=state
    n=len(theta)
    na=len(actions)
    tiled=lambda v:v.repeat_interleave(na,0)
    th=tiled(theta)
    # The same physical intervention batch and query probes for ALL hidden tasks/histories.
    batch=AUDIT_X.expand(n*na,-1,-1)
    grad=update(th,tiled(m),batch,tiled(beta),actions.repeat(n),tiled(family))
    moved=th-.40*grad
    return (logits(moved,PROBES[:4])-logits(th,PROBES[:4])).reshape(n,na,4)


def checks(theta,state):
    _,_,beta,_,_,task,eps=state
    batch=torch.stack([core.old.shared.make_batch(7_700_000_000+int(e))["x"] for e in eps])
    margins=logits(theta,transform(batch,task))
    labels_=labels(batch).bool()[None,:]
    acc=((margins>0)==labels_).float().mean(1)
    ce=F.binary_cross_entropy_with_logits(margins,labels_.to(margins).expand_as(margins),reduction="none").mean(1)
    native=core.sentence_nll(theta,beta,ASSETS).mean(1)
    return acc,ce,native

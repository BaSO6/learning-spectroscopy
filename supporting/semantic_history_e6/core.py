"""E6: common 32-parameter numeric core, ordinary CE, and frozen native word head."""
import importlib.util
from pathlib import Path

import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("e6_e5base",HERE.parent/"semantic_history_e5/continuous/run.py")
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
initial,bank,observe,ordinary=old.initial,old.bank,old.observe,old.ordinary
gen=old.gen
N=96
SFT_LR=.28
VOCAB=("〈终〉","〈始〉","伙伴距离","隐藏能量","类别权重","程度","较弱","较强","。")
EOS,BOS=0,1
LENGTH=5


def numeric_gradient(theta,x,y,weight=None):
    if x.ndim==2:
        x=x[None].expand(len(theta),-1,-1)
    w,bias,v=theta[:,:24].reshape(-1,4,6),theta[:,24:28],theta[:,28:]
    h=(x@w.transpose(1,2)+bias[:,None]).tanh()
    err=(h*v[:,None]).sum(-1).sigmoid()-y
    if weight is not None:
        err=err*weight
    hidden=(err[:,:,None]*v[:,None])*(1-h.square())
    dw=hidden.transpose(1,2)@x/x.shape[1]
    return torch.cat((dw.flatten(1),hidden.mean(1),(err[:,:,None]*h).mean(1)),dim=1)


def make_normal():
    batches=[old.shared.make_batch(811301+i) for i in range(3)]
    return torch.cat([d["x"] for d in batches]),torch.cat([d["y"] for d in batches]).float()


def make_questions():
    g=gen(811311)
    xs=[];ys=[];records=[]
    for k in range(3):
        v=torch.randn(32,6,generator=g)
        a,b=v[:,:3],v[:,3:]
        if k==0: qty=(a-b).square().sum(1)
        if k==1: qty=v.square().mean(1)
        if k==2: qty=v[:,1]-v[:,4]
        threshold=float(qty.median())
        high=(qty>threshold).float()
        encoding=v.roll(k,dims=1).clone()
        encoding[:,(k+2)%6]+=.85
        xs.append(encoding);ys.append(high)
        records.extend(dict(property=k,vignette=row.tolist(),quantity=float(s),cutoff=threshold,
                       target=int(h)) for row,s,h in zip(v,qty,high))
    return torch.cat(xs),torch.cat(ys),records


def counts_from_q(q):
    """Integer empirical distribution of exactly 96 examples, stable remainder ties."""
    desired=N*q.detach().double()/q.detach().double().sum()
    freq=desired.floor().long()
    top=torch.argsort(desired-freq,descending=True,stable=True)
    freq[top[:N-int(freq.sum())]]+=1
    return freq


def simulate(theta,xs,beta,schedule,arm,assets,preparation=None):
    assert schedule in ("pre","mixed") and xs.shape[:2]==(68,len(theta))
    weight=None
    if arm in ("A","E"):
        x,y=assets["normal_x"],assets["normal_y"]
    elif arm in ("B","C"):
        x,y=assets["qa_x"],assets["qa_y"]
        if arm=="C": weight=assets["qweight"]
    else:
        if preparation is None: raise ValueError("Required numeric CE examples")
        x,y=preparation
    state=theta+assets["delta"] if arm=="E" else theta
    if schedule=="pre":
        for _ in range(4):
            state=state-SFT_LR*numeric_gradient(state,x,y,weight)
    for i in range(4):
        if schedule=="mixed":
            extra=SFT_LR*numeric_gradient(state,x,y,weight)
        state=old.train_step(state,xs[i],beta,False)
        if schedule=="mixed": state=state-extra
    first=state
    for i in range(4,68):
        state=old.train_step(state,xs[i],beta,True)
    return {0:first,64:state}


def answer_words(bits):
    prop=torch.arange(2,5)[None].expand(len(bits),-1)
    return torch.stack((prop,torch.full_like(prop,5),6+bits.long(),torch.full_like(prop,8),torch.zeros_like(prop)),dim=-1)


def expected_words(beta): return answer_words(beta>.5)


def polarity(theta,assets):
    return (observe(theta)-assets["reference"])@assets["semantic_matrix"]


def word_logits(raw,previous,pos,assets):
    w=assets["language"]
    return w[pos,0][None,None]+w[pos,1:4][None]+w[pos,4][None,None]*raw[:,:,None]+w[pos,5:][previous]


def native(theta,assets):
    raw=polarity(theta,assets)
    previous=torch.full_like(raw,BOS,dtype=torch.long)
    words=[]
    for pos in range(LENGTH):
        logits=word_logits(raw,previous,pos,assets)
        if pos==2: prob=logits[:,:,[6,7]].softmax(-1)[:,:,1]
        previous=logits.argmax(-1)
        words.append(previous)
    return dict(words=torch.stack(words,-1),prob_high=prob,raw=raw)


def sentence_nll(theta,beta,assets):
    raw=polarity(theta,assets)
    target=expected_words(beta)
    previous=torch.full_like(target[:,:,0],BOS)
    losses=[]
    for pos in range(LENGTH):
        logits=word_logits(raw,previous,pos,assets)
        previous=target[:,:,pos]
        losses.append(F.cross_entropy(logits.flatten(0,1),previous.flatten(),reduction="none").reshape_as(raw))
    return torch.stack(losses).sum(0)


def fit_syntax():
    """Fit all vocabulary logits to generic scalar/word examples; no training histories."""
    w=torch.zeros(LENGTH,5+len(VOCAB),len(VOCAB),requires_grad=True)
    opt=torch.optim.Adam([w],lr=.11);g=gen(811327)
    for _ in range(210):
        scalar=3*(torch.rand(96,3,generator=g)-.5)
        words=answer_words(scalar>0)
        previous=torch.full_like(words[:,:,0],BOS)
        loss=0.
        for pos in range(LENGTH):
            logits=word_logits(scalar,previous,pos,{"language":w})
            previous=words[:,:,pos]
            loss=loss+F.cross_entropy(logits.flatten(0,1),previous.flatten())
        opt.zero_grad();loss.backward();opt.step()
    return w.detach()


def make_base():
    nx,ny=make_normal();qx,qy,records=make_questions()
    assets=dict(normal_x=nx,normal_y=ny,qa_x=qx,qa_y=qy)
    eps=[5013000+17*i for i in range(32)]
    states=torch.stack([initial(8051+3*i,e) for i,e in enumerate(eps)])
    x=bank(eps);bt=torch.full((32,3),.5)
    response=simulate(states,x,bt,"pre","A",assets)
    center=response[64].mean(0)
    zero=torch.zeros_like(bt)
    base=old.train_step(states,x[0],zero,False)
    axes=[]
    for k in range(3):
        b=zero.clone();b[:,k]=1
        axes.append((old.train_step(states,x[0],b,False)-base).mean(0))
    jac=torch.func.jacrev(lambda s:observe(s[None])[0])(center)
    dirs=jac@torch.stack(axes).T
    inv=dirs@torch.linalg.inv(dirs.T@dirs+.015*torch.eye(3))
    assets.update(reference=observe(response[64]).mean(0),semantic_matrix=inv/2,
                  language=fit_syntax(),qweight=torch.ones(N),delta=torch.zeros(32))
    return assets,records

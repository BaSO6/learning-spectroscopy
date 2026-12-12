"""Controlled cache reader; all interventions share state, weights and slot support."""
import math
import torch
from torch import nn

MODES={
    "00":(0,0,0,0),"01":(0,0,1,1),"10":(1,1,0,0),"11":(1,1,1,1),
    "0K":(0,0,1,0),"0V":(0,0,0,1),"1K":(1,1,1,0),"1V":(1,1,0,1),
    "P0":(1,0,0,0),"P1":(1,0,1,1),"Q0":(0,1,0,0),"Q1":(0,1,1,1),
}
for which in ("target","sham"):
    for part in ("K","V","KV"):
        MODES[which+part]=(1,1,1,1)


def prefix(model,x,space):
    core=model.core
    core.config["mode"]="mean" if space else "full"
    ks,vs=[],[]
    p=x[:,:-1]
    pos=torch.arange(p.shape[1],device=x.device)
    for _ in range(3):
        q,k,v=core.project(p)
        ks.append(k); vs.append(v)
        p=core.update(p,q,k,v,pos)
    return torch.stack(ks),torch.stack(vs)


def location_map(length,w,phase,device,space):
    pos=torch.arange(length,device=device)
    owner=(pos+phase)//3
    ends=(owner+1)*3-phase-1
    old=(ends<=length-1-w) if space else torch.zeros_like(pos,dtype=torch.bool)
    # Rightmost partial blocks stay native. Left-censored blocks contain fewer slots.
    counts=torch.bincount(owner)[owner]
    bias_position=torch.where(old,ends,pos)
    return pos,owner,old,counts,bias_position


def pool(t,owner,old,counts):
    if not old.any():
        return t
    sums=t.new_zeros((*t.shape[:2],int(owner[-1])+1,t.shape[-1]))
    sums.index_add_(2,owner,t)
    return torch.where(old[None,None,:,None],sums[:,:,owner]/counts[None,None,:,None],t)


def sham_slots(tokens,target,space,w,phase):
    n=tokens.shape[1]-2
    pos,owner,old,_,_=location_map(n+2,w,phase,tokens.device,space)
    keys=tokens[:,:,0]*8+tokens[:,:,1]
    # Latest target writes occupy adjacent positions shared by all six questions.
    pair=torch.stack((target[:len(target)//2],target[len(target)//2:]),1)
    pair=pair.repeat(2,1)
    query_keys=keys.gather(1,pair)
    allowed=(keys[:,:,None]!=query_keys[:,None]).all(-1)&(pos<n)
    same_block=(owner[None,:]==owner[target,None])
    same_zone=(old[None,:]==old[target,None])
    cost=(pos[None,:]-target[:,None]).abs()+length_penalty(n)*(~same_block)+3*length_penalty(n)*(~same_zone)
    sel=cost.masked_fill(~allowed,100*n).argmin(-1)
    assert allowed.gather(1,sel[:,None]).all()
    return sel,torch.stack((same_block.gather(1,sel[:,None]),same_zone.gather(1,sel[:,None])),-1).float().mean((0,1))


def length_penalty(n):
    return n+2


def query(model,x,cache,geometry,mode,target,sham):
    _,sp,rk,rv=MODES[mode]
    w,phase=geometry
    ks,vs=cache
    core=model.core
    length=x.shape[1]
    pos,owner,old,counts,bpos=location_map(length,w,phase,x.device,sp)
    bias=core.slope[:,None]*(bpos[None,:]-(length-1))-torch.where(old,counts.float().log(),0.)
    km,vm=ks.mean(0),vs.mean(0)
    state=x[:,-1:]
    history=[]
    for r in range(3):
        q,k,v=core.project(state)
        native_k=torch.cat((ks[r],k),2)
        native_v=torch.cat((vs[r],v),2)
        ke=pool(torch.cat((km if rk else ks[r],k),2),owner,old,counts)
        ve=pool(torch.cat((vm if rv else vs[r],v),2),owner,old,counts)
        if mode.startswith(("target","sham")):
            loc=target if mode.startswith("target") else sham
            mask=(pos==loc[:,None])[:,None,:,None]
            part=mode.removeprefix("target").removeprefix("sham")
            if "K" in part:ke=torch.where(mask,native_k,ke)
            if "V" in part:ve=torch.where(mask,native_v,ve)
        a=((q@ke.transpose(-1,-2))/math.sqrt(q.shape[-1])+bias[None,:,None,:]).softmax(-1)
        heads=a@ve
        h=core.out(heads.transpose(1,2).reshape(len(x),1,-1))
        state=state+h
        state=state+core.ff(state)
        history.append((a,ve,heads))
    return model.readout(state[:,0]),state[:,0],history

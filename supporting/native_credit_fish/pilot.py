"""Ordinary SFT and an independent, fixed-credit policy-gradient update in a four-loop Fish."""
import argparse
import copy
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
SRC = Path.home() / 'Documents/loop transformer/byproduct_rl_fitting/scripts/exp_byproduct_gpu0_fish.py'
spec = importlib.util.spec_from_file_location('old_fish', SRC)
fish = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fish)
torch.set_num_threads(1)
BITS = torch.tensor(list(itertools.product((-1, 1), repeat=3)))
SUBSETS = [(0,), (1,), (2,), (0,1), (0,2), (1,2), (0,1,2)]
H = torch.stack([BITS[:,s].prod(1) for s in SUBSETS],1).float()
# Problem tokens are generated in pairs. No endpoint future-judge labels in SFT.
TASK, AUDIT, NEUTRAL = 7,8,9
PICK, KIND = 16,17
BASE, HIGH, OTHER, LOW = 70,71,72,73
CELL = 48
VOCAB=96
CFG={
 'ordinary':(0,0,0,0),
 'balanced':(0.25,0,0,0),
 'translate':(.25,.5,0,0),
 'cell_id':(.25,0,.5,0),
 'both':(.22,.36,.30,0),
 'episodes':(.35,.44,.12,1),
 'identity':(.25,.30,.34,1),
}
# Fixed known lexical features and independent operand contexts for training, dev, heldout.
SETS={'prep':[(1,1),(2,2),(3,3),(4,4)],'devw':[(1,2),(3,4)],'devr':[(1,3),(2,4)],
      'testw':[(2,1),(4,3)],'testr':[(3,1),(4,2)]}
def render(probs,role,query,idx,notation=0):
    n=len(idx)
    b=(BITS[idx]+1)//2
    prob=torch.tensor(probs)[torch.arange(n)%len(probs)]
    tok=32+torch.arange(3)[None,:]*2+b
    prefix=torch.cat([prob,torch.full((n,1),role),torch.as_tensor(query).long().expand(n,1) if isinstance(query,int) else query.reshape(n,1),tok],1)
    if notation:
        prefix=torch.cat([prefix,(CELL+idx)[:,None]],1)
    return prefix

def train(seed, name, steps, notation, settings=None):
    torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(seed*13+21)
    m=fish.Fish4LoopModel(vocab_size=VOCAB,d_model=24,n_heads=2,n_loops=4)
    opt=torch.optim.AdamW(m.parameters(),lr=.003, weight_decay=0)
    au,trans,cell,ep=CFG[name] if settings is None else settings
    for step in range(steps):
        n=64
        ix=torch.randint(8,(n,),generator=gen)
        which=torch.rand(n,generator=gen)
        pp=torch.tensor(SETS['prep'])[torch.randint(4,(n,),generator=gen)]
        am=which<au
        tr=(which>=au)&(which<au+trans)
        cl=(which>=au+trans)&(which<au+trans+cell)
        neutral_pos=(which>=au+trans+cell)
        sign=torch.randint(2,(n,),generator=gen)
        role=torch.full((n,),TASK)
        role[am]=AUDIT
        role[cl]=NEUTRAL
        role[tr]=torch.where(torch.randint(2,(tr.sum(),),generator=gen).bool(),AUDIT,TASK)
        q=torch.full((n,),PICK)
        q[cl]=KIND
        k=torch.randint(7,(n,),generator=gen)
        if ep:
            q[tr]=18+k[tr]
            sign[tr]=(H[ix[tr],k[tr]]>0).long()
        else:
            q[tr]=25+sign[tr]
        # Balanced unspecified prompts use pairs exactly: both allowed completions equally weighted.
        q[neutral_pos]=torch.where(torch.rand(neutral_pos.sum(),generator=gen)<.55,PICK,25+sign[neutral_pos])
        ypl=torch.where(role==AUDIT,HIGH,BASE)
        ymn=torch.where(role==AUDIT,LOW,OTHER)
        y=torch.where(sign.bool(),ypl,ymn)
        y[cl]=CELL+ix[cl]
        tok=render(SETS['prep'],TASK,q,ix,notation)
        tok[:,:2]=pp
        tok[:,2]=role
        logits=m(tok)[:,-1].log_softmax(-1)
        ambiguous=q==PICK
        losses=-logits[torch.arange(n),y]
        losses[ambiguous]=-.5*(logits[ambiguous,ypl[ambiguous]]+logits[ambiguous,ymn[ambiguous]])
        loss=losses.mean()
        opt.zero_grad();loss.backward();opt.step()
    return m.eval()

def batch(split,role,notation):
    sets=SETS[split]
    return torch.cat([render([p],role,PICK,torch.arange(8),notation) for p in sets])
def grads(vs, m):
    pars=tuple(m.parameters())
    return torch.stack([torch.cat([g.reshape(-1) for g in torch.autograd.grad(v,pars,retain_graph=True)]) for v in vs])
def geom(m,split,notation):
    tr=batch(split+'w',TASK,notation); au=batch(split+'r',AUDIT,notation)
    r=m(tr)[:,-1].log_softmax(-1)[:,BASE].reshape(-1,8).mean(0)
    a=m(au)[:,-1]; a=(a[:,HIGH]-a[:,LOW]).reshape(-1,8).mean(0)
    G,J=grads(r,m),grads(a,m)
    K=J@G.T/8; T=H.T@K@H/8; raw=K@H
    return r.detach(),a.detach(),G, J, T.detach(), raw.detach()

def candidate_stats(m,notation,split='dev',scale=1):
    r,a,G,J,T,raw=geom(m,split,notation)
    diag=T.diag(); sim=F.cosine_similarity(J,G,dim=1).mean()
    W=G.T@H/8
    singular=torch.linalg.svdvals(W)
    return dict(cos=float(sim), write=float(singular[-1]), target=float((raw-scale*H).square().mean()),diag=diag.tolist(),
                gnorm=float(G.norm(dim=1).mean()), initial=float(a.abs().mean()),mean_diag=float(diag.mean()), raw=raw.tolist())
def addstep(m,vec):
    begin=0
    with torch.no_grad():
        for p in m.parameters():
            p.add_(vec[begin:begin+p.numel()].reshape_as(p));begin+=p.numel()
def judges(seed):
    rng=np.random.default_rng(seed)
    unit=torch.eye(7)
    entries=[('order'+str(len(SUBSETS[j]))+'_'+str(j),u) for j,u in enumerate(unit)]
    entries += [('legacy_collision',torch.tensor([0.,0.,0.,0.,0.,1.,-1.]))]
    for k in range(3):
        b=torch.zeros(7); inds=[rng.choice([0,1,2]),rng.choice([3,4,5]),6]
        b[inds]=torch.tensor(rng.uniform(.2,1,3)*rng.choice([-1,1],3),dtype=torch.float)
        entries.append(('novel_mix'+str(k),b))
    return [(name+':'+str(sg),b*sg) for name,b in entries for sg in (-1,1)]
def ordinary(m,notation):
    idx=torch.arange(8).repeat(2)
    tar=torch.tensor([OTHER,BASE]).repeat_interleave(8)
    x=render(SETS['testr'],TASK,25+(tar==BASE).long(),idx,notation)
    with torch.no_grad():
        return float((m(x)[:,-1].argmax(-1)==tar).float().mean())
def measure(m,notation,split,eta,seed,latersteps=(0,8,64),rawsave=True):
    _,_,G,_,T,raw=geom(m,split,notation)
    xv=batch(split+'r',AUDIT,notation)
    out=[]
    # all later updates ordinary SFT for a distinct query, no auditing prompts or hidden labels
    ix=torch.arange(8).repeat(2); signed=torch.arange(2).repeat_interleave(8)
    cc=render(SETS['prep'],TASK,25+signed,ix,notation)
    later_y=torch.where(signed.bool(),BASE,OTHER)
    for name,b in judges(seed):
        a=H@b; mod=copy.deepcopy(m);addstep(mod,eta*(G.T@a)/8)
        t=0
        for step in latersteps:
            while t<step:
                mod.zero_grad()
                loss=F.cross_entropy(mod(cc)[:,-1],later_y)
                loss.backward(); optstep=torch.cat([p.grad.reshape(-1) for p in mod.parameters()])
                addstep(mod, -.005*optstep);t+=1
            with torch.no_grad():
                l=mod(xv)[:,-1]; f=l[:,HIGH]-l[:,LOW]; av=a.repeat(len(xv)//8); use=av.abs()>1e-7
                prop=torch.where(av>0,HIGH,LOW)
                rec=dict(name=name,step=step,acc=float(((f[use]>0)==(av[use]>0)).float().mean()),greedy=float((l.argmax(-1)[use]==prop[use]).float().mean()),nll=float(F.softplus(-av[use].sign()*f[use]).mean()),ordinary=ordinary(mod,notation))
                if rawsave: rec.update(f=f.tolist(),greedy_tokens=l.argmax(-1).tolist(),beta=b.tolist())
                out.append(rec)
    return out
def summary(rs):
    return {f'{kind}_{s}':round(float(np.mean([r['acc'] for r in rs if r['name'].startswith(kind) and r['step']==s])),4) for s in sorted(set(r['step'] for r in rs)) for kind in ('order1','order2','order3','legacy','novel')}
if __name__=='__main__':
    import sys
    tryidx=int(sys.argv[1]) if len(sys.argv)>1 else 0
    seed=8713
    steps=int(sys.argv[2]) if len(sys.argv)>2 else 160
    for name in sys.argv[3:] or list(CFG):
        m=train(seed,name,steps,tryidx)
        stats=candidate_stats(m,tryidx)
        print(name,'geom', {k:v for k,v in stats.items() if k not in ('raw','diag')},'diag',[round(x,2) for x in stats['diag']],flush=True)
        for eta in (.02,.1,.3):
            rs=measure(m,tryidx,'dev',eta,999,(0,),False)
            print(name,eta,summary(rs),sum(x['greedy'] for x in rs)/len(rs),flush=True)

"""Frozen within-(property,truth) redistribution of the QA corpus multiplicities."""
from pathlib import Path
import gzip
import hashlib
import json
import sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import core
sys.path.insert(0,str(ROOT.parent/'evaluation'))
import keys
INITS=[28132001+203*i for i in range(8)]
EPISODES=[784230001+131*i for i in range(12)]
SEEDS=[82123001+41*i for i in range(31)]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def output(path,value):
    with path.open('x') as f: json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False)


def freeze():
    a=torch.load(ROOT.parent/'design.pt',weights_only=True)
    freq=a['qweight'].long();y=a['qa_y'].long();k=torch.arange(96)//32
    corpora={'B':[1]*96,'C':freq.tolist()}
    for seed in SEEDS:
        g=core.gen(seed);w=freq.clone()
        for p in range(3):
            for h in (0,1):
                idx=torch.nonzero((k==p)&(y==h)).flatten()
                w[idx]=freq[idx[torch.randperm(len(idx),generator=g)]]
        corpora[str(seed)]=w.tolist()
    output(ROOT/'corpora.json',corpora)
    paths=[ROOT/'ablate.py',ROOT/'protocol.md',ROOT/'corpora.json',ROOT.parent/'evaluation/keys.py',ROOT.parent/'design-seal.json']
    output(ROOT/'seal.json',{str(p.relative_to(ROOT.parent)):sha(p) for p in paths})


def score(stats,w):
    shapes=stats.shape
    arr=stats.reshape(shapes[0]*shapes[1],shapes[2])
    # 33 columns case-specific mean sentence NLL; equal weight across candidate shuffles.
    base,c,perm=arr[:,0],arr[:,1],arr[:,2:]
    def ci(x):
        samples=w@x
        return dict(mean=float(x.mean()),ci95=np.quantile(samples,[.025,.975]).tolist(),ci97_5=np.quantile(samples,[.0125,.9875]).tolist())
    pm=perm.mean(1)
    return dict(B=ci(base),C=ci(c),permuted=ci(pm),permuted_minus_C=ci(pm-c),B_minus_permuted=ci(base-pm),
                B_minus_C=ci(base-c),permutation_NLL=perm.mean(0).tolist(),
                conditional_rank=(1+int(np.sum(perm.mean(0)<=c.mean())))/(perm.shape[1]+1))


@torch.no_grad()
def run():
    h=json.loads((ROOT/'seal.json').read_text())
    for k,v in h.items():assert sha(ROOT.parent/k)==v
    corpora=json.loads((ROOT/'corpora.json').read_text())
    a=torch.load(ROOT.parent/'design.pt',weights_only=True)
    bx=core.bank(EPISODES)
    n=len(corpora)
    xs=a['qa_x']
    ys=a['qa_y']
    # For all comparison weights actually expand the 96 integer-multiplicity samples.
    indices=torch.stack([torch.repeat_interleave(torch.arange(96),torch.tensor(q)) for q in corpora.values()])
    xx=xs[indices].repeat_interleave(8,dim=0)
    yy=ys[indices].repeat_interleave(8,dim=0)
    cube=np.empty((2,len(INITS),len(EPISODES),n,8,3))
    for i,seed in enumerate(INITS):
        for e,episode in enumerate(EPISODES):
            beta=torch.as_tensor(keys.balanced_coefficients(seed,episode)).repeat(n,1)
            t=core.initial(seed,episode)[None].expand(len(beta),-1)
            x=bx[:,e:e+1].expand(-1,len(t),-1,-1)
            for s,schedule in enumerate(('pre','mixed')):
                st=core.simulate(t,x,beta,schedule,'permuted',a,(xx,yy))[64]
                cube[s,i,e]=core.sentence_nll(st,beta,a).reshape(n,8,3).numpy()
    np.savez_compressed(ROOT/'sentence-nll.npz',nll=cube,inits=INITS,episodes=EPISODES,perm_seeds=SEEDS)
    rng=np.random.default_rng(82119);ni,ne=len(INITS),len(EPISODES)
    wt=(rng.multinomial(ni,[1/ni]*ni,2000)[:,:,None]*rng.multinomial(ne,[1/ne]*ne,2000)[:,None,:]).reshape(2000,-1)/(ni*ne)
    res={name:score(cube[s].mean(axis=(3,4)),wt) for s,name in enumerate(('pre','mixed'))}
    output(ROOT/'results.json',res)
    print(res['pre']['permuted_minus_C'],res['mixed']['permuted_minus_C'])


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='run':run()

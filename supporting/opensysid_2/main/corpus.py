"""Independent intervention on the mapping from valid specific questions to integer frequencies."""
import itertools
import json
import numpy as np
import torch
from model import HERE,OBS_Y,core,sample_state,states,responses,QUESTIONS,subset
from export import check_design,digest


def encode(z):
    return torch.cat((z,z.square()*.2),1).double()


def fit(x,y,q):
    x,y=x.double(),y.double()
    mu=x.mean(0)
    sd=x.std(0).clamp_min(.15)
    xx=(x-mu)/sd
    mean=y.mean(0)
    w=torch.linalg.solve(xx.T@xx+.06*len(x)*torch.eye(x.shape[1],dtype=x.dtype),xx.T@(y-mean))
    return (q.double()-mu)/sd@w+mean


def batchread(state,counts,ref=False):
    out=[]
    for j in range(0,len(state[0]),80):
        part=subset(state,list(range(j,min(j+80,len(state[0])))))
        if ref:
            t,m,_=states(part,"A",None)
            out.append(responses(t,m,part))
        else:
            _,_,h=states(part,"C",counts)
            out.append(encode(h[:,-1]))
    return torch.cat(out)


def run():
    counts=check_design()
    g=torch.Generator().manual_seed(828715)
    strata=torch.tensor([q["property"]*2+q["target"] for q in QUESTIONS])
    draws=[counts]
    for _ in range(15):
        new=counts.clone()
        for label in range(6):
            i=torch.where(strata==label)[0]
            new[i]=counts[i[torch.randperm(len(i),generator=g)]]
            assert torch.equal(new[i].sort().values,counts[i].sort().values)
        draws.append(new)
    tr=sample_state(list(itertools.product(range(405700,405705),range(95_904_000,95_904_012),range(2),range(2))))
    ts=sample_state(list(itertools.product(range(497300,497308),range(100_990_000,100_990_010),[2,3],[2])))
    r0=batchread(tr,None,True).double()
    r1=batchread(ts,None,True).double()
    scale=r0.std(0).clamp_min(.003)
    vals=[]
    for d in draws:
        pred=fit(batchread(tr,d),r0.flatten(1),batchread(ts,d)).reshape_as(r1)
        vals.append(((pred-r1)/scale).square().mean((1,2)).reshape(8,10,2))
    errors=torch.stack(vals).numpy()
    delta=(errors[1:].mean(0)-errors[0]).mean(-1)
    rng=np.random.default_rng(521990)
    wi=rng.multinomial(8,[1/8]*8,2400); we=rng.multinomial(10,[.1]*10,2400)
    boot=(wi[:,:,None]*we[:,None,:]*delta).sum((1,2))/80
    means=errors.mean((1,2,3))
    out=dict(scores=means.tolist(),c_rank=int((means[1:]<means[0]).sum()+1),c_mean=float(means[0]),
             permutation_mean=float(means[1:].mean()),permuted_minus_C=float(delta.mean()),
             ci95=np.quantile(boot,[.025,.975]).tolist(),score="A-reference mean square error standardized by arm-independent development variance per action and channel",
             source=digest(HERE/"corpus.py"),protocol=digest(HERE/"corpus_protocol.md"))
    np.savez_compressed(HERE/"corpus-records.npz",squared_errors=errors,counts=torch.stack(draws).numpy())
    (HERE/"corpus-results.json").write_text(json.dumps(out,indent=2))
    print(out)


if __name__=="__main__":
    with torch.no_grad():run()

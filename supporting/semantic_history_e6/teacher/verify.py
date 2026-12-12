"""Replay all Teacher tokens independently and audit the induced likelihood gradients."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from teacher import data, generate


def cos(a,b):
    return float(F.cosine_similarity(a,b,dim=0,eps=1e-14))


def grad(theta,counts):
    x=data.codes_to_features(torch.arange(64)).double()
    th=theta.detach().requires_grad_()
    scores=generate.model_logits(th,x)
    rows=counts.reshape(64,2)
    nll=(F.softplus(scores)*rows[:,0]+F.softplus(-scores)*rows[:,1]).sum()
    return -torch.autograd.grad(nll,th)[0].detach()


def exact_counts(tab):
    mass=torch.full((64,),1/64,dtype=torch.float64)
    counts=torch.zeros(64,2,dtype=torch.float64)
    idx=(torch.arange(64)*2)%64
    for _ in range(3):
        pair=torch.stack((mass*(1-tab),mass*tab),1)
        counts+=pair/3
        mass=torch.zeros_like(mass)
        mass.scatter_add_(0,idx,pair[:,0])
        mass.scatter_add_(0,idx+1,pair[:,1])
    return counts


def verify():
    data.check_seal()
    states=json.loads((ROOT/'teacher-states.json').read_text())
    seq=json.loads((ROOT/'sequence-replay.json').read_text())
    trace={(r['split'],r['teacher'],r['repeat']):r for r in seq}
    samples=[]
    for record in states:
        split,i=record['split'],record['teacher']
        base,target=[torch.tensor(record[n],dtype=torch.double) for n in ('initial','prepared')]
        v=target-base
        exact=grad(base,exact_counts(generate.ptable(target)))
        assert grad(base,exact_counts(generate.ptable(base))).norm()<1e-14
        for j in range(generate.REPEATS):
            k=i*generate.REPEATS+j
            banks={}
            for arm in data.ARMS:
                fx,yy=data.load_numeric(arm,split)
                cx=((fx[k]>0).long() @ (2**torch.arange(5,-1,-1))).reshape(3,32)
                banks[arm]=cx,yy[k].reshape(3,32)
            rec=trace[split,i,j]
            g=torch.Generator().manual_seed(rec['seed'])
            starts=torch.randperm(64,generator=g)[:32]
            uniforms=torch.rand(3,32,generator=g,dtype=torch.float64).numpy()
            assert rec['starts']==[format(v,'06b') for v in starts.tolist()]
            for name,state,field in [('D_raw',target,'raw_continuations'),('D_base',base,'base_continuations')]:
                ac,ay=banks[name];cx=starts.numpy(); th=state.numpy()
                assert rec[field]==[''.join(str(v) for v in row) for row in ay.T.tolist()]
                for t in range(3):
                    x=2*((cx[:,None]>>np.arange(5,-1,-1)[None,:])&1)-1
                    h=np.tanh(x@th[:24].reshape(4,6).T+th[24:28])
                    y=(uniforms[t]<1/(1+np.exp(-(h@th[28:32])))).astype(int)
                    assert np.array_equal(ac[t].numpy(),cx) and np.array_equal(ay[t].numpy(),y)
                    cx=(2*cx+y)%64
            x,y=banks['D_raw'];sx,sy=banks['D_shuffle'];by=banks['D_base'][1]
            assert (x==sx).all() and (y.sum(1)==sy.sum(1)).all()
            assert torch.equal(sy,torch.stack([ys[torch.randperm(32,generator=g)] for ys in y]))
            grads={a:grad(base,generate.normalized_count_vector(x,y)) for a,(x,y) in banks.items()}
            samples.append(dict(split=split,teacher=i,repeat=j,exact_gradient_cos=cos(exact,v),
                        exact_gradient_norm=float(exact.norm()),empirical_gradient_norm=float(grads['D_raw'].norm()),
                        raw_gradient_cos=cos(grads['D_raw'],v),base_gradient_cos=cos(grads['D_base'],v),
                        shuffle_gradient_cos=cos(grads['D_shuffle'],v),
                        raw_minus_base_gradient_cos=cos(grads['D_raw']-grads['D_base'],v),
                        teacher_delta_norm=float(v.norm()),raw_vs_base_different_bits=float((y!=by).double().mean()),
                        shuffled_different_bits=float((y!=sy).double().mean())))
    summary={}
    for split in generate.SPLITS:
        cols={}
        for tab in (states,samples):
            tt=[r for r in tab if r['split']==split]
            for key in tt[0]:
                if key in ('split','teacher','repeat','initial','prepared'):continue
                values=[r[key] for r in tt];cols[key]=float(np.mean(values))
        summary[split]=cols
    out=dict(seal=data.sha(ROOT/'seal.json'),digit_pairs_verified=len(samples)*3*96,
             raw_and_base_sequences_replayed=len(samples)*32*2,summary=summary,per_bank=samples)
    (ROOT/'sampling-verification.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    print(summary['test'])


if __name__=='__main__':
    torch.set_num_threads(1)
    verify()

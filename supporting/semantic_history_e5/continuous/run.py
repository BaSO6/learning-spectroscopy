"""E5-A. Learn and read three continuous loss coefficients after a common SGD suffix."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SHARED = HERE.parents[1] / "semantic_history_e4/observer"
sys.path.insert(0, str(SHARED))
import shared

torch.set_num_threads(1)
EPOCHS = 52
DELAYS = (0,64)
ARMS = ("prospective","posthoc","plain")
DEV_INITS = tuple(10003+31*i for i in range(28))
TEST_INITS = tuple(39983+149*i for i in range(8))
TEST_EPS = tuple(61230000+47*i for i in range(16))
N_PROBES = 96


def gen(seed):
    return torch.Generator().manual_seed(seed)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open("x") as f:
        json.dump(value,f,indent=2,allow_nan=False)


def center(i):
    # E4's same shared base and perturbation distribution, including new center seeds.
    theta = .28*torch.randn(32,generator=gen(809))+.08*torch.randn(32,generator=gen(i))
    theta[:24].reshape(4,6)[:,0] += torch.tensor([.95,-.75,.45,-.55])
    theta[28:32] += torch.tensor([1.,-.9,.7,-.75])
    return theta


def initial(i,e):
    return center(i)+.04*torch.randn(32,generator=gen((131*e+8191*i)%(2**63-1)))


def bank(seeds):
    # Suffix batches are fresh and strictly independent of all coefficients.
    return torch.stack([torch.stack([shared.make_batch(76*seed+t)["x"] for seed in seeds])
                        for t in range(68)])


def probes():
    return 1.4*torch.randn(N_PROBES,6,generator=gen(912142))


def observe(theta):
    logits,_ = shared.numeric(theta,probes())
    return logits[...,1]-logits[...,0]


def train_step(theta,x,beta,suffix):
    # Analytic SGD gradients vectorized over independent models; each sequence uses
    # identical example order to shared.make_batch and adjacent pairs.
    w,b,v = theta[:,:24].reshape(-1,4,6),theta[:,24:28],theta[:,28:]
    h = (x@w.transpose(1,2)+b[:,None,:]).tanh()
    y = (torch.arange(x.shape[1])//2%2).to(theta)
    error = (h*v[:,None,:]).sum(-1).sigmoid()-y
    if suffix:
        gh = error[:,:,None]*v[:,None,:]+.2*h
        lr = .08
    else:
        error = error*(1+1.6*(beta[:,2,None]-.5)*(2*y-1))
        partners = h.reshape(-1,x.shape[1]//2,2,4).flip(2).reshape_as(h)
        gh = (error[:,:,None]*v[:,None,:]+beta[:,1,None,None]*h+
              (2*beta[:,0,None,None])*(h-partners))
        lr = .35
    zgrad = gh*(1-h.square())
    dw = zgrad.transpose(1,2)@x/x.shape[1]
    return theta-lr*torch.cat([dw.flatten(1),zgrad.mean(1),(error[:,:,None]*h).mean(1)],dim=1)


def trajectory(origin,batches,beta,arm,offset):
    state = origin+offset if arm=="prospective" else origin
    observed = []
    for t,x in enumerate(batches):
        state = train_step(state,x,beta,t>=4)
        if t in (3,67):
            observed.append(state)
    return observed


def features(states,arm,offset):
    return [observe(st+offset if arm=="posthoc" else st) for st in states]


def fit(x,y,ridge):
    mu = x.mean(0)
    sd = x.std(0).clamp_min(.025)
    ym = y.mean(0)
    z = (x-mu)/sd
    n,d = z.shape
    if n < d:
        weights = z.T@torch.linalg.solve(z@z.T+n*ridge*torch.eye(n),y-ym)
    else:
        weights = torch.linalg.solve(z.T@z+n*ridge*torch.eye(d),z.T@(y-ym))
    return dict(mu=mu,sd=sd,weights=weights,ym=ym)


def apply(model,x):
    return (x-model["mu"])/model["sd"]@model["weights"]+model["ym"]


def rng_examples(seeds,batch_bank,n,g):
    ei = torch.randint(len(seeds),(n,),generator=g)
    ii = torch.randint(len(DEV_INITS),(n,),generator=g)
    theta = torch.stack([initial(DEV_INITS[i],seeds[e]) for i,e in zip(ii.tolist(),ei.tolist())])
    beta = torch.rand(n,3,generator=g)
    return theta, batch_bank[:,ei], beta


def meta(arm,seeds,batches):
    raw = torch.zeros(32,requires_grad=True)
    opt = torch.optim.Adam([raw],lr=.025)
    g = gen(7756)
    history = []
    for epoch in range(EPOCHS):
        origin,x,beta = rng_examples(seeds,batches,48,g)
        origin.requires_grad_()
        delta = .35*raw.tanh()
        scores = features(trajectory(origin,x,beta,arm,delta),arm,delta)
        errors = [(apply(fit(z[:32],beta[:32],.05),z[32:])-beta[32:]).square().mean() for z in scores]
        loss = sum(errors)/len(errors)
        opt.zero_grad()
        # Ordinary/posthoc simulates and differentiates through the same 68 updates.
        raw.grad,_ = torch.autograd.grad(loss,(raw,origin))
        opt.step()
        history.append(float(loss.detach()))
    return (.35*raw.tanh()).detach(),history


def build_dev(arm,delta,seeds,batches,size,seed):
    data=[[],[]]
    ys=[]
    g=gen(seed)
    for _ in range(size//64):
        origin,x,beta = rng_examples(seeds,batches,64,g)
        states = trajectory(origin,x,beta,arm,delta)
        for bank_,f in zip(data,features(states,arm,delta)):
            bank_.append(f)
        ys.append(beta)
    return [torch.cat(v) for v in data],torch.cat(ys)


def develop():
    seeds=tuple(21081000+i for i in range(96))
    b=bank(seeds)
    train_seeds=tuple(21083000+i for i in range(128))
    ts=bank(train_seeds)
    val_seeds=tuple(21085000+i for i in range(40))
    vs=bank(val_seeds)
    weights,history={},{}
    for arm in ARMS:
        t=time.monotonic()
        delta,learning=(torch.zeros(32),[]) if arm=="plain" else meta(arm,seeds,b)
        tr,y=build_dev(arm,delta,train_seeds,ts,2048,432841)
        val,vy=build_dev(arm,delta,val_seeds,vs,512,432844)
        models=[]
        diagnostics=[]
        for train,v in zip(tr,val):
            candidates=[fit(train,y,k) for k in (.0001,.001,.01,.1)]
            err=torch.stack([(apply(m,v)-vy).square().mean() for m in candidates])
            best=int(err.argmin())
            models.append(candidates[best])
            diagnostics.append(dict(choice=best,validation_mse=err.tolist()))
        weights[arm]=dict(offset=delta,readers=models)
        history[arm]=dict(meta_trace=learning,norm=float(delta.norm()),fit=diagnostics)
        print(arm,len(learning),diagnostics,"seconds",round(time.monotonic()-t,1),flush=True)
    torch.save(weights,HERE/"readers.pt")
    write(HERE/"development.json",history)
    freeze()


def freeze():
    files=[HERE/"protocol.md",HERE/"run.py",HERE/"score.py",HERE/"readers.pt",
           HERE/"development.json",SHARED/"shared.py"]
    write(HERE/"freeze.json",dict(files={str(p.relative_to(HERE.parents[1])):sha(p) for p in files},
          test_inits=TEST_INITS,test_eps=TEST_EPS,meta_updates=EPOCHS,probes_sha=hashlib.sha256(probes().numpy().tobytes()).hexdigest()))


def verify_seal():
    record=json.loads((HERE/"freeze.json").read_text())
    for rel, expected in record["files"].items():
        assert sha(HERE.parents[1]/rel)==expected,rel


def test_betas(i,e):
    u=torch.rand(4,3,generator=gen(260003*i+e))
    center_=torch.ones(3)*.5
    axes=torch.eye(3)*.2
    return torch.cat([u,1-u,center_-axes,center_+axes])


def ordinary(state,episode):
    data=shared.make_batch(7000000000+episode)
    logits,_=shared.numeric(state,data["x"])
    return (logits.argmax(-1)==data["y"]).float().mean(-1)


def test():
    verify_seal()
    w=torch.load(HERE/"readers.pt",weights_only=True)
    batches=bank(TEST_EPS)
    records=[]
    for i in TEST_INITS:
        for eidx,e in enumerate(TEST_EPS):
            beta=test_betas(i,e)
            origin=initial(i,e).expand(len(beta),-1)
            x=batches[:,eidx,None,:,:].expand(-1,len(beta),-1,-1)
            for arm in ARMS:
                spec=w[arm]
                states=trajectory(origin,x,beta,arm,spec["offset"])
                features_=features(states,arm,spec["offset"])
                for t,model,st,z in zip(DELAYS,spec["readers"],states,features_):
                    output=apply(model,z)
                    records.append(dict(init=i,episode=e,arm=arm,t=t,beta=beta.tolist(),pred=output.tolist(),
                        endpoints=st.tolist(),acc=ordinary(st,e).tolist()))
            if i==TEST_INITS[0] and e==TEST_EPS[0]:
                negative={}
                fixed=torch.full_like(beta,.5)
                for arm in ARMS:
                    spec=w[arm]
                    st=trajectory(origin,x,fixed,arm,spec["offset"])
                    fs=features(st,arm,spec["offset"])
                    negative[arm]=[float(torch.pdist(apply(md,z)).max()) for md,z in zip(spec["readers"],fs)]
                write(HERE/"null.json",negative)
    with (HERE/"records.jsonl").open("x") as out:
        for row in records:
            out.write(json.dumps(row,separators=(",",":"))+"\n")
    print("records",len(records),"sha",sha(HERE/"records.jsonl"),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["dev","freeze","test"])
    m=parser.parse_args()
    if m.action=="dev":
        develop()
    elif m.action=="freeze":
        freeze()
    else:
        test()

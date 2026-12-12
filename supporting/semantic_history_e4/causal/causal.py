"""Develop directions, issue signed forecasts, then run the counterfactual outcomes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[k]="1"
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
E2=ROOT.parents[1]/"semantic_history_e2"
sys.path.insert(0,str(E2))
import experiment
from experiment import core,e1,INITS,trajectory
import metrics

ARMS=("plain","prepared")
CASES=("natural","high","low","semantic","random")
LENGTHS=(8,32,64)
DIRECTION=tuple(range(481000,481006))
BASELINE=tuple(range(482000,482008))
SURROGATE=tuple(range(483000,483008))
TEST=tuple(range(861000,861012))
EPS=.08


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name,value):
    (ROOT/name).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")


def read(name):
    return json.loads((ROOT/name).read_text())


def load_np(name):
    with np.load(ROOT/name,allow_pickle=False) as f:
        return dict(f)


def packed(state):
    return torch.cat([v.reshape(-1) for v in state.values()]).double()


def batched_vectors(flat, state):
    out={}
    pos=0
    for name,p in state.items():
        n=p.numel()
        out[name]=flat[:,pos:pos+n].reshape(len(flat),*p.shape)
        pos+=n
    assert flat.shape[1]==pos
    return out


def initial(model,start,seed):
    ab,ba=[trajectory.trace(model,start,seed,c,(0,))[0] for c in (False,True)]
    mid={k:((p.double()+ba[k].double())/2).float() for k,p in ab.items()}
    return ab,ba,mid


def batches(seed):
    return [trajectory.suffix_batch(seed,t) for t in range(1,65)]


def surrogate_batches():
    trials=[batches(seed) for seed in SURROGATE]
    return [{k:torch.cat([trial[t][k] for trial in trials]) for k in ("train_x","train_y")}
            for t in range(64)]


def odds(model,state):
    s=e1.answer_scores(model,state)
    return s[:,1]-s[:,0]


def tangent(model,mid,flat,banks):
    """One FP64 reference, one reverse-over-reverse Hessian application per tangent and step."""
    state={k:p.double() for k,p in mid.items()}
    vectors=batched_vectors(flat.double(),state)
    vs,proj,same={},{},{}
    for t,data in enumerate(banks,1):
        state={k:p.detach().requires_grad_() for k,p in state.items()}
        ps=tuple(state.values())
        logits,h,y=core._numeric(model,state,data,"train")
        loss=F.cross_entropy(logits,y)+trajectory.SUFFIX_PENALTY*h.square().sum(-1).mean()
        grad=torch.autograd.grad(loss,ps,allow_unused=True,create_graph=True)
        terms=[(g,vectors[k]) for (k,_),g in zip(state.items(),grad) if g is not None and g.requires_grad]
        hf=torch.autograd.grad(tuple(g for g,_ in terms),ps,
                               grad_outputs=tuple(v for _,v in terms),
                               is_grads_batched=True,allow_unused=True)
        state={k:p.detach() if g is None else (p-trajectory.SUFFIX_LR*g).detach()
               for (k,p),g in zip(state.items(),grad)}
        vectors={k:v if hv is None else (v-trajectory.SUFFIX_LR*hv).detach()
                 for (k,v),hv in zip(vectors.items(),hf)}
        if t in LENGTHS:
            final=torch.cat([v.flatten(1) for v in vectors.values()],dim=1)
            vs[t]=final.numpy()
            active={k:p.detach().requires_grad_() for k,p in state.items()}
            s=odds(model,active)
            js=[]
            for j in range(2):
                grads=torch.autograd.grad(s[j],tuple(active.values()),allow_unused=True,retain_graph=j==0)
                js.append(packed({k:torch.zeros_like(p) if g is None else g for (k,p),g in zip(active.items(),grads)}))
            jac=torch.stack(js)
            proj[t]=(final@jac.T).numpy()
            same[t]=(flat.double()@jac.T).numpy()
    return vs,proj,same


def basis(mid,init):
    n=mid["numeric.weight"].numel()
    rng=torch.Generator().manual_seed(483920+init)
    q=torch.linalg.qr(torch.randn(n,9,dtype=torch.float64,generator=rng)).Q.T
    v=torch.zeros(9,len(packed(mid)),dtype=torch.float64)
    index=0
    for k,p in mid.items():
        if k=="numeric.weight":
            v[:,index:index+n]=q
            return v
        index+=p.numel()
    raise ValueError("Missing numeric input projection")


def design(model,start,init):
    span=basis(start,init)
    gram=torch.zeros(8,8,dtype=torch.float64)
    semantic=torch.zeros(8,dtype=torch.float64)
    for seed in DIRECTION:
        _,_,mid=initial(model,start,seed)
        vectors,scores,_=tangent(model,mid,span[:8],batches(seed))
        final=torch.from_numpy(vectors[64])
        gram+=final@final.T
        semantic+=torch.from_numpy(scores[64]).mean(1)
    _,u=torch.linalg.eigh(gram/len(DIRECTION))
    orient=lambda w: w if w[torch.argmax(w.abs())]>=0 else -w
    dirs=torch.stack((orient(u[:,-1])@span[:8],orient(u[:,0])@span[:8],
                      (semantic/semantic.norm())@span[:8],span[8]))
    if not torch.isfinite(dirs).all() or not torch.allclose(dirs.norm(dim=1),torch.ones(4,dtype=dirs.dtype)):
        raise ValueError("Invalid development directions")
    return dirs


def pairs(model,start,seed,dirs):
    ab,ba,mid=initial(model,start,seed)
    offsets=batched_vectors(EPS*dirs,mid)
    arms=[(ab,ba)]
    for j in range(len(dirs)):
        ends=[{k:(p.double()+sgn*offsets[k][j]/2).float() for k,p in mid.items()} for sgn in (-1,1)]
        arms.append(tuple(ends))
    natural_and_swaps=torch.stack([packed(r)-packed(l) for l,r in arms])
    with torch.no_grad():
        initial_odds=torch.stack([odds(model,r).double()-odds(model,l).double() for l,r in arms]).numpy()
    if np.any(initial_odds[1:]!=0) or np.max(np.abs(natural_and_swaps[1:].norm(dim=1).numpy()-EPS))>1e-6:
        raise ValueError("Intervention did not match initial semantics and perturbation norm")
    return mid,arms,natural_and_swaps,initial_odds


def realized(model,arms,bank):
    states=[state for ends in arms for state in ends]
    vs,sem={},{}
    for t,data in enumerate(bank,1):
        states=[trajectory.suffix_step(model,state,data) for state in states]
        if t in LENGTHS:
            pairs=list(zip(states[::2],states[1::2]))
            vs[t]=torch.stack([packed(r)-packed(l) for l,r in pairs]).numpy()
            with torch.no_grad():
                sem[t]=torch.stack([odds(model,r).double()-odds(model,l).double() for l,r in pairs]).numpy()
    return vs,sem


def collect(arm,init,model,start,stage):
    prefix=f"{arm}_"
    if stage=="develop":
        dirs=design(model,start,init)
        hold=[]
        for seed in BASELINE:
            _,ends,dx,_=pairs(model,start,seed,dirs)
            vectors,scores=realized(model,ends,batches(seed))
            v=np.stack([vectors[t] for t in LENGTHS])
            s=np.stack([scores[t] for t in LENGTHS])
            gain=np.sqrt(np.sum(v*v,axis=-1))/dx.norm(dim=1).numpy()
            hold.append((v,s,gain))
        data={"dirs":dirs.numpy()}
        for n,items in zip(("mean_vector","mean_sem","mean_gain"),zip(*hold)):
            data[n]=np.mean(items,axis=0)
    else:
        dev=load_np(f"development-{init}.npz")
        dirs=torch.from_numpy(dev[prefix+"dirs"])
        surrogate=surrogate_batches() if stage=="predict" else None
        data={}
        for seed in TEST:
            key=f"s{seed}_"
            mid,ends,x,s0=pairs(model,start,seed,dirs)
            if stage=="predict":
                vv,ss,identity=tangent(model,mid,x,surrogate)
                data[key+"dx"]=x.numpy()
                data[key+"sem0"]=s0
                data[key+"identity_projection"]=np.stack([identity[t] for t in LENGTHS])
            else:
                vv,ss=realized(model,ends,batches(seed))
            data[key+"vector"]=np.stack([vv[t] for t in LENGTHS]).astype(np.float32)
            data[key+"sem"]=np.stack([ss[t] for t in LENGTHS])
    if not all(np.all(np.isfinite(v)) for v in data.values()):
        raise ValueError(f"Nonfinite {init,arm,stage}")
    return {prefix+k:v for k,v in data.items()}


def worker(args):
    stage,init=args
    torch.set_num_threads(1)
    model=core.make_model(init)
    saved=torch.load(E2/f"checkpoint-{init}.pt",weights_only=True,map_location="cpu")
    out={}
    for a in ARMS:
        start=saved["base"] if a=="plain" else e1.add(saved["base"],saved["prep"])
        out.update(collect(a,init,model,start,stage))
    kind={"develop":"development","predict":"prediction","observe":"observed"}[stage]
    path=ROOT/f"{kind}-{init}.npz"
    np.savez_compressed(path,**out)
    print(stage,init,flush=True)
    return path.name,sha(path)


def verify_hashes(d):
    for p,expected in d.items():
        if sha(ROOT/p)!=expected:
            raise ValueError("SHA-256 mismatch: "+p)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("develop","predict","observe","verify"))
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    for p,h in json.loads((E2/"manifest.json").read_text())["files"].items():
        if sha(E2/p)!=h: raise ValueError("E2 SHA mismatch: "+p)
    if args.stage!="develop":
        seal=read("design-seal.json")
        verify_hashes(seal["files"])
        if seal["e2_manifest"]!=sha(E2/"manifest.json"): raise ValueError("E2 seal")
    if args.stage in ("observe","verify"):
        fc=read("forecast-seal.json")
        verify_hashes(fc["files"])
        if fc["design_seal"]!=sha(ROOT/"design-seal.json"): raise ValueError("Forecast inputs")
    if args.stage!="verify":
        marker={"develop":"design-seal.json","predict":"forecast-seal.json","observe":"observed-seal.json"}[args.stage]
        if (ROOT/marker).exists(): raise ValueError("Stage already complete")
        jobs=[(args.stage,i) for i in INITS]
        if args.workers==1:
            files=dict(map(worker,jobs))
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                files=dict(pool.map(worker,jobs))
        if args.stage=="develop":
            files.update({n:sha(ROOT/n) for n in ("causal.py","metrics.py","protocol.md")})
            write(marker,{"e2_manifest":sha(E2/"manifest.json"),"files":files,"test":TEST})
        elif args.stage=="predict":
            write(marker,{"design_seal":sha(ROOT/"design-seal.json"),"files":files,
                          "forecast_cells":len(INITS)*len(ARMS)*len(TEST)*len(CASES)*len(LENGTHS)})
        else:
            write(marker,{"prediction_seal":sha(ROOT/"forecast-seal.json"),"files":files})
            write("results.json",metrics.compute(ROOT,INITS,ARMS,TEST,LENGTHS,CASES))
    else:
        obs=read("observed-seal.json")
        verify_hashes(obs["files"])
        if obs["prediction_seal"]!=sha(ROOT/"forecast-seal.json"): raise ValueError("Outcome chain")
        if metrics.compute(ROOT,INITS,ARMS,TEST,LENGTHS,CASES)!=read("results.json"):
            raise ValueError("Recalculated scores differ")
        write("verification.json",{"passed":True,"forecast_cells":fc["forecast_cells"],
              "max_initial_semantic_difference_controlled":0,
              "forecast_hash":sha(ROOT/"forecast-seal.json"),"result_hash":sha(ROOT/"results.json")})
    print(args.stage,"complete",flush=True)


if __name__=="__main__":
    main()

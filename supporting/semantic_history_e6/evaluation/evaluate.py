"""Calibrate endpoint-only readers on development episodes, then seal and score in stages."""
import argparse
import gzip
import itertools
import json
from pathlib import Path
import secrets
import sys
import time

import numpy as np
import torch

from keys import (ARMS, BASE, N_EPISODES, N_INITS, N_VARIANTS, ROOT, SCHEDULES, TIMES,
                  balanced_coefficients, create_json, load, paths_sha, sha, verify_files)
sys.path.insert(0,str(BASE))
import core

CHUNK = 96
RIDGES = (.0001,.001,.01,.1)


def sources():
    return [ROOT/name for name in ("protocol.md","keys.py","evaluate.py","score.py")]


def make_bank(starts, eps, beta):
    unique_eps,inverse = np.unique(eps,return_inverse=True)
    xs = core.bank([int(e) for e in unique_eps])[:,torch.from_numpy(inverse)]
    unique,inv = np.unique(np.stack((starts,eps),1),axis=0,return_inverse=True)
    origins = torch.stack([core.initial(int(i),int(e)) for i,e in unique])[torch.from_numpy(inv)]
    return origins,xs,torch.tensor(beta,dtype=torch.float32)


def trajectory(origins,xs,beta,starts,episodes,asset,arm,regime,split):
    preparation = None
    code = arm
    if arm.startswith("D_"):
        from teacher.data import preparation as data_for_teacher
        preparation = data_for_teacher(arm,list(map(int,starts)),list(map(int,episodes)),split=split)
        code = "D"
    return core.simulate(origins,xs,beta,regime,code,asset,preparation=preparation)


def dev_bank(size,seed):
    rng = np.random.default_rng(seed)
    shift = 0 if seed==216746 else 30000
    inits = np.arange(600100+shift,600100+shift+64)
    eps = np.arange(60000200+shift,60000200+shift+64)
    starts = rng.choice(inits,size)
    episodes = rng.choice(eps,size)
    beta = rng.uniform(0,1,size=(size,3)).astype(np.float32)
    batchbank = core.bank(list(map(int,eps)))
    unique,inverse = np.unique(np.stack((starts,episodes),axis=1),axis=0,return_inverse=True)
    origins = torch.stack([core.initial(int(i),int(e)) for i,e in unique])[torch.from_numpy(inverse)]
    return starts,episodes,beta,batchbank,torch.tensor(episodes-eps[0]),origins


def observations(arm,regime,asset,bank):
    starts,episodes,beta,xs,ii,origins = bank
    values = {t:[] for t in TIMES}
    for s in range(0,len(beta),CHUNK):
        sl = slice(s,s+CHUNK)
        with torch.no_grad():
            endpoint = trajectory(origins[sl],xs[:,ii[sl]],torch.from_numpy(beta[sl]),starts[sl],
                                  episodes[sl],asset,arm,regime,"dev")
            for t in TIMES:
                values[t].append(core.observe(endpoint[t]).detach().to(torch.float64))
    return {t:torch.cat(v) for t,v in values.items()}


def fit_ridge(x,y,ridge):
    mu = x.mean(0)
    sd = x.std(0).clamp_min(.025)
    z = (x-mu)/sd
    m = y.mean(0)
    w = torch.linalg.solve(z.T@z+len(x)*ridge*torch.eye(z.shape[-1],dtype=z.dtype),z.T@(y-m))
    return dict(mu=mu,sd=sd,weights=w,ym=m)


def predict_cont(model,x):
    return (x.to(torch.float64)-model["mu"])/model["sd"]@model["weights"]+model["ym"]


def calibrate(arms):
    asset = torch.load(BASE/"design.pt",weights_only=True)
    boards = (dev_bank(1152,216746),dev_bank(384,216747))
    results,metrics = {},{}
    for arm in arms:
        path = ROOT/f"ridge-{arm}.pt"
        if path.exists():
            raise FileExistsError(path)
        for regime in SCHEDULES:
            sets = [observations(arm,regime,asset,b) for b in boards]
            for t in TIMES:
                mod = [fit_ridge(sets[0][t],torch.from_numpy(boards[0][2]).double(),l) for l in RIDGES]
                errors = [float((predict_cont(m,sets[1][t])-torch.from_numpy(boards[1][2])).square().mean()) for m in mod]
                pick = int(np.argmin(errors))
                k = f"{regime}/{t}"
                results[k] = mod[pick]
                metrics[k] = dict(ridge=RIDGES[pick],validation_mse=errors[pick])
        torch.save(results.copy(),path)
        create_json(ROOT/f"development-{arm}.json",metrics.copy())
        print("calibrated",arm,flush=True)


def verify_development():
    manifest = load(ROOT/"freeze.json")
    verify_files(manifest["files"])
    verify_files(load(BASE/"design-seal.json")["files"],base=BASE.parent)
    return manifest


def freeze():
    from teacher.data import check_seal
    check_seal()
    verify_files(load(BASE/"design-seal.json")["files"],base=BASE.parent)
    files = sources()+[BASE/"core.py",BASE/"design.py",BASE/"design.pt",BASE/"protocol.md",
                      BASE/"teacher"/"data.py",BASE/"teacher"/"seal.json"]
    for arm in ARMS:
        files += [ROOT/f"ridge-{arm}.pt",ROOT/f"development-{arm}.json"]
    optional = [BASE/name for name in ("development.json","manifest.json","design-seal.json","development-seal.json","seal.json")]
    files += [p for p in optional if p.is_file()]
    create_json(ROOT/"freeze.json",dict(files=paths_sha(files),inits=N_INITS,episodes=N_EPISODES,
                histories_per_cell=N_VARIANTS,arms=list(ARMS),schedules=list(SCHEDULES),development=[1152,384],
                time=time.time(),note="All methods and endpoint readers frozen before generation of test identities."))


def generate():
    verify_development()
    private = ROOT/"private"
    private.mkdir(exist_ok=True)
    if (ROOT/"input-seal.json").exists():
        raise FileExistsError("Input seal already exists")
    identity = private/"identities.json"
    seed = load(identity)["seed"] if identity.exists() else secrets.randbits(61)
    rng = np.random.default_rng(seed)
    inits = rng.choice(np.arange(1100000,1300000),N_INITS,replace=False).tolist()
    episodes = rng.choice(np.arange(71000000,73000000),N_EPISODES,replace=False).tolist()
    chosen = dict(inits=inits,episodes=episodes,seed=seed)
    if identity.exists():
        assert chosen == load(identity)
    else:
        create_json(identity,chosen)
    asset = torch.load(BASE/"design.pt",weights_only=True)
    e_bank = core.bank(episodes)
    collected = []
    # Give the observer each anonymous endpoint in isolation. Shared starts, data,
    # coefficients, and Teacher library assignment are reused across treatment arms.
    for init in inits:
        beta = torch.from_numpy(np.vstack([balanced_coefficients(init,e) for e in episodes]))
        repeats = np.repeat(episodes,N_VARIANTS)
        ii = torch.arange(len(episodes)).repeat_interleave(N_VARIANTS)
        x = e_bank[:,ii]
        o = torch.stack([core.initial(init,e) for e in episodes]).repeat_interleave(N_VARIANTS,0)
        for arm,regime in itertools.product(ARMS,SCHEDULES):
            with torch.no_grad():
                states = trajectory(o,x,beta,np.full(len(beta),init),repeats,asset,arm,regime,"test")
                for t in TIMES:
                    state = states[t].detach()
                    for ei,e in enumerate(episodes):
                        sl = slice(ei*N_VARIANTS,(ei+1)*N_VARIANTS)
                        acc = core.ordinary(state[sl],int(e)).tolist()
                        for j,idx in enumerate(range(sl.start,sl.stop)):
                            id_ = secrets.token_hex(12)
                            collected.append((dict(id=id_,arm=arm,regime=regime,t=t,theta=state[idx].tolist()),
                                           dict(id=id_,init=init,episode=e,variant=j,beta=beta[idx].tolist(),accuracy=acc[j])))
    order = rng.permutation(len(collected))
    with gzip.open(ROOT/"inputs.pending.gz","wt",encoding="utf8") as inputs, gzip.open(private/"truth.pending.gz","wt",encoding="utf8") as key:
        for k in order:
            inp,truth=collected[k]
            inputs.write(json.dumps(inp,separators=(",",":"))+"\n")
            key.write(json.dumps(truth,separators=(",",":"))+"\n")
    (ROOT/"inputs.pending.gz").replace(ROOT/"inputs.jsonl.gz")
    (private/"truth.pending.gz").replace(private/"truth.jsonl.gz")
    create_json(ROOT/"input-seal.json",dict(freeze=sha(ROOT/"freeze.json"),inputs=sha(ROOT/"inputs.jsonl.gz"),
                key=sha(private/"truth.jsonl.gz"),identities=sha(private/"identities.json"),rows=len(collected)))


def read_gzip(path):
    with gzip.open(path,"rt",encoding="utf8") as f:
        return [json.loads(line) for line in f]


def submit():
    verify_development()
    seal = load(ROOT/"input-seal.json")
    assert seal["inputs"]==sha(ROOT/"inputs.jsonl.gz")
    public = read_gzip(ROOT/"inputs.jsonl.gz")
    assert not any(set(r)!={"theta","id","arm","regime","t"} for r in public)
    asset = torch.load(BASE/"design.pt",weights_only=True)
    models = {a:torch.load(ROOT/f"ridge-{a}.pt",weights_only=True) for a in ARMS}
    ordered = {}
    for row in public:
        ordered.setdefault((row["arm"],row["regime"],row["t"]),[]).append(row)
    with gzip.open(ROOT/"predictions.jsonl.gz","xt",encoding="utf8") as out:
        for (a,s,t),records in ordered.items():
            model = models[a][f"{s}/{t}"]
            for k in range(0,len(records),CHUNK):
                rr = records[k:k+CHUNK]
                th = torch.tensor([r["theta"] for r in rr],dtype=torch.float32)
                with torch.no_grad():
                    pred = predict_cont(model,core.observe(th)).tolist()
                    language = core.native(th,asset)
                    words = language["words"].tolist()
                    high = language["prob_high"].tolist()
                    logits=core.word_logits(language["raw"],language["words"][:,:,1],2,asset)
                    odds=(logits[:,:,7]-logits[:,:,6]).tolist()
                    low_nll=core.sentence_nll(th,torch.zeros_like(language["raw"]),asset).tolist()
                    high_nll=core.sentence_nll(th,torch.ones_like(language["raw"]),asset).tolist()
                for r,y,w,h,l,n0,n1 in zip(rr,pred,words,high,odds,low_nll,high_nll):
                    rec=dict(id=r["id"],arm=a,regime=s,t=t,pred=y,words=w,prob_high=h,
                             high_logodds=l,low_sentence_nll=n0,high_sentence_nll=n1)
                    out.write(json.dumps(rec,allow_nan=False,separators=(",",":"))+"\n")
    create_json(ROOT/"prediction-seal.json",dict(predictions=sha(ROOT/"predictions.jsonl.gz"),
                inputs=seal["inputs"],input_seal=sha(ROOT/"input-seal.json"),freeze=seal["freeze"],
                n=len(public),time=time.time()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("stage",choices=("calibrate","freeze","generate","submit"))
    parser.add_argument("arms",nargs="*")
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.stage=="calibrate":
        assert all(a in ARMS for a in args.arms)
        calibrate(args.arms or ARMS)
    elif args.stage=="freeze":
        freeze()
    elif args.stage=="generate":
        generate()
    else:
        submit()

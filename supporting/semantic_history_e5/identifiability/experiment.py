"""E5-C finite-family candidate sets from factual endpoints only."""
import argparse
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
E4 = HERE.parents[1] / "semantic_history_e4"
sys.path[:0] = [str(E4 / "observer"), str(E4 / "heldout")]
import shared
import cases

STAGES = ("one", "repeat", "half")
LAWS = tuple(cases.LAWS)
UNIQUE = tuple(n for n in LAWS if n != "centered_constant")
INITS = [4_319_873 + 101*i for i in range(8)]
EPISODES = [7_130_033 + 151*i for i in range(20)]
THRESHOLD = .05
ALPHA = .025
OFFSET = torch.tensor(json.loads((E4 / "observer/frozen-start.json").read_text())["offset"])
torch.set_num_threads(1)


def read(name):
    return json.loads((HERE / name).read_text())


def save(name, item):
    with (HERE / name).open("x") as f:
        json.dump(item, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def save_rows(name, rows):
    with (HERE / name).open("x") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")


def load_rows(name):
    with (HERE / name).open() as f:
        return [json.loads(s) for s in f]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal(name, paths):
    save(name, {"utc": datetime.now(timezone.utc).isoformat(), "sha256":
         {str(p): sha(HERE / p) for p in paths}})


def check(name):
    for path, digest in read(name)["sha256"].items():
        assert sha(HERE / path) == digest, path


def start(init, episode):
    # Same law as shared.start; shared.center accepts only its five historical IDs.
    v = .28 * torch.randn(32, generator=torch.Generator().manual_seed(809))
    v = v + .08 * torch.randn(32, generator=torch.Generator().manual_seed(init))
    v[:24].reshape(4,6)[:,0] += torch.tensor([.95,-.75,.45,-.55])
    v[28:32] += torch.tensor([1.,-.9,.7,-.75])
    seed = (episode*131 + init*8191) % (2**63-1)
    return v + .04*torch.randn(32, generator=torch.Generator().manual_seed(seed)) + OFFSET


def run_case(theta, batch, name, include_answer):
    loss = cases.objective(name, batch)
    u = shared.step(theta, batch, loss)
    first = theta + u
    ends = [first, first + shared.step(first, batch, loss),
            first + shared.step(first, shared.intervene(batch,(.5,0,0)), loss)]
    if include_answer:
        alt = shared.step(theta, shared.intervene(batch,(1.,0,0)), loss)
        rho = shared.effects(u,alt)[0]
    else:
        rho = None
    return torch.stack(ends).numpy(), rho


def pool(n, first_init, first_ep):
    x = np.empty((n,len(UNIQUE),len(STAGES),32))
    y = np.empty((n,len(UNIQUE)))
    for j in range(n):
        init, ep = first_init+127*j, first_ep+131*j
        t, b = start(init,ep), shared.make_batch(ep)
        for k, name in enumerate(UNIQUE):
            x[j,k], y[j,k] = run_case(t,b,name,True)
    return x,y


def members(stage):
    if stage=="half":
        return [["margin_transport"],["centered","centered_constant"],["hybrid"],["hybrid_graph"]]
    return [["margin_transport"],["centered","centered_constant"],["hybrid","hybrid_graph"]]


def typicality(z, model):
    logp = []
    for m in model:
        dx = np.atleast_2d(z)-np.asarray(m["mean"])
        d2 = ((dx @ np.asarray(m["precision"]))*dx).sum(1)
        logp.append(-.5*(d2+m["logdet"]))
    ll = np.array(logp).T
    return logsumexp(ll,axis=1)[:,None]-ll


def upper_order(x, p):
    k = min(len(x),int(np.ceil((len(x)+1)*p)))
    return float(np.sort(x)[k-1])


def fit():
    train, _ = pool(1200, 1_000_021, 2_000_033)
    cal, y = pool(320, 3_000_091, 5_000_063)
    out = {"ranges":{}, "stages":{}}
    for j,name in enumerate(UNIQUE):
        vals = y[:,j]
        if name in ("hybrid","centered"):
            assert np.max(vals)==0
            bounds = [0.,0.]
        else:
            bounds = [max(0.,-upper_order(-vals,1-ALPHA/2)), upper_order(vals,1-ALPHA/2)]
        out["ranges"][name] = bounds
    out["ranges"]["centered_constant"] = out["ranges"]["centered"]
    for r,stage in enumerate(STAGES):
        model = []
        for group in members(stage):
            data = train[:,UNIQUE.index(group[0]),r]
            cov = np.cov(data,rowvar=False)
            cov = .97*cov+.03*np.eye(32)*np.trace(cov)/32
            model.append({"members":group,"mean":data.mean(0).tolist(),"logdet":np.linalg.slogdet(cov)[1],
                          "precision":np.linalg.inv(cov).tolist()})
        for k,m in enumerate(model):
            score = typicality(cal[:,UNIQUE.index(m["members"][0]),r],model)[:,k]
            m["cutoff"] = upper_order(score,1-ALPHA)
        out["stages"][stage]=model
    save("reader.json",out)
    seal("reader-seal.json",["experiment.py","protocol.md","reader.json","../../semantic_history_e4/observer/shared.py",
         "../../semantic_history_e4/observer/frozen-start.json","../../semantic_history_e4/heldout/cases.py"])
    print("calibrated",out["ranges"],flush=True)


def expose():
    check("reader-seal.json")
    public, keys = [], []
    rng = random.Random(7423181)
    for init in INITS:
        for ep in EPISODES:
            t, b = start(init,ep), shared.make_batch(ep)
            for name in LAWS:
                ends, _ = run_case(t,b,name,False)
                for stage,z in zip(STAGES,ends):
                    key = rng.getrandbits(128).to_bytes(16,"big").hex()
                    public.append(dict(id=key,stage=stage,z=z.tolist()))
                    keys.append(dict(id=key,stage=stage,law=name,init=init,episode=ep))
    rng.shuffle(public)
    save_rows("inputs.jsonl",public)
    save_rows("key.jsonl",keys)
    seal("input-seal.json",["reader-seal.json","inputs.jsonl","key.jsonl"])


def predict():
    check("reader-seal.json")
    # The observer reads only the public collection; no test keys or batch replay.
    assert sha(HERE/"inputs.jsonl")==read("input-seal.json")["sha256"]["inputs.jsonl"]
    model = read("reader.json")
    predictions = []
    for r in load_rows("inputs.jsonl"):
        mixture = model["stages"][r["stage"]]
        sc = typicality(np.asarray(r["z"]),mixture)[0]
        names = [n for m,v in zip(mixture,sc) if v<=m["cutoff"] for n in m["members"]]
        ranges = [model["ranges"][n] for n in names]
        bounds = [min(l for l,_ in ranges),max(h for _,h in ranges)] if ranges else None
        decision = decide(bounds)
        # Baseline supplies a single binary answer even on overlapping histories.
        weights = np.exp(-sc)
        positive = np.array([np.mean([n in ("margin_transport","hybrid_graph") for n in m["members"] if n in UNIQUE]) for m in mixture])
        point = int(weights@positive > .5)
        predictions.append(dict(id=r["id"],candidates=names,bounds=bounds,decision=decision,point=point))
    save_rows("predictions.jsonl",predictions)
    seal("prediction-seal.json",["input-seal.json","reader-seal.json","predictions.jsonl"])


def decide(bounds):
    if not bounds:
        return -1
    if bounds[0]>THRESHOLD:
        return 1
    if bounds[1]<=THRESHOLD:
        return 0
    return -1


def reveal():
    check("reader-seal.json")
    check("input-seal.json")
    check("prediction-seal.json")
    inputs={r["id"]:r for r in load_rows("inputs.jsonl")}
    keys={(r["init"],r["episode"],r["law"],r["stage"]):r for r in load_rows("key.jsonl")}
    truth=[]
    for init in INITS:
        for ep in EPISODES:
            t, b = start(init,ep), shared.make_batch(ep)
            histories = {name:run_case(t,b,name,True) for name in LAWS}
            for name,(ends,rho) in histories.items():
                for j,stage in enumerate(STAGES):
                    k=keys[init,ep,name,stage]
                    assert np.array_equal(ends[j],np.array(inputs[k["id"]]["z"]))
                    compatible=[n for n,(v,_) in histories.items() if np.array_equal(v[j],ends[j])]
                    vals = [histories[n][1] for n in compatible]
                    bound = [min(vals),max(vals)]
                    truth.append(dict(**k,rho=rho,answer=int(rho>THRESHOLD),exact_laws=compatible,
                                      exact_bounds=bound,exact_answer=decide(bound)))
    save_rows("truth.jsonl",truth)
    seal("truth-seal.json",["prediction-seal.json","truth.jsonl"])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=("fit","expose","predict","reveal"))
    globals()[p.parse_args().stage]()

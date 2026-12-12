"""External, endpoint-conditioned predictor using changes to a public reference batch."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
OBS = ROOT.parent / "observer"
sys.path.insert(0, str(OBS))
import develop
import shared

PROBE = 418030
ARMS = ("prospective","posthoc")


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p, obj):
    with p.open("x") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)


def as_batch(r):
    return {k:torch.tensor(r[k],dtype=torch.long if k in ("y","pairs") else torch.float32)
            for k in ("x","y","pairs","weight")}


def physics(batch,reference):
    # Probe public development losses only, at a fixed public parameter point.
    # These calls never use the secret operator, its data, or its true update.
    kind=torch.tensor([0,1,1,1,2,2,2])
    strength=torch.tensor([0.,.15,.4,.85,.15,.4,.85])
    theta=reference.expand(7,-1).clone().detach().requires_grad_()
    return develop.displacement(theta,{k:v.unsqueeze(0).expand(7,*v.shape) for k,v in batch.items()},
                                kind,strength,False).detach()


def signature(batch,reference):
    before=physics(shared.make_batch(PROBE),reference)
    after=physics(batch,reference)
    rho=(after-before).norm(dim=-1)/(before.norm(dim=-1)+shared.EPS)
    cosine=F.cosine_similarity(before,after,dim=-1).clamp(-1,1)
    return torch.stack([rho,cosine],dim=-1)


class Mix(nn.Module):
    def __init__(self,end_visible):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(14+32*int(end_visible),48),nn.Tanh(),nn.Linear(48,7))
        self.end_visible=end_visible

    def forward(self,sig,z):
        x=torch.cat((sig.flatten(1),z),-1) if self.end_visible else sig.flatten(1)
        w=self.net(x).softmax(-1)
        return (w.unsqueeze(-1)*sig).sum(1)


def build_pool(first,n):
    return develop.development_pool(first,n)


def arrays(pool,arm,ref,shift):
    z,d,y=develop.endpoints(pool,shift if arm=="prospective" else torch.zeros_like(shift),arm=="prospective")
    lookup={tuple(torch.tensor(desc).tolist()):signature(shared.intervene(shared.make_batch(PROBE),desc),ref)
            for desc in develop.DESCS}
    return z.detach(), torch.stack([lookup[tuple(v)] for v in d.tolist()]), y.detach()


def fit():
    torch.manual_seed(8190)
    shift=torch.tensor(read(OBS/"frozen-start.json")["offset"])
    pools=[build_pool(first,size) for first,size in ((5700000,3072),(5710000,768))]
    saved={}
    dev={}
    for arm in ARMS:
        ref=pools[0][0].mean(0)+(shift if arm=="prospective" else 0)
        z,s,y=arrays(pools[0],arm,ref,shift)
        mu=z.mean(0)
        sd=z.std(0).clamp_min(.01)
        z=(z-mu)/sd
        vz,vs,vy=arrays(pools[1],arm,ref,shift)
        saved[arm]=dict(mu=mu,sd=sd,ref=ref)
        dev[arm]={}
        for flag,name in ((True,"endpoint"),(False,"d_only")):
            torch.manual_seed(8191)
            model=Mix(flag)
            opt=torch.optim.Adam(model.parameters(),lr=.003)
            indices=torch.Generator().manual_seed(8192)
            for _ in range(600):
                idx=torch.randint(len(s),(128,),generator=indices)
                pred=model(s[idx],z[idx])
                loss=F.smooth_l1_loss(pred,y[idx],beta=.05)
                opt.zero_grad()
                loss.backward()
                opt.step()
            saved[arm][name]=model.state_dict()
            with torch.no_grad():
                residual=(model(vs,(vz-mu)/sd)-vy).abs()
            dev[arm][name]=residual.mean(0).tolist()
            if flag:
                saved[arm]["q90"]=residual.kthvalue(min(len(vz),int(.9*(len(vz)+1))+1),dim=0).values
    torch.save(saved,ROOT/"weights.pt")
    write(ROOT/"dev.json",dev)
    deps=["protocol.md","predictor.py","weights.pt","dev.json","../observer/frozen-start.json",
          "../observer/shared.py","../observer/develop.py","../observer/manifest.json"]
    write(ROOT/"manifest.json",dict(files={p:digest(ROOT/p) for p in deps},probe=PROBE))
    print(digest(ROOT/"manifest.json"),dev,flush=True)


def family(batch):
    # Check if this public probe action has an exact representation on the three axes.
    ref=shared.make_batch(PROBE)
    weight=float((batch["weight"]-1)[ref["y"]==1].mean())
    a,b=ref["x"][:,1],batch["x"][:,1]
    scale=float((a@b)/(a@a)-1)
    if not -.80001<=weight<=.80001 or not -.75001<=scale<=.75001:
        return "outside"
    for i in range(9):
        test=shared.intervene(ref,(i/8,max(-.8,min(.8,weight)),max(-.75,min(.75,scale))))
        if all(torch.allclose(test[k],batch[k],rtol=1e-5,atol=1e-6) for k in ref):
            return "identity" if i==0 and abs(weight)+abs(scale)<1e-6 else "axis"
    return "outside"


def predict(input_file, sig_file):
    for p,d in read(ROOT/"manifest.json")["files"].items():
        if digest(ROOT/p)!=d:
            raise ValueError(p)
    records=[json.loads(l) for l in input_file.read_text().splitlines() if l.strip()]
    sigs={k:as_batch(v) for k,v in read(sig_file).items()}
    classes={k:family(v) for k,v in sigs.items()}
    weights=torch.load(ROOT/"weights.pt",weights_only=True)
    results=[]
    for arm,w in weights.items():
        rows=[r for r in records if r["arm"]==arm]
        lookup={k:signature(v,w["ref"]) for k,v in sigs.items()}
        x=torch.stack([lookup[r["query"]] for r in rows])
        z=torch.tensor([r["theta"] for r in rows])
        out={}
        for name in ("endpoint","d_only"):
            m=Mix(name=="endpoint")
            m.load_state_dict(w[name])
            with torch.no_grad():
                out[name]=m(x,(z-w["mu"])/w["sd"]).tolist()
        for r,p,b in zip(rows,out["endpoint"],out["d_only"]):
            results.append(dict(id=r["id"],arm=arm,rho=p[0],cosine=p[1],d_only=b))
    # Commit the two model-based rankings per factual endpoint before validation.
    groups=collections.defaultdict(list)
    by_id={(r["id"],r["arm"]):r for r in records}
    for pred in results:
        r=by_id[pred["id"],pred["arm"]]
        key=(pred["arm"],hashlib.sha256(torch.tensor(r["theta"],dtype=torch.float32).numpy().tobytes()).hexdigest())
        groups[key].append((pred,classes[r["query"]]))
    claims=[]
    for (arm,h),items in sorted(groups.items()):
        for baseline in (False,True):
            def prediction(r):
                return r["d_only"][0] if baseline else r["rho"]
            choices=[(abs(prediction(a)-prediction(b)),str(a["id"]),str(b["id"]),a,b)
                     for a,typ in items if typ=="outside" for b,typ2 in items if typ2=="axis"]
            if not choices:
                continue
            gap,_,_,a,b=max(choices,key=lambda v:v[:3])
            if prediction(a)<prediction(b):
                a,b=b,a
            claims.append(dict(arm=arm,theta_sha256=h,reader="d_only" if baseline else "endpoint",
                               larger_id=a["id"],smaller_id=b["id"],predicted_gap=gap,
                               abstain=gap<.10))
    preds=ROOT/"predictions.jsonl"
    with preds.open("x") as f:
        for r in results:
            f.write(json.dumps(r,allow_nan=False)+"\n")
    write(ROOT/"rank-claims.json",claims)
    write(ROOT/"commit.json",dict(manifest=digest(ROOT/"manifest.json"),inputs=digest(input_file),
          signatures=digest(sig_file),predictions=digest(preds),claims=digest(ROOT/"rank-claims.json"),
          n=len(results),n_claims=len(claims)))
    print(read(ROOT/"commit.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("fit","predict"))
    p.add_argument("files",type=Path,nargs="*")
    args=p.parse_args()
    if args.mode=="fit":
        fit()
    else:
        predict(*args.files)

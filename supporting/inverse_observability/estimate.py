"""Decode anonymized restricted observations. Full probabilities are isolated in audit.py."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"active_budget_policy"))
from policy import CONFIG, membership, top5_lower

CHANNELS=("greedy","set5","top1p","top2p","top5p")


def load(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))


def read_effects(ids, prob, channel):
    if channel == "greedy":
        return (ids[:,:,1:,0] != ids[:,:,:1,0]).astype(float)
    if channel == "set5":
        common = (ids[:,:,0:1,:,None] == ids[:,:,1:,None,:]).any(-1).sum(-1)
        return 1-common/5
    k={"top1p":1,"top2p":2,"top5p":5}[channel]
    return top5_lower(ids[...,:k],prob[...,:k])


def cells(plan, effects):
    groups=defaultdict(list)
    for idx,(stage,n,d,t) in enumerate(plan):
        groups[stage,n,d].append(idx)
    out=[]
    for (stage,n,d),ix in groups.items():
        edit=effects[ix].mean(0)
        out.append((stage,n,d,len(ix),float(edit[0,0]+edit[1,1]),float(edit[0,1]+edit[1,0])))
    return out


def design(data, vector=False):
    groups=defaultdict(list)
    for stage,n,d,count,own,cross in data:
        groups[stage,d].append((n,count,own,cross))
    x_all,y_all=[],[]
    coverage=True
    for (_,d),rows in sorted(groups.items()):
        valid=[r for r in rows if vector or r[2]>0]
        coverage &= (4*len(valid)>=3*len(rows))
        if not valid:
            continue
        n,counts,own,cross=np.array(valid).T
        y=np.column_stack((own,cross)) if vector else (cross/own)[:,None]
        x=membership(n.astype(int),d)
        x=(x-np.average(x,axis=1,weights=counts)[:,None])*np.sqrt(counts)
        y=(y-np.average(y,axis=0,weights=counts))*np.sqrt(counts)[:,None]
        x_all.append(x)
        y_all.append(y)
    if not x_all:
        return np.empty((len(CONFIG),0)),np.empty((0,2 if vector else 1)),False
    return np.concatenate(x_all,axis=1),np.vstack(y_all),bool(coverage)


def stable_r2(y,pred):
    # Axis 0 indexes candidates; remaining axes index cells and response components.
    norm=float((y*y).sum())
    return (pred*(2*y[None,:,:]-pred)).sum(axis=(1,2))/norm if norm>1e-24 else None


def decode(data, vector=False):
    train=[r for r in data if r[0] in ("fit","supp")]
    x,y,ok=design(train,vector)
    slopes=(x@y)/np.maximum((x*x).sum(1)[:,None],1e-24)
    if not vector:
        slopes=np.maximum(0.,slopes)
    ranks=stable_r2(y,x[:,:,None]*slopes[:,None,:])
    if not ok or ranks is None:
        return dict(accepted=False,configs=[],reason="insufficient_fit")
    wins=np.flatnonzero(ranks.max()-ranks<=1e-10)
    ok=bool(np.all(np.linalg.norm(slopes[wins],axis=1)>0))
    far={}
    for section in (("near","far"),("near",),("far",)):
        xt,yt,coverage=design([r for r in data if r[0] in section],vector)
        scores=stable_r2(yt,xt[wins,:,None]*slopes[wins,None,:])
        score=float(scores.min()) if scores is not None else None
        far["+".join(section)]=score
        ok &= coverage and score is not None and (score>=.1 if len(section)==2 else score>0)
    return dict(accepted=bool(ok),configs=CONFIG[wins].tolist(),fit=float(ranks.max()),far=far)


def main():
    plan=load(HERE/"inputs_64019.json")["plan"]
    paths=sorted((HERE/"restricted").glob("*.npz"))
    assert len(paths)==12
    out={}
    for path in paths:
        with np.load(path) as f:
            assert set(f.files)=={"ids","prob"}
            ids,prob=f["ids"],f["prob"]
        assert ids.shape==prob.shape==(333,2,3,5)
        views={}
        for ch in CHANNELS:
            data=cells(plan,read_effects(ids,prob,ch))
            views[ch]=decode(data)
            if ch=="top5p":
                views["top5_vector"]=decode(data,True)
        out[path.stem]=views
    sealed=HERE/"restricted_decisions.json"
    prior=sealed.read_bytes() if sealed.exists() else None
    write(sealed,out)
    if prior is not None:
        assert prior==sealed.read_bytes()
    (HERE/"restricted_decisions.sha256").write_text(hashlib.sha256(sealed.read_bytes()).hexdigest()+"\n")


if __name__=="__main__":
    main()

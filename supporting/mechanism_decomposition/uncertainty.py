"""Conditional paired cell bootstrap of the published W8 sign reversal; no new inference."""
from pathlib import Path
import sys,json
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"inverse_observability"))
from estimate import read_effects, membership,CONFIG
D=HERE.parent/"inverse_observability"


def main():
    rows=json.loads((D/"inputs_83047.json").read_text())["plan"]
    groups={}
    for i,(s,n,d,t) in enumerate(rows):
        if s in ("near","far"):
            groups.setdefault((s,n,d),[]).append(i)
    assert all(len(v)==5 for v in groups.values())
    indices=np.array(list(groups.values()))
    config=CONFIG.tolist().index([3,8,2])
    keys=list(groups)
    x=np.array([membership([n],d)[config,0] for s,n,d in keys])
    for grp in {(s,d) for s,_,d in keys}:
        ix=np.array([(s,d)==grp for s,n,d in keys]);x[ix]-=x[ix].mean()
    rng=np.random.default_rng(19876)
    samples=rng.integers(0,5,(4000,len(keys),5))
    sampled=np.take_along_axis(np.broadcast_to(indices,samples.shape),samples,axis=2)
    results={}
    for spec in json.loads((D/"truth_83047.json").read_text()):
        if not spec["space"]:continue
        uid=spec["uid"]
        with np.load(D/"audit_only"/f"{uid}.npz") as f:p=f["prob"].astype(float)
        full=(abs(p[:,:,1:]-p[:,:,:1])).sum(-1)/2
        with np.load(D/"restricted"/f"{uid}.npz") as f: limited=read_effects(f["ids"],f["prob"],"top5p")
        coeff=[]
        for e in (full,limited):
            own=e[:,0,0]+e[:,1,1]
            coeff.append((own[sampled].mean(-1)*x).sum(-1)/(x*x).sum())
        item={}
        for name,boots in zip(("full","top5","top5_minus_full"),(*coeff,coeff[1]-coeff[0])):
            item[name]=np.quantile(boots,[.025,.5,.975]).tolist()
        results[uid]=item
    (HERE/"w8_bootstrap.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    main()

"""Render views of the same forward passes. Holdout targets remain separate from calibration."""
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
TRACKS=("top5","top1p","full")


def softmax(z):
    a=np.exp(z-z.max(axis=-1,keepdims=True))
    return a/a.sum(axis=-1,keepdims=True)


def lower(ids,p):
    bx,by=ids[:,:,:1],ids[:,:,1:]
    px,py=p[:,:,:1],p[:,:,1:]
    match=bx[...,None]==by[...,None,:]
    cx=np.maximum(0,np.minimum(px[...,-1],1-px.sum(-1)))
    cy=np.maximum(0,np.minimum(py[...,-1],1-py.sum(-1)))
    ux=np.where(match.any(-1),(match*py[...,None,:]).sum(-1),cy[...,None])
    uy=np.where(match.any(-2),(match*px[...,None]).sum(-2),cx[...,None])
    return np.maximum(np.maximum(0,px-ux).sum(-1),np.maximum(0,py-uy).sum(-1))


def features(p,panel):
    ids=np.argsort(-p,axis=-1,kind="stable")[...,:5]
    top=np.take_along_axis(p,ids,-1)
    effect=[lower(ids,top),lower(ids[...,:1],top[...,:1]),np.abs(p[:,:,1:]-p[:,:,:1]).sum(-1)/2]
    trajectories=np.stack([np.stack((v[:,0,0]+v[:,1,1],v[:,0,1]+v[:,1,0]),-1) for v in effect])
    coords=np.unique(panel[:,:2],axis=0)
    grid=np.stack([trajectories[:,np.all(panel[:,:2]==a,axis=1)].mean(1) for a in coords],axis=1)
    return grid,trajectories


def main():
    rng=np.random.default_rng(418617)
    for folder in ("calibration","reference","truth"):
        (HERE/folder).mkdir(exist_ok=True)
    key={}
    for path in sorted((HERE/"arrays").glob("*.npz")):
        uid=path.stem
        spec=json.loads(path.with_suffix(".json").read_text())
        with np.load(path) as f:
            modes=f["models"].tolist()
            p=softmax(f["logits"].astype(float))
            phi=np.stack([features(v,f["panel"])[0] for v in p])
        i=lambda names:[modes.index(n) for n in names]
        unknown=rng.permutation(["1K","1V","11"]).tolist()
        key[uid]=unknown
        if spec["split"]=="hold":
            ref=i(["00","01","10"])
            np.savez_compressed(HERE/"reference"/path.name,phi=phi[ref],p=p[ref])
            np.savez_compressed(HERE/"reference"/f"blind_{uid}.npz",phi=phi[i(unknown)])
        else:
            idx=i(["00","01","10","11","1K","1V"])
            np.savez_compressed(HERE/"calibration"/path.name,phi=phi[idx],p=p[idx])
    (HERE/"truth/key.json").write_text(json.dumps(key))
    assert len(key)==18


if __name__=="__main__":
    main()

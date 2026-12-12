"""No held joint-response or treatment key is read by this program."""
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def scale(d,y,axes):
    return (d*y).sum(axis=axes)/np.maximum(1e-15,(d*d).sum(axis=axes))


def simplex(x):
    z=np.sort(x,axis=-1)[...,::-1]
    v=(np.cumsum(z,axis=-1)-1)/np.arange(1,z.shape[-1]+1)
    rho=(z>v).sum(axis=-1)-1
    th=np.take_along_axis(v,rho[...,None],axis=-1)
    return np.maximum(0,x-th)


def main():
    dev=[np.load(v) for v in sorted((HERE/"calibration").glob("*.npz"))]
    phi=np.stack([v["phi"] for v in dev]); pr=np.stack([v["p"] for v in dev])
    b=scale(phi[:,1]-phi[:,0],phi[:,3]-phi[:,2],(0,2))
    bp=float(scale(pr[:,1]-pr[:,0],pr[:,3]-pr[:,2],None))
    templates=(phi[:,[4,5,3]]-phi[:,2:3]).mean(0)
    path=HERE/"forecasts"; path.mkdir(exist_ok=True)
    seals={}; pred_labels={}
    for v in sorted((HERE/"reference").glob("*.npz")):
        if v.stem.startswith("blind_"):continue
        uid=v.stem
        with np.load(v) as f:
            a,r,s=f["phi"]; p0,pround,ps=f["p"]
        atten=np.clip(s[...,:1]/np.maximum(a[...,:1],.05),0,1)
        pred=np.stack([s+r-a,s,s+b[:,None,:]*(r-a),s+atten*(r-a)])
        distp=np.stack([simplex(ps+pround-p0),ps,simplex(ps+bp*(pround-p0))])
        with np.load(HERE/"reference"/f"blind_{uid}.npz") as f:
            cases=f["phi"]-s
        # Independent decisions; no permutation constraint or labels at inference.
        err=((cases[:,None]-templates[None])**2).mean(axis=(-2,-1))
        ix=err.argmin(axis=1)
        ix[np.isclose(err,err.min(axis=1,keepdims=True),rtol=0,atol=1e-14).sum(axis=1)>1]=-1
        pred_labels[uid]=ix.tolist()
        fn=path/v.name
        np.savez_compressed(fn,phi=pred,p=distp)
        seals[uid]=hashlib.sha256(fn.read_bytes()).hexdigest()
    obj=dict(coeff=b.tolist(),probability_coefficient=bp,forecast_hashes=seals,labels=pred_labels)
    out=path/"sealed.json"
    out.write_text(json.dumps(obj,indent=2))
    (path/"sealed.sha256").write_text(hashlib.sha256(out.read_bytes()).hexdigest())
    assert len(seals)==10


if __name__=="__main__":
    main()

"""Recompute each finite ridge model using scalar-contraction products independent of BLAS matmul flags."""
import json
import numpy as np
import curves as c


def main():
    tr,va=c.mat("train"),c.mat("valid")
    results={}
    with np.load(c.HERE/"dictionary.npz") as model:
        for arm in c.ARMS:
            p={k.split("_",1)[1]:model[k] for k in model.files if k.startswith(arm+"_")}
            d=c.pick(tr,c.groups(tr,arm));v=c.pick(va,c.groups(va,arm))
            y=d["curve"][:,c.EVEN].astype(float)
            x=c.features(d["z"].astype(float),p["zmu"],p["zsd"])-p["xmu"]
            gram=np.einsum("ni,nj->ij",x,x,optimize=False)
            rhs=np.einsum("ni,nj->ij",x,(y-p["ref"]).reshape(len(y),-1),optimize=False)
            w=np.linalg.solve(gram+len(x)*float(p["ridge"])*np.eye(len(gram)),rhs)
            feat=c.features(v["z"].astype(float),p["zmu"],p["zsd"])-p["xmu"]
            truth=v["curve"][:,c.EVEN]
            pred=np.einsum("ni,ij->nj",feat,w,optimize=False).reshape(truth.shape)+p["ref"]
            validation=float(np.mean((pred-truth)**2))
            info=json.loads((c.HERE/"fit.json").read_text())[arm]
            delta=float(np.max(abs(p["weights"]-w)))
            err=abs(validation-min(info["validation_mse"]))
            assert np.isfinite(p["weights"]).all() and delta<1e-10 and err<1e-10
            results[arm]=dict(max_weight_delta=delta,selected_validation_mse_error=err)
    print(results)
    return results


if __name__=="__main__":
    print(json.dumps(main(),indent=2))

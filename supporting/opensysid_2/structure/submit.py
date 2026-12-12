"""Submit endpoint-only four-point and eight-point forecasts before opening any test responses."""
import json
import numpy as np
import curves as c

MIDPOINTS=(c.GRID[1:]+c.GRID[:-1])/2


def forecast():
    with np.load(c.DATA/"test-public.npz") as public, np.load(c.HERE/"dictionary.npz") as m:
        results={}
        for arm in c.ARMS:
            rows=public["arm"]==arm
            z=public["z"][rows]
            p={k.split("_",1)[1]:m[k] for k in m.files if k.startswith(arm+"_")}
            features=c.features(z,p["zmu"],p["zsd"])-p["xmu"]
            five=(features@p["weights"]).reshape(-1,5,4)+p["ref"]
            results[arm+"_id"]=public["id"][rows]
            for name,grid in (("four",c.GRID[c.ODD]),("eight",MIDPOINTS)):
                results[arm+"_"+name]=c.interp(five,grid)
                results[arm+"_"+name+"_prior"]=c.interp(p["ref"][None],grid)
        return results


if __name__=="__main__":
    out=c.HERE/"endpoint-submission.npz"
    if out.exists():
        with np.load(out) as f:
            for k,v in forecast().items():assert np.array_equal(f[k],v)
    else:
        np.savez_compressed(out,**forecast())
        c.save(c.HERE/"endpoint-submission-seal.json",dict(predictions=c.sha(out),public=c.sha(c.DATA/"test-public.npz"),
          dictionary_seal=c.sha(c.HERE/"seal.json"),script=c.sha(c.HERE/"submit.py")))
    print(c.sha(out))

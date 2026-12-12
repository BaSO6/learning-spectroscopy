"""Post-reveal diagnostic of local linearization versus substituting future batches."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import causal as c


def worker(init):
    torch.set_num_threads(1)
    model=c.core.make_model(init)
    saved=torch.load(c.E2/f"checkpoint-{init}.pt",weights_only=True)
    predicted=c.load_np(f"prediction-{init}.npz")
    observed=c.load_np(f"observed-{init}.npz")
    rows=[]
    for arm in c.ARMS:
        start=saved["base"] if arm=="plain" else c.e1.add(saved["base"],saved["prep"])
        for seed in c.TEST:
            bank=c.batches(seed)
            ab,ba,mid=c.initial(model,start,seed)
            x=(c.packed(ba)-c.packed(ab))[None,:]
            scale=c.EPS/float(x.norm())
            ds=c.batched_vectors(x,mid)
            ends=[{k:(p.double()+sgn*scale*ds[k][0]/2).float() for k,p in mid.items()} for sgn in (-1,1)]
            small_v,small_s=c.realized(model,[tuple(ends)],bank)
            oracle_v,oracle_s,_=c.tangent(model,mid,x,bank)
            key=f"{arm}_s{seed}_"
            surrogate=(predicted[key+"vector"][-1,0],predicted[key+"sem"][-1,0])
            oracle=(oracle_v[64][0],oracle_s[64][0])
            for mag,gain,y,s in [
                ("full",1,observed[key+"vector"][-1,0],observed[key+"sem"][-1,0]),
                ("small",scale,small_v[64][0],small_s[64][0])]:
                for ref,(p,q) in [("surrogate",surrogate),("oracle",oracle)]:
                    rows.append(dict(init=init,episode=seed,arm=arm,amplitude=mag,reference=ref,
                                     initial_norm=float(x.norm())*gain,
                                     relative_l2=float(np.linalg.norm(gain*p-y)/np.linalg.norm(y)),
                                     semantic_mae=float(np.mean(abs(gain*q-s)))))
    return rows


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[row for group in pool.map(worker,c.INITS) for row in group]
    summary={}
    for a in c.ARMS:
        summary[a]={}
        for mag in ("full","small"):
            summary[a][mag]={}
            for ref in ("surrogate","oracle"):
                subset=[r for r in rows if (r["arm"],r["amplitude"],r["reference"])==(a,mag,ref)]
                summary[a][mag][ref]={m:float(np.mean([r[m] for r in subset]))
                                      for m in ("initial_norm","relative_l2","semantic_mae")}
    c.write("scale_check.json",{"status":"Post-reveal explanatory diagnostic",
             "direction":"Same natural BA-minus-AB direction, centered at the same midpoint",
             "small_actual_norm":c.EPS,"summary":summary,"rows":rows})
    print(summary)

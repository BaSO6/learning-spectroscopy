"""Recompute paired E4-C prediction errors and finite-intervention contrasts."""
import numpy as np


def param_scores(v,y,initial_norm):
    norm=np.linalg.norm(y)
    vn=np.linalg.norm(v)
    return {"relative_l2":float(np.linalg.norm(v-y)/norm),
            "cosine":float(np.sum(v*y)/(norm*vn)) if vn else 0.,
            "gain_error":float(abs(norm-vn)/initial_norm)}


def sem_scores(v,y):
    return {"semantic_mae":float(np.mean(abs(v-y))),
            "semantic_q0_abs_error":float(abs(v[0]-y[0])),
            "semantic_q1_abs_error":float(abs(v[1]-y[1])),
            "semantic_sign_hit":float(np.mean((np.sign(v)==np.sign(y)) & (abs(y)>1e-8)))}


def compute(root,inits,arms,seeds,lengths,cases):
    rows=[]
    for init in inits:
        with (np.load(root/f"development-{init}.npz") as dev,
              np.load(root/f"prediction-{init}.npz") as pred,
              np.load(root/f"observed-{init}.npz") as truth):
            for arm in arms:
                p=arm+"_"
                mean_vec,mean_sem,mean_gain=[dev[p+k] for k in ("mean_vector","mean_sem","mean_gain")]
                for seed in seeds:
                    k=f"{p}s{seed}_"
                    xs=pred[k+"dx"]
                    sem0=pred[k+"sem0"]
                    pv,ps,identity=[pred[k+s] for s in ("vector","sem","identity_projection")]
                    yv,ys=truth[k+"vector"],truth[k+"sem"]
                    if np.any(sem0[1:]!=0) or np.max(abs(np.linalg.norm(xs[1:],axis=1)-.08))>1e-6:
                        raise ValueError("Initial intervention mismatch")
                    for t,length in enumerate(lengths):
                        for j,case in enumerate(cases):
                            x=xs[j]; norm0=np.linalg.norm(x)
                            y=yv[t,j].astype(np.float64); s=ys[t,j]
                            pvectors={"hvp":pv[t,j].astype(np.float64),"identity":x,
                                      "mean_gain":mean_gain[t,j]*x,"group_mean":mean_vec[t,j],
                                      "zero":np.zeros_like(x)}
                            semantics={"hvp":ps[t,j],"constant_semantic":sem0[j],
                                       "identity_projection":identity[t,j],"group_mean":mean_sem[t,j],
                                       "mean_gain_projection":mean_gain[t,j]*identity[t,j],
                                       "zero":np.zeros(2)}
                            row={"init":init,"seed":seed,"arm":arm,"case":case,"length":length,
                                 "actual_gain":float(np.linalg.norm(y)/norm0),
                                 "predicted_gain":float(np.linalg.norm(pvectors["hvp"])/norm0),
                                 "actual_semantic":float(np.mean(s)),
                                 "predicted_semantic":float(np.mean(ps[t,j]))}
                            for name,v in pvectors.items():
                                row.update({name+"_"+m:z for m,z in param_scores(v,y,norm0).items()})
                            for name,v in semantics.items():
                                row.update({name+"_"+m:z for m,z in sem_scores(v,s).items()})
                            rows.append(row)
    rng=np.random.default_rng(15273)
    ni,ne=len(inits),len(seeds)
    wi=rng.multinomial(ni,np.full(ni,1/ni),5000)
    we=rng.multinomial(ne,np.full(ne,1/ne),5000)
    def est(values):
        arr=np.asarray(values,dtype=float).reshape(ni,ne)
        ci=np.quantile(np.einsum("bi,ie,be->b",wi,arr,we,optimize=False)/(ni*ne),[.025,.975])
        return {"mean":float(arr.mean()),"ci95":ci.tolist(),"by_init":arr.mean(1).tolist()}
    cols=[c for c in rows[0] if c not in ("init","seed","arm","case","length")]
    out={}; primary={}
    for arm in arms:
        out[arm]={}
        matrices={}
        for case in cases:
            out[arm][case]={}
            for length in lengths:
                use=[r for r in rows if (r["arm"],r["case"],r["length"])==(arm,case,length)]
                if [(r["init"],r["seed"]) for r in use]!=[(i,e) for i in inits for e in seeds]:
                    raise ValueError("Missing or misaligned held-out cell")
                d={c:np.array([r[c] for r in use]) for c in cols}
                out[arm][case][str(length)]={c:est(v) for c,v in d.items()}
                if length==64: matrices[case]=d
        z=matrices["natural"]
        primary[arm]={}
        for k in ("identity","group_mean","mean_gain","zero"):
            primary[arm][k+"_minus_hvp_relative_l2"]=est(z[k+"_relative_l2"]-z["hvp_relative_l2"])
        for k in ("constant_semantic","identity_projection","group_mean","mean_gain_projection","zero"):
            primary[arm][k+"_minus_hvp_semantic_mae"]=est(z[k+"_semantic_mae"]-z["hvp_semantic_mae"])
        for which in ("actual","predicted"):
            primary[arm][which+"_high_minus_low_gain"]=est(matrices["high"][which+"_gain"]-
                                                               matrices["low"][which+"_gain"])
            primary[arm][which+"_aligned_minus_random_semantic"]=est(
                matrices["semantic"][which+"_semantic"]-matrices["random"][which+"_semantic"])
        primary[arm]["high_above_one_fraction"]=est(matrices["high"]["actual_gain"]>1.)
        primary[arm]["low_below_one_fraction"]=est(matrices["low"]["actual_gain"]<1.)
    return {"initializations":list(inits),"evaluation_episodes":list(seeds),"rows":len(rows),
            "primary":primary,"conditions":out}

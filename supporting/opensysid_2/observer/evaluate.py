"""Independent readout fit, observation-only submission, and paired trajectory scoring."""
import argparse
from pathlib import Path
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent
MAIN = HERE.parent / "main"
ARMS = ("A", "B", "C")
STATES = ("z", "history", "z24", "partial", "linear")
TARGETS = ("curve", "curve_ref")
LAMBDAS = (.0001, .001, .01, .1)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))


def data(path):
    return np.load(path, allow_pickle=False)


def observations(d, state, mask):
    if state == "history":
        b = d["history"][mask]
        return b.reshape(len(b), -1).astype(float)
    if state == "partial":
        b = d["history"][mask]
        return np.concatenate([b[:,0,:2], b[:,1,2:4], b[:,2,4:]], axis=1).astype(float)
    return d["z24" if state=="z24" else "z"][mask].astype(float)


def product(a, b):
    return np.einsum("ik,kj->ij", a, b, optimize=False)


def add_features(x, projection):
    if not projection.size:
        return x
    return np.concatenate([x, np.tanh(product(x, projection))], axis=1)


def fit_one(x, y, vx, vy, only_linear):
    mu, sd = x.mean(0), np.maximum(x.std(0), 1e-6)
    ym = y.mean(0)
    x = (x-mu)/sd
    vx = (vx-mu)/sd
    candidates = [np.empty((x.shape[1], 0))]
    rng = np.random.default_rng(69324 + x.shape[1])
    if not only_linear:
        candidates.append(rng.normal(0,1/np.sqrt(x.shape[1]),(x.shape[1],64)))
    best = None
    for projection in candidates:
        features = add_features(x, projection)
        fmean = features.mean(0)
        features = features-fmean
        gram = product(features.T, features) / len(y)
        moment = product(features.T, y-ym) / len(y)
        val = add_features(vx, projection) - fmean
        for penalty in LAMBDAS:
            coef = np.linalg.solve(gram + penalty*np.eye(len(gram)), moment)
            risk = float(np.mean(np.square(product(val, coef) + ym - vy)))
            if best is None or risk < best[0]:
                best = risk, dict(mu=mu,sd=sd,ym=ym,projection=projection,fmean=fmean,coef=coef,penalty=penalty)
    return best


def fit():
    tr, va = data(MAIN/"train.npz"), data(MAIN/"valid.npz")
    arrays, selected = {}, {}
    assert not (set(tr["seed"]) & set(va["seed"]))
    for arm in ARMS:
        i, j = tr["arm"].astype(str)==arm, va["arm"].astype(str)==arm
        for target in TARGETS:
            y, vy = tr[target][i].astype(float), va[target][j].astype(float)
            for state in STATES:
                k=f"{arm}/{target}/{state}"
                risk, model = fit_one(observations(tr,state,i), y.reshape(len(y),-1), observations(va,state,j),
                                      vy.reshape(len(vy),-1), state=="linear")
                for name, val in model.items():
                    arrays[f"{k}/{name}"]=val
                selected[k]=dict(validation_mse=risk,ridge=model["penalty"],nonlinear=bool(model["projection"].size))
    np.savez_compressed(HERE/"readers.npz",**arrays)
    save_json(HERE/"frozen.json", dict(files={f.name:digest(f) for f in [HERE/"protocol.md",Path(__file__),HERE/"readers.npz"]},
                development={s:digest(MAIN/f"{s}.npz") for s in ("train","valid")},selection=selected))


def submit(public_file):
    seal=json.loads((HERE/"frozen.json").read_text())
    assert all(digest(HERE/n)==v for n,v in seal["files"].items())
    with data(public_file) as d, data(HERE/"readers.npz") as m:
        arms=d["arm"].astype(str)
        result={"arm":arms, "z":d["z"]}
        for arm in ARMS:
            mask=arms==arm
            for t in TARGETS:
                for state in STATES:
                    prefix=f"{arm}/{t}/{state}/"
                    x=(observations(d,state,mask)-m[prefix+"mu"])/m[prefix+"sd"]
                    features=add_features(x,m[prefix+"projection"])-m[prefix+"fmean"]
                    pred=product(features, m[prefix+"coef"])+m[prefix+"ym"]
                    result[prefix+"y"]=pred.reshape(len(x),9,4)
                    result[prefix+"prior"]=m[prefix+"ym"].reshape(9,4)
        np.savez_compressed(HERE/"submission.npz",**result)
    save_json(HERE/"receipt.json",dict(predictions=digest(HERE/"submission.npz"),public=digest(public_file),frozen=digest(HERE/"frozen.json")))


def errors(pred, y):
    dif=pred-y
    return np.mean(dif*dif,axis=(1,2))


def centered(x):
    return (x-x[...,4:5,:])[...,np.arange(9)!=4,:]


def describe(draws, alpha=.05):
    return {"point":float(draws[0]),"interval":np.quantile(draws[1:],[alpha/2,1-alpha/2]).tolist()}


def grid_boot(keys, active):
    keys=keys[active]
    a,ai=np.unique(keys[:,0],return_inverse=True)
    b,bi=np.unique(keys[:,1],return_inverse=True)
    g=len(a)*len(b)
    ids=ai*len(b)+bi
    count=np.bincount(ids,minlength=g)
    if min(count)==0: raise ValueError("Bootstrap requires a complete initialization by episode grid")
    rng=np.random.default_rng(883124)
    w_i=rng.multinomial(len(a),np.full(len(a),1/len(a)),4000)
    w_e=rng.multinomial(len(b),np.full(len(b),1/len(b)),4000)
    w=np.concatenate((np.ones((1,g)),(w_i[:,:,None]*w_e[:,None,:]).reshape(-1,g)),axis=0)/g
    def evaluate(x):
        cell=np.bincount(ids,weights=x[active],minlength=g)/count
        return np.einsum("ij,j->i",w,cell,optimize=False)
    return evaluate


def score():
    d, sub=data(MAIN/"test.npz"),data(HERE/"submission.npz")
    assert digest(HERE/"submission.npz")==json.loads((HERE/"receipt.json").read_text())["predictions"]
    assert np.array_equal(sub["arm"],d["arm"].astype(str)) and np.array_equal(sub["z"],d["z"])
    order={}
    for arm in ARMS:
        ix=np.where(sub["arm"]==arm)[0]
        keys=np.stack([d[k][ix] for k in ("seed","episode","family","task")],axis=1)
        # Histories with replicated seeds must additionally agree on the early coefficients.
        beta=d["beta"][ix]
        sort=np.lexsort(tuple(beta[:,j] for j in (2,1,0))+tuple(keys[:,j] for j in (3,2,1,0)))
        order[arm]=ix,sort
        if arm=="A":
            refkeys=keys[sort]
            refbeta=beta[sort]
            target=d["curve"][ix][sort]
        else:
            assert np.array_equal(refkeys,keys[sort]) and np.allclose(refbeta,beta[sort])
        assert np.allclose(target,d["curve_ref"][ix][sort],atol=1e-7)
    families,tasks=refkeys[:,2],refkeys[:,3]
    splits=dict(known=(families<2)&(tasks<2),new_task=(families<2)&(tasks==2),
                new_family=(families>=2)&(tasks<2),joint=(families>=2)&(tasks==2),
                joint_f2=(families==2)&(tasks==2),joint_f3=(families==3)&(tasks==2))
    results={}
    for split,active in splits.items():
        est=grid_boot(refkeys,active)
        scores,metrics,curve_rms={}, {}, {}
        for arm,(ix,sort) in order.items():
            index=ix[sort]
            for t in TARGETS:
                y=d[t][index].astype(float)
                curve_rms[f"{arm}/{t}"]=float(np.sqrt(np.mean(y[active]**2)))
                for state in STATES:
                    pfx=f"{arm}/{t}/{state}/"
                    pred=sub[pfx+"y"][sort]
                    prior=sub[pfx+"prior"]
                    mse=est(errors(pred,y))
                    prior_mse=est(errors(prior,y))
                    ce=est(errors(centered(pred),centered(y)))
                    ce_base=est(errors(centered(prior),centered(y)))
                    metrics[pfx[:-1]]=dict(mse=describe(mse),skill=describe(1-mse/prior_mse),
                                         action_shape_skill=describe(1-ce/ce_base))
                    scores[arm,t,state]=mse
            for name in ("accuracy","native_nll"):
                vals=d[name][index].reshape(len(index),-1).mean(1)
                scores[arm,name]=est(vals)
        diffs={}
        for ctrl in ("A","B"):
            for t in TARGETS:
                x=scores[ctrl,t,"z"]-scores["C",t,"z"]
                diffs[f"C-{ctrl}/{t}"]=dict(mse_reduction=describe(x,.05/4),
                    relative=describe(x/scores[ctrl,t,"z"],.05/4))
        osd1={}
        for arm in ARMS:
            for richer,other in (("history","z"),("history","z24"),("partial","z")):
                x=scores[arm,"curve",other]
                osd1[f"{arm}/{richer}-{other}"]=describe((x-scores[arm,"curve",richer])/x,.05/2)
        guards={}
        for ctrl in ("A","B"):
            for m in ("accuracy","native_nll"):
                guards[f"C-{ctrl}/{m}"]=describe(scores["C",m]-scores[ctrl,m],.05/2)
        results[split]=dict(rows_per_arm=int(active.sum()),metrics=metrics,curve_rms=curve_rms,differences=diffs,
                            history_relative_mse_reduction=osd1,guards=guards)
    main=results["joint"]
    passes=all(v["relative"]["interval"][0]>0 for v in main["differences"].values())
    passes=passes and all(main["metrics"][f"C/{t}/z"]["skill"]["interval"][0]>0 for t in TARGETS)
    passes=passes and main["guards"]["C-A/accuracy"]["interval"][0]>-.02 and main["guards"]["C-A/native_nll"]["interval"][1]<.05
    out=dict(independent_osd4_full_gate=bool(passes),splits=results)
    save_json(HERE/"results.json",out)
    print(json.dumps(dict(full_gate=passes,diff=main["differences"],history=main["history_relative_mse_reduction"],guard=main["guards"]),indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("fit","submit","score"))
    parser.add_argument("--public",type=Path,default=MAIN/"test-public.npz")
    opt=parser.parse_args()
    if opt.stage=="fit": fit()
    if opt.stage=="submit": submit(opt.public)
    if opt.stage=="score": score()

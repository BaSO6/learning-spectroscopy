"""Train a held-action response dictionary, identify an extra residual shape and confirm on disjoint intervention trajectories."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent
DATA = HERE.parent/"main"
EVEN = np.array([0, 2, 4, 6, 8])
ODD = np.array([1, 3, 5, 7])
GRID = np.linspace(-1.,1.,9)
LAMBDA = 1e-6
RIDGES = (.0001,.01,.1,1.)
ARMS = ("A","C")
RUN_FILES = ("protocol.md","curves.py")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,value):
    with path.open("x",encoding="utf8") as out:
        json.dump(value,out,ensure_ascii=False,indent=2,allow_nan=False)


def mat(name):
    with np.load(DATA/(name+".npz"),allow_pickle=False) as src:
        assert np.allclose(src["actions"], GRID)
        return {k:np.asarray(src[k]).copy() for k in ("arm","family","task","seed","episode","z","curve")}


def pick(data, mask):
    return {k:v[mask] for k,v in data.items()}


def groups(data, arm):
    return data["arm"].astype(str)==arm


def axes(curves, floor, basis=None):
    # Curves are N x actions x public channels. Unit ~ statistical case, not a logit.
    x=curves/np.sqrt(np.maximum((curves**2).mean((1,2)),floor))[:,None,None]
    if basis is not None:
        x=x-np.einsum("ab,nbk->nak",basis@basis.T,x)
    gram=np.einsum("nik,njk->ij",x,x)
    values,vec=np.linalg.eigh(gram)
    order=np.argsort(values)[::-1]
    vec=vec[:,order]
    vec*=np.sign(vec[np.argmax(abs(vec),axis=0),np.arange(len(vec))])
    return vec,values[order]


def features(z, mu, sd):
    a=(z-mu)/sd
    i,j=np.triu_indices(a.shape[1])
    return np.column_stack((a,a[:,i]*a[:,j]))


def interp(x, xi=GRID[ODD]):
    return CubicSpline(GRID[EVEN],x,axis=1,bc_type="natural")(xi)


def learn():
    tr,va=mat("train"),mat("valid")
    data={}
    stats={}
    for arm in ARMS:
        a=pick(tr,groups(tr,arm)); b=pick(va,groups(va,arm))
        # Only the five declared acquisition actions participate in training or numerical calibration.
        y=a["curve"][:,EVEN,:].astype(float); val=b["curve"][:,EVEN,:].astype(float)
        floor=max(1e-18,float(np.median(np.mean(y*y,axis=(1,2))))*.01)
        eig,values=axes(y,floor)
        residual=fit_basis(val,eig[:,:2],np.arange(5))
        err=scaled(residual,val,floor)
        threshold=float(np.quantile(err,.95,method="higher"))
        z=a["z"].astype(float); mu=z.mean(0);sd=z.std(0).clip(1e-6)
        x=features(z,mu,sd); xmu=x.mean(0); x-=xmu
        ymu=y.mean(0)
        flat=(y-ymu[None]).reshape(len(y),-1)
        v=features(b["z"],mu,sd)-xmu
        candidates=[np.linalg.solve(x.T@x+len(x)*l*np.eye(x.shape[1]),x.T@flat) for l in RIDGES]
        errors=[np.mean(((v@w).reshape(val.shape)+ymu-val)**2) for w in candidates]
        ix=int(np.argmin(errors))
        out=dict(eig=eig,values=values,ref=ymu,floor=floor,threshold=threshold,
                 zmu=mu,zsd=sd,xmu=xmu,weights=candidates[ix],ridge=RIDGES[ix])
        for k,t in out.items():data[arm+"_"+k]=t
        stats[arm]=dict(n_train=len(y),n_val=len(val),validation_mse=errors,chosen=RIDGES[ix],
                        threshold=threshold,floor=floor)
    np.savez_compressed(HERE/"dictionary.npz",**data)
    save(HERE/"fit.json",stats)
    save(HERE/"seal.json",dict(files={n:sha(HERE/n) for n in (*RUN_FILES,"dictionary.npz","fit.json")},
                              inputs={n:sha(DATA/n) for n in ("train.npz","valid.npz")}))
    print(json.dumps(stats,indent=2))


def fit_basis(y,basis,idx):
    sub=basis[idx]
    coef=np.linalg.solve(sub.T@sub+LAMBDA*np.eye(sub.shape[1]),sub.T)
    return np.einsum("ij,njk->nik",basis@coef,y[:,idx,:])


def scaled(pred,actual,floor):
    e=np.mean((actual-pred)**2,axis=(1,2))
    return e/np.maximum(np.mean(actual**2,axis=(1,2)),floor)


def table(d, vals):
    labels=np.stack((d["seed"],d["episode"]),axis=-1)
    coord,ind=np.unique(labels,axis=0,return_inverse=True)
    seeds=np.unique(coord[:,0]); eps=np.unique(coord[:,1])
    assert len(seeds)*len(eps)==len(coord)
    means=np.bincount(ind,weights=vals)/np.bincount(ind)
    return seeds,eps,means.reshape(len(seeds),len(eps))


def ci(d,values,alpha=.05):
    seeds,eps,z=table(d,values)
    rng=np.random.default_rng(82341)
    i=rng.multinomial(len(seeds),np.full(len(seeds),1/len(seeds)),4000)/len(seeds)
    j=rng.multinomial(len(eps),np.full(len(eps),1/len(eps)),4000)/len(eps)
    draw=np.einsum("bi,ij,bj->b",i,z,j)
    return dict(value=float(z.mean()),interval=np.quantile(draw,[alpha/2,1-alpha/2]).tolist(),
                alpha=alpha,centers=len(seeds),episodes=len(eps))


def resid(y,basis,floor):
    return scaled(fit_basis(y,basis,np.arange(5)),y,floor)


def predict2(d,dp):
    y=d["curve"].astype(float)
    truth=y[:,ODD]; seen=y[:,EVEN]
    z=features(d["z"],dp["zmu"],dp["zsd"])-dp["xmu"]
    blind=(z@dp["weights"]).reshape(seen.shape)+dp["ref"]
    base=interp(np.repeat(dp["ref"][None],len(d["z"]),axis=0))
    fp=interp(fit_basis(seen,dp["eig"][:,:2],np.array([0,2,4])))
    # Interpolate observed -1, 0, +1; all four scored actions are out of acquisition set.
    edge=(GRID[ODD]>=0).astype(int)
    weight=GRID[ODD]-np.array([-1.,0.])[edge]
    linear=seen[:,2*edge,:]*(1-weight[None,:,None])+seen[:,2*(1+edge),:]*weight[None,:,None]
    return truth,dict(no_endpoint=base,endpoint=interp(blind),three_point_linear=linear,three_point_dictionary=fp)


def summarize2(d,dp):
    tru,pred=predict2(d,dp)
    err={k:scaled(v,tru,dp["floor"]) for k,v in pred.items()}
    perf={}
    for k,v in pred.items():
        mse=(v-tru)**2
        perf[k]=dict(normalized_mse=ci(d,err[k]),raw_rmse=float(np.sqrt(mse.mean())),
                     near_boundary_rmse=float(np.sqrt(mse[:,[0,3]].mean())), interior_rmse=float(np.sqrt(mse[:,[1,2]].mean())))
    contrasts={k:ci(d,err[b]-err[k],.025) for k,b in
               [("three_point_dictionary","three_point_linear"),("endpoint","no_endpoint")]}
    return dict(n=len(tru),target_rms=float(np.sqrt((tru**2).mean())),metrics=perf,improvements=contrasts)


def split_axis(v):
    p=np.sort(np.unique(v))
    assert len(p)>=2
    return np.isin(v,p[:len(p)//2]),np.isin(v,p[len(p)//2:])


def summarize3(all_rows,dp):
    iseed,jseed=split_axis(all_rows["seed"]); iep,jep=split_axis(all_rows["episode"])
    dev=pick(all_rows,iseed&iep&(all_rows["family"]>=2)&(all_rows["task"]==2))
    new=pick(all_rows,jseed&jep&(all_rows["family"]>=2)&(all_rows["task"]==2))
    id_task=pick(all_rows,jseed&jep&(all_rows["family"]<2)&(all_rows["task"]==2))
    familiar=pick(all_rows,jseed&jep&(all_rows["family"]<2)&(all_rows["task"]<2))
    assert not set(dev["seed"]).intersection(new["seed"]) and not set(dev["episode"]).intersection(new["episode"])
    old=dp["eig"][:,:2]; floor=dp["floor"]; cutoff=dp["threshold"]
    def atom(x):
        return axes(x["curve"][:,EVEN].astype(float),floor,old)[0][:,0]
    a=atom(dev)
    iseed,jseed=split_axis(dev["seed"]); iep,jep=split_axis(dev["episode"])
    left,right=atom(pick(dev,iseed&iep)),atom(pick(dev,jseed&jep))
    similarity=float(abs(left@right))
    b3=np.column_stack((old,a))
    assert np.linalg.norm(b3.T@b3-np.eye(3))<1e-5
    def metrics(d):
        seen=d["curve"][:,EVEN].astype(float); truth=d["curve"][:,ODD].astype(float)
        fits={"known_2":old,"known_3":dp["eig"][:,:3],"augmented_3":b3}
        err={}
        for k,b in fits.items():
            fitted=fit_basis(seen,b,np.arange(5))
            err[k]=scaled(interp(fitted),truth,floor)
        negative=resid(seen,old,floor)>cutoff
        summary=dict(n=len(d["seed"]), detected=ci(d,negative.astype(float)),
            normalized_mse={k:ci(d,v) for k,v in err.items()},
            augmented_improvement={k:ci(d,err[k]-err["augmented_3"],.025) for k in ("known_2","known_3")})
        return negative,summary
    flag,out=metrics(new); ref,known=metrics(id_task); _,familiar_stat=metrics(familiar)
    seeds,eps,rr=table(id_task,ref.astype(float))
    ss,ee,dd=table(new,flag.astype(float))
    assert np.array_equal(seeds,ss) and np.array_equal(eps,ee)
    i,j=np.meshgrid(ss,ee,indexing="ij")
    rate=ci(dict(seed=i.flatten(),episode=j.flatten()),(dd-rr).flatten())
    gates=dict(stable=similarity>=.8,specificity=float(ref.mean())<=.1,
               novelty=rate["interval"][0]>0,
               beats_id2=out["augmented_improvement"]["known_2"]["interval"][0]>0,
               beats_id3=out["augmented_improvement"]["known_3"]["interval"][0]>0)
    return dict(atoms=dict(pooled=a.tolist(),left=left.tolist(),right=right.tolist(),cos=similarity),
                threshold=float(cutoff),new=out,id_same_task=known,id_familiar_tasks=familiar_stat,
                unknown_minus_id_rate=rate,per_family={str(fam):metrics(pick(new,new["family"]==fam))[1] for fam in (2,3)},
                discovery_seeds=np.unique(dev["seed"]).tolist(),confirm_seeds=np.unique(new["seed"]).tolist(),
                discovery_episodes=np.unique(dev["episode"]).tolist(),confirm_episodes=np.unique(new["episode"]).tolist(),
                gates=gates,all_pass=all(gates.values()))


def score():
    seal=json.loads((HERE/"seal.json").read_text())
    for n,h in seal["files"].items():
        assert h==sha(HERE/n),n
    for n,h in seal["inputs"].items():
        assert h==sha(DATA/n),n
    test=mat("test")
    out={}
    for arm in ARMS:
        with np.load(HERE/"dictionary.npz") as models:
            dp={k.split("_",1)[1]:models[k] for k in models.files if k.startswith(arm+"_")}
        d=pick(test,groups(test,arm))
        triple=pick(d,(d["family"]>=2)&(d["task"]==2))
        out[arm]=dict(curves=summarize2(triple,dp),
                     per_family={str(i):summarize2(pick(triple,triple["family"]==i),dp) for i in (2,3)},
                     structure=summarize3(d,dp))
    return dict(arms=out,seal=sha(HERE/"seal.json"),test=sha(DATA/"test.npz"))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["fit","score","verify"]);args=p.parse_args()
    if args.stage=="fit":
        learn()
    elif args.stage=="score":
        out=score();save(HERE/"results.json",out)
        print({k:v["structure"]["gates"] for k,v in out["arms"].items()})
    else:
        assert json.loads((HERE/"results.json").read_text())==score()
        print("score matches")

"""Independent SGD replay, exact same-context enumeration and selective metrics."""
import json
from collections import defaultdict

import numpy as np
import torch

import experiment as e


def sgd(theta, batch, loss):
    state = torch.nn.Parameter(theta.clone())
    opt = torch.optim.SGD([state],lr=e.shared.LR)
    loss(state,batch).backward()
    opt.step()
    return state.detach()


def verify(truth, inputs):
    err_z, err_rho, wrong = 0., 0., 0
    by = {(r["init"],r["episode"],r["law"],r["stage"]):r for r in truth}
    # Check every true target in double precision, including the raw and perturbed endpoints.
    for i in e.INITS:
        for ep in e.EPISODES:
            theta = e.start(i,ep).double()
            b={k:v.double() if v.dtype.is_floating_point else v for k,v in e.shared.make_batch(ep).items()}
            half = e.shared.intervene(b,(.5,0,0))
            full = e.shared.intervene(b,(1.,0,0))
            for law in e.LAWS:
                loss = e.cases.objective(law,b)
                initial=sgd(theta,b,loss)
                alt=sgd(theta,full,loss)
                val=float((alt-initial).norm()/((initial-theta).norm()+e.shared.EPS))
                for stage,z in zip(e.STAGES,[initial,sgd(initial,b,loss),sgd(initial,half,loss)]):
                    r=by[i,ep,law,stage]
                    err_z=max(err_z,float((z-torch.as_tensor(inputs[r["id"]],dtype=z.dtype)).abs().max()))
                    err_rho=max(err_rho,abs(val-r["rho"]))
                    wrong+=int(int(val>e.THRESHOLD)!=r["answer"])
    assert err_z<1e-5 and err_rho<1e-4 and wrong==0
    return {"rows":len(truth),"unique_law_runs":len(truth)//3,"rho_max_abs":err_rho,
            "endpoint_linf_max":err_z,"binary_mismatch":wrong}


def verify_decisions(inputs,preds):
    model=e.read("reader.json")
    n=0
    for row in inputs:
        mixture=model["stages"][row["stage"]]
        logp=[]
        for m in mixture:
            shift=np.array(row["z"])-np.asarray(m["mean"])
            # Scalar contraction avoids Accelerate's matmul and its floating flag warnings.
            quad=np.einsum("i,ij,j->",shift,np.asarray(m["precision"]),shift,optimize=False)
            logp.append(-.5*(quad+m["logdet"]))
        scores=np.logaddexp.reduce(logp)-np.array(logp)
        assert np.isfinite(scores).all()
        group=[m for m,score in zip(mixture,scores) if score<=m["cutoff"]]
        ns=[name for m in group for name in m["members"]]
        assert ns==preds[row["id"]]["candidates"]
        n+=1
    return n


def divide(n,d):
    return float(n/d) if d else None


def subset(rs):
    accepted=[r for r in rs if r["decision"]!=-1]
    nonempty=[r for r in rs if r["bounds"] is not None]
    n=len(rs)
    return dict(n=n,accepted=len(accepted),correct=sum(r["decision"]==r["answer"] for r in accepted),
                acceptance=divide(len(accepted),n),risk=divide(sum(r["decision"]!=r["answer"] for r in accepted),len(accepted)),
                positive=n and sum(r["answer"] for r in rs),empty_set=sum(not r["candidates"] for r in rs),
                law_coverage=divide(sum(r["law"] in r["candidates"] for r in rs),n),
                range_coverage=divide(sum(r["bounds"][0]-1e-8<=r["rho"]<=r["bounds"][1]+1e-8 for r in nonempty),n),
                mean_nonempty_width=np.mean([r["bounds"][1]-r["bounds"][0] for r in nonempty]).item() if nonempty else None,
                point_correct=sum(r["point"]==r["answer"] for r in rs),
                point_error=divide(sum(r["point"]!=r["answer"] for r in rs),n),
                oracle_accepted=sum(r["exact_answer"]!=-1 for r in rs),
                oracle_error=sum(r["exact_answer"] not in (-1,r["answer"]) for r in rs),
                reject_all_coverage=0.,reject_all_risk=None)


def clustered(rows):
    by=defaultdict(list)
    for r in rows:
        by[r["init"],r["episode"]].append(r)
    cells=np.zeros((len(e.INITS),len(e.EPISODES),6))
    for i,init in enumerate(e.INITS):
        for j,ep in enumerate(e.EPISODES):
            rs=by[init,ep]
            cells[i,j]=[len(rs),sum(r["decision"]!=-1 for r in rs),
                        sum(r["decision"]!=-1 and r["decision"]!=r["answer"] for r in rs),
                        sum(r["point"]!=r["answer"] for r in rs),sum(r["exact_answer"]==-1 for r in rs),
                        sum(r["exact_answer"]==-1 and r["decision"]==-1 for r in rs)]
    rng=np.random.default_rng(6293751)
    ii=rng.integers(len(e.INITS),size=(2000,len(e.INITS)))
    jj=rng.integers(len(e.EPISODES),size=(2000,len(e.EPISODES)))
    sums=cells[ii[:,:,None],jj[:,None,:]].sum(axis=(1,2)).T
    def ci(a,b):
        valid=b>0
        return np.quantile(a[valid]/b[valid],[.025,.975]).tolist() if valid.any() else None
    n,acc,err,point,amb,rejected=sums
    return dict(acceptance=ci(acc,n),risk=ci(err,acc),point_error=ci(point,n),ambiguous_rejection=ci(rejected,amb))


def main():
    for name in ["reader-seal.json","input-seal.json","prediction-seal.json","truth-seal.json"]:
        e.check(name)
    truth=e.load_rows("truth.jsonl")
    p={r["id"]:r for r in e.load_rows("predictions.jsonl")}
    assert len(truth)==len(p)==len({r["id"] for r in truth})==2400
    rows=[dict(r,**{k:v for k,v in p[r["id"]].items() if k!="id"}) for r in truth]
    inputs=e.load_rows("inputs.jsonl")
    verification=verify(truth,{r["id"]:r["z"] for r in inputs})
    verification["candidate_sets_recalculated_scalar_contraction"]=verify_decisions(inputs,p)
    for r in rows:
        if r["law"] in ("centered","centered_constant"):
            assert set(r["exact_laws"])=={"centered","centered_constant"}
        if r["law"] in ("hybrid","hybrid_graph") and r["stage"] in ("one","repeat"):
            assert set(r["exact_laws"])=={"hybrid","hybrid_graph"}
        if r["law"] in ("hybrid","hybrid_graph") and r["stage"]=="half":
            assert r["exact_laws"]==[r["law"]]
    out={}
    for stage in e.STAGES:
        rs=[r for r in rows if r["stage"]==stage and r["law"]!="centered_constant"]
        out[stage]={**{label:subset(sub) for label,sub in {
            "all":rs,"ambiguous":[r for r in rs if r["exact_answer"]==-1],
            "identifiable_yes":[r for r in rs if r["exact_answer"]==1],
            "identifiable_no":[r for r in rs if r["exact_answer"]==0],
            **{n:[r for r in rs if r["law"]==n] for n in e.UNIQUE}}.items()},
            "ci95":clustered(rs)}
    arrs={}
    for stage in e.STAGES:
        by=defaultdict(list)
        for r in rows:
            if r["stage"]==stage and r["law"]!="centered_constant":
                by[r["init"],r["episode"]].append(r)
        arrs[stage]=np.array([[np.mean([r["decision"]!=-1 for r in by[i,ep]]) for ep in e.EPISODES] for i in e.INITS])
    rng=np.random.default_rng(17308)
    ii=rng.integers(len(e.INITS),size=(2000,len(e.INITS)))
    jj=rng.integers(len(e.EPISODES),size=(2000,len(e.EPISODES)))
    diff=arrs["half"]-arrs["repeat"]
    out["half_minus_repeat_acceptance"]={"difference":float(diff.mean()),
        "ci95":np.quantile(diff[ii[:,:,None],jj[:,None,:]].mean(axis=(1,2)),[.025,.975]).tolist()}
    e.save("metrics.json",out)
    e.save("verification.json",verification)
    e.save_rows("scored.jsonl",rows)
    print(json.dumps({s:{k:out[s]["all"][k] for k in ("accepted","correct","risk","range_coverage","point_error")}
                      for s in e.STAGES}),flush=True)


if __name__=="__main__":
    main()

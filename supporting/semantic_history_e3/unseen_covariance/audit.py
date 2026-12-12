"""Independently recount native outputs/CIs and replay held-out objectives on the fixed panel."""
from concurrent.futures import ProcessPoolExecutor
import json
import math
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F

import confirm as c


def heldout(model, state, data):
    with torch.no_grad():
        logits, h, y = c.original.e2.core._numeric(model, state, data, "eval")
        centered = h - h.mean(0)
        cov = centered.T @ centered / (len(y) - 1)
        squared = (cov - torch.eye(h.shape[1], dtype=h.dtype)*0.2).square().sum()
        ce = F.cross_entropy(logits,y)
        return dict(ce=float(ce), squared_covariance_error=float(squared), covariance_loss=float(ce+.4*squared))


def replay(job):
    init, chosen = job
    original = c.original
    model = original.e2.core.make_model(init)
    saved = torch.load(original.E2 / f"checkpoint-{init}.pt", map_location="cpu", weights_only=True)
    start = original.e2.e1.add(saved["base"],saved["prep"])
    rows = []
    for seed in c.TEST:
        data = original.e2.core.episode(seed)
        batches = [original.trajectory.suffix_batch(seed,i) for i in range(1,65)]
        for first in (0,1):
            original_state=original.trajectory.trace(model,start,seed,bool(first),[0])[0]
            for name, objective, lr in zip(c.RULES, ("familiar","covariance","covariance"), (.08,.08,chosen)):
                state=original_state
                for batch in batches:
                    if name=="covariance_fixed":
                        state,_=c.fixed_step(model,state,batch,objective,lr)
                    else:
                        state,_=original.update(model,state,batch,objective,"sgd")
                with torch.no_grad():
                    tokens=[list(original.e2.e1.greedy(model,state,q)) for q in (0,1)]
                rows.append(dict(init=init,seed=seed,first=first,condition=name,tokens=tokens,
                                 before=heldout(model,original_state,data),after=heldout(model,state,data)))
    return rows


def main():
    seal=c.sealed()
    result_path=c.ROOT/"results.json"
    data=json.loads(result_path.read_text())
    assert data["manifest_sha256"]==c.sha(c.ROOT/"manifest.json")
    # Recalculate cell means directly from native tokens. NumPy matmul emitted
    # floating-point flags on this host; avoid its BLAS path for the CI audit.
    rows={(k,r["init"],r["seed"],r["first"]):r for k,arr in data["rows"].items() for r in arr}
    assert len(rows)==len(c.RULES)*len(c.INITS)*len(c.TEST)*2
    mats={}
    for k in c.RULES:
        blocks=[]
        for i in c.INITS:
            for s in c.TEST:
                points=[]
                for first in (0,1):
                    z=rows[k,i,s,first]; seqs=list(map(tuple,z["tokens"]))
                    exact=sum(seqs[q]==c.original.e2.core.ANSWERS[q][first] for q in (0,1))/2
                    invalid=sum(seqs[q] not in c.original.e2.core.ANSWERS[q] for q in (0,1))/2
                    points.append((exact,invalid,mean(z["nll"]),z["ordinary_accuracy"],math.fsum(z["step_lengths"])))
                blocks.append([mean(x) for x in zip(*points)])
        mats[k]=np.asarray(blocks)
    w=c.e2_stats.bootstrap_weights(len(c.INITS),len(c.TEST))
    comparisons={k:(v,data["summary"]["conditions"][k]) for k,v in mats.items()}
    for code,other in (("fixed_minus_original","covariance_original"),("fixed_minus_familiar","familiar")):
        comparisons[code]=(mats["covariance_fixed"]-mats[other],data["summary"][code])
    error=0.
    for vals,stored in comparisons.values():
        for idx,key in enumerate(c.METRICS):
            draws=(w*vals[:,idx]).sum(axis=1)
            ci=np.quantile(draws,[.025,.975])
            error=max(error,abs(stored[key]["mean"]-vals[:,idx].mean()),
                      float(np.max(np.abs(ci-stored[key]["ci95"]))))
    assert error < 1e-11
    with ProcessPoolExecutor(max_workers=3) as pool:
        checks=[r for group in pool.map(replay, [(i,seal["chosen_fixed_lr"]) for i in c.INITS]) for r in group]
    for r in checks:
        assert r["tokens"]==rows[r["condition"],r["init"],r["seed"],r["first"]]["tokens"]
    objective={}
    for k in c.RULES:
        segment=[r for r in checks if r["condition"]==k]
        objective[k]={phase:{name:mean(r[phase][name] for r in segment)
                             for name in segment[0][phase]} for phase in ("before","after")}
    c.write(c.ROOT/"verification.json",dict(results_sha256=c.sha(result_path),
            replayed_endpoints=len(checks), scalar_greedy_replayed_sentences=2*len(checks),
            non_blas_ci_max_abs_error=error, independently_recounted_metrics=len(comparisons)*len(c.METRICS),
            exploratory_heldout_covariance_objective=objective))
    print("Independent audit",error, len(checks), objective)


if __name__=="__main__":
    main()

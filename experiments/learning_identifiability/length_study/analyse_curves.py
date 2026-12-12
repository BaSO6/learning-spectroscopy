"""Analyse measurements at the independent task level with paired bootstraps."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import expit, logit, ndtr

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"results"
TABLES = ROOT/"tables"
TABLES.mkdir(exist_ok=True)
ARMS = ("untouched","task_only","structured")
SEEDS = list(range(43101,43107))
DRAW = np.random.default_rng(142053).integers(0,6,(4000,6))


def quantize_change(baseline, change, bits):
    if bits==0:
        return change
    levels = 2**bits-1
    def quant_logits(x):
        grid = np.rint(expit(x)*levels)
        return logit(np.clip(grid,0.5,levels-0.5)/levels)
    return quant_logits(baseline+change)-quant_logits(baseline)


def noise_scores(seq,tok,seq_pred,tok_pred,sigma):
    vector = tok_pred-seq_pred
    sep = np.linalg.norm(vector,axis=-1)
    unit = vector/np.where(sep,sep,1)[...,None]
    midpoint = .5*(tok_pred+seq_pred)
    margin_s = np.sum((midpoint-seq)*unit,axis=-1)
    margin_t = np.sum((tok-midpoint)*unit,axis=-1)
    return ((ndtr(margin_s/sigma)+ndtr(margin_t/sigma))*.5,
            ndtr(sep/(2*sigma)),ndtr(np.linalg.norm(tok-seq, axis=-1)/(2*sigma)))


def first_reliable(accuracy):
    valid = np.logical_and.accumulate((accuracy>=.90)[...,::-1],axis=-1)[...,::-1]
    return np.where(np.any(valid,axis=-1), np.argmax(valid,axis=-1), 9)


def bounds(sample):
    return np.percentile(sample,[2.5,97.5],axis=0)


def contrast_stats(obs,pred):
    n = float(np.linalg.norm(obs))
    p = float(np.linalg.norm(pred))
    return dict(actual_norm=n,pred_norm=p,vector_error=float(np.linalg.norm(obs-pred)),
                relative_error=np.linalg.norm(obs-pred)/n if n else None,
                cosine=np.dot(obs,pred)/(n*p) if n*p else None)


def main():
    geometry, controlled, extra, sensitivity, primary, limits = [],[],[],[],[],[]
    per_item = {}
    for arm in ARMS:
        raw = json.loads((OUT/f"curve_{arm}.json").read_text())
        assert raw["arm"]==arm and len(raw["items"])==6
        baseline = np.array(raw["start"])
        assert baseline.shape==(24,)
        rows=sorted(raw["rows"],key=lambda r:(r["seed"],r["k"],r["swap"],r["sign"]))
        keys=[(r["seed"],r["k"],r["swap"],r["sign"]) for r in rows]
        assert len(set(keys))==len(keys)==216 and list(sorted({r["seed"] for r in rows}))==SEEDS
        assert all(sum(r["lengths"])==20 and abs(r["lengths"][0]-r["lengths"][1])==2*r["k"] for r in rows)
        values = [np.array([r[key] for r in rows]) for key in ("seq","tok","pred_seq","pred_tok")]
        assert all(v.shape==(216,24) and np.isfinite(v).all() for v in values)
        for i,r in enumerate(rows):
            k=r["k"]
            diff=values[1][i]-values[0][i]
            tangent=values[3][i]-values[2][i]
            g,h,signed_gap,agg_gap=r["norms"]
            grad_pred=(k/20)*signed_gap
            assert np.isclose(grad_pred,agg_gap,rtol=1e-4,atol=1e-8)
            geometry.append(dict(arm=arm,seed=r["seed"],delta=k/10,swap=r["swap"],sign=r["sign"],
                                 correct_length=r["lengths"][0],incorrect_length=r["lengths"][1],
                                 correct_grad_norm=g,incorrect_grad_norm=h,signed_gradient_gap=signed_gap,
                                 measured_gradient_gap=agg_gap,theory_gradient_gap=grad_pred,
                                 **contrast_stats(diff,tangent)))
        for r in raw["reweight"]:
            controlled.append(dict(arm=arm,seed=r["seed"],delta=r["k"]/10,orientation=r["orientation"],
                **contrast_stats(np.array(r["measured"]),np.array(r["predicted"]))))
        for r in raw["multistep"]:
            tangent=np.array(r["pred_tok"])-r["pred_seq"]
            for t in (1,3):
                diff=np.array(r[f"tok{t}"])-r[f"seq{t}"]
                extra.append(dict(arm=arm,seed=r["seed"],delta=r["k"]/10,swap=r["swap"],
                                  optimizer=r["optimizer"],steps=t,**contrast_stats(diff,t*tangent)))
        assert len(raw["reweight"])==108 and len(raw["multistep"])==36
        for bits in (0,8,12,16):
            transformed=[quantize_change(baseline,v,bits) for v in values]
            for budget in (1,3,6):
                vs=[v[:,:4*budget] for v in transformed]
                for sigma in (.001,.005,.01):
                    scores=noise_scores(*vs,sigma)
                    arrays=[v.reshape(6,9,4).mean(axis=2) for v in scores]
                    actual,projected,oracle=[v.mean(axis=0) for v in arrays]
                    sampled=arrays[0][DRAW].mean(axis=1)
                    lo,hi=bounds(sampled)
                    first=int(first_reliable(actual))
                    sampled_k=first_reliable(sampled)
                    label=dict(arm=arm,prob_bits=bits,prompts=budget,noise_sd=sigma)
                    for k in range(9):
                        record=dict(**label,delta=k/10,balanced_accuracy=actual[k],ci_low=lo[k],ci_high=hi[k],
                                    prospective_accuracy=projected[k],known_means_accuracy=oracle[k])
                        sensitivity.append(record)
                    q_low,q_high=np.quantile(sampled_k,[.025,.975],method="nearest")
                    def level(k):
                        return k/10 if k<9 else "unreached"
                    limits.append(dict(**label,min_delta=level(first),bootstrap_low=level(q_low),
                                       bootstrap_high=level(q_high),fraction_bootstrap_unreached=np.mean(sampled_k==9)))
                    if (bits,budget,sigma)==(0,6,.005):
                        per_item[arm]=arrays[0]
                        for i,seed in enumerate(SEEDS):
                            for k in range(9):
                                primary.append(dict(arm=arm,seed=seed,delta=k/10,balanced_accuracy=arrays[0][i,k],
                                    prospective_accuracy=arrays[1][i,k],known_means_accuracy=arrays[2][i,k]))
    paired=[]
    for left,right in (("task_only","untouched"),("structured","untouched"),("structured","task_only")):
        d=per_item[left]-per_item[right]
        lo,hi=bounds(d[DRAW].mean(axis=1))
        for k,mean in enumerate(d.mean(axis=0)):
            paired.append(dict(left=left,right=right,delta=k/10,accuracy_difference=mean,ci_low=lo[k],ci_high=hi[k]))
    for name,records in (("geometry",geometry),("fixed_gradients",controlled),("optimizer_steps",extra),
                         ("sensitivity",sensitivity),("thresholds",limits),("primary_per_item",primary),
                         ("paired_preparation",paired)):
        pd.DataFrame(records).to_csv(TABLES/f"{name}.csv",index=False)


if __name__=="__main__":
    main()

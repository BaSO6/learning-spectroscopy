"""Score endpoint submissions against the hidden key after checking the seals."""
import argparse
from collections import defaultdict
import json
import math

import numpy as np

from keys import (ARMS, N_EPISODES, N_INITS, N_VARIANTS, ROOT, SCHEDULES, TIMES,
                  create_json, load, sha)
from evaluate import read_gzip, verify_development

N_BOOT = 2400
EDGES=(("C","A"),("C","B"),("E","A"),("E","B"),("D_raw","D_base"),("D_raw","D_shuffle"))


def weights():
    rng = np.random.default_rng(616372)
    i = rng.multinomial(N_INITS,np.full(N_INITS,1/N_INITS),N_BOOT)
    e = rng.multinomial(N_EPISODES,np.full(N_EPISODES,1/N_EPISODES),N_BOOT)
    flat = (i[:,:,None]*e[:,None,:]).reshape(N_BOOT,-1) / (N_INITS*N_EPISODES)
    return np.vstack([np.full(flat.shape[1],1/flat.shape[1]),flat])


def interval(draws,alpha=.05):
    return dict(value=np.asarray(draws[0]).tolist(),ci95=np.quantile(draws[1:],[.025,.975],axis=0).tolist(),
                simultaneous=np.quantile(draws[1:],[alpha/2,1-alpha/2],axis=0).tolist())


def histories():
    verify_development()
    top=load(ROOT/"prediction-seal.json")
    ins=load(ROOT/"input-seal.json")
    assert sha(ROOT/"freeze.json")==top["freeze"]==ins["freeze"]
    assert top["input_seal"]==sha(ROOT/"input-seal.json")
    assert top["predictions"]==sha(ROOT/"predictions.jsonl.gz") and top["inputs"]==sha(ROOT/"inputs.jsonl.gz")
    assert ins["key"]==sha(ROOT/"private/truth.jsonl.gz") and ins["identities"]==sha(ROOT/"private/identities.json")
    hidden={r["id"]:r for r in read_gzip(ROOT/"private/truth.jsonl.gz")}
    rows=read_gzip(ROOT/"predictions.jsonl.gz")
    assert len(hidden)==len(rows)==top["n"] and len(set(r["id"] for r in rows))==len(rows)
    groups=defaultdict(dict)
    for r in rows:
        key=hidden.pop(r["id"])
        groups[r["regime"],r["arm"],r["t"]][key["init"],key["episode"],key["variant"]]=dict(**r,
            beta=key["beta"],accuracy=key["accuracy"])
    assert not hidden
    return groups


def full_stats(group,w):
    ids=sorted(group)
    g=N_INITS*N_EPISODES
    assert len(ids)==g*N_VARIANTS
    assert len(set((a,b) for a,b,_ in ids))==g and len(set(a for a,_,_ in ids))==N_INITS
    rows=[group[k] for k in ids]
    def a(key):
        x=np.asarray([r[key] for r in rows]);return x.reshape(g,N_VARIANTS,*x.shape[1:])
    def avg(x):
        return np.einsum("wg,g...->w...",w,x.mean(axis=1),optimize=False)
    y,p=a("beta"),a("pred")
    ybit=(y>.5).astype(int)
    assert (ybit.sum(axis=1)==N_VARIANTS//2).all()
    assert np.max(abs(y.mean(axis=1)-.5))<1e-6
    lo=a("high_logodds")
    words=a("words")
    truth=np.broadcast_to(np.array([[2,5,6,8,0],[3,5,6,8,0],[4,5,6,8,0]]),words.shape).copy()
    truth[:,:,:,2]+=ybit
    exact=(truth==words).all(axis=-1)
    invalid=(np.abs(words-truth)*np.array([1,1,0,1,1])).sum(axis=-1)>0
    invalid|=(words[:,:,:,2]!=6)&(words[:,:,:,2]!=7)
    c=.5
    err=abs(p-y)
    mse=avg((p-y)**2)
    mean_y=avg(y)
    yvar=avg(y*y)-mean_y*mean_y
    cond=np.logaddexp(0.,(1-2*ybit)*lo)
    full_sentence=np.where(ybit,a("high_sentence_nll"),a("low_sentence_nll"))
    # Wake up any bug mixing free generation with the scored polarity probability.
    assert np.max(abs(1/(1+np.exp(-np.clip(lo,-700,700)))-a("prob_high")))<5e-6
    controls=abs(c-y)
    exact_y1=avg(exact*ybit)*2
    exact_y0=avg(exact*(1-ybit))*2
    metrics=dict(mae=avg(err.mean(-1)),mae_axes=avg(err),mae_prior=avg(controls.mean(-1)),
                 mae_gain_prior=avg((controls-err).mean(-1)),r2=1-mse/yvar,
                 native_nll=avg(cond.mean(-1)),native_nll_axes=avg(cond),
                 sentence_nll=avg(full_sentence.mean(-1)),native_nll_gain_chance=math.log(2)-avg(cond.mean(-1)),
                 exact=avg(exact.mean(-1)),joint=avg(exact.all(axis=-1)),exact_axes=avg(exact),
                 true_positive=exact_y1,true_negative=exact_y0,invalid=avg(invalid.mean(-1)),
                 task=avg(a("accuracy")))
    summary={k:interval(v) for k,v in metrics.items()}
    return summary,{k:metrics[k] for k in ("mae","native_nll","task","exact","joint","native_nll_gain_chance","mae_gain_prior")}


def evaluate():
    groups=histories()
    w=weights()
    absolute={}
    saved={}
    for s in SCHEDULES:
        for t in TIMES:
            for a in ARMS:
                k=f"{s}/{a}/{t}"
                absolute[k],saved[s,a,t]=full_stats(groups[s,a,t],w)
    comparisons={}
    noninferiority={}
    verdict={}
    for s in SCHEDULES:
        tables={}
        for arm,control in EDGES:
            entry={}
            for metric in ("mae","native_nll"):
                diff=saved[s,control,64][metric]-saved[s,arm,64][metric]
                entry[metric]=interval(diff,.05/(2*len(EDGES)))
                entry[metric]["passes"]=entry[metric]["simultaneous"][0]>0
            for metric in ("exact","joint","task"):
                entry[metric]=interval(saved[s,arm,64][metric]-saved[s,control,64][metric])
            tables[f"{arm}-{control}"]=entry
        comparisons[s]=tables
        def positive(a,b,metric):
            return tables[f"{a}-{b}"][metric]["passes"]
        statistical={}
        for metric,margin in (("mae",.025),("native_nll",.035),("task",.02)):
            if metric=="task":
                d=saved[s,"A",64][metric]-saved[s,"C",64][metric]
            else:
                d=saved[s,"C",64][metric]-saved[s,"E",64][metric]
            upper=float(np.quantile(d[1:],1-.05/3))
            statistical[metric]=dict(difference=float(d[0]),upper=upper,margin=margin,passes=upper<margin)
        noninferiority[s]=statistical
        ok={a:{m:all(positive(a,b,m) for b in ("A","B")) for m in ("mae","native_nll")} for a in ("C","E")}
        verdict[s]=dict(positive_vs_A_and_B=ok,
                        C_reaches_E=all(v for item in ok.values() for v in item.values())
                                    and all(v["passes"] for v in statistical.values()),
                        D_specific={m:all(positive("D_raw",b,m) for b in ("D_base","D_shuffle"))
                             and absolute[f"{s}/D_raw/64"][test]["ci95"][0]>0
                             for m,test in (("mae","mae_gain_prior"),("native_nll","native_nll_gain_chance"))})
    time_change={}
    schedule_change={}
    for a in ARMS:
        schedule_change[a]={m:interval(saved["pre",a,64][m]-saved["mixed",a,64][m])
                                 for m in ("mae","native_nll")}
        for s in SCHEDULES:
            time_change[f"{s}/{a}"]={m:interval(saved[s,a,64][m]-saved[s,a,0][m])
                                 for m in ("mae","native_nll","exact","joint","task")}
    return dict(n_init=N_INITS,n_episode=N_EPISODES,n_variant=N_VARIANTS,n_boot=N_BOOT,
                total_endpoints=sum(len(v) for v in groups.values()),main_time=64,absolute=absolute,
                comparisons=comparisons,noninferiority=noninferiority,verdict=verdict,
                change_64_minus_0=time_change,mixed_error_reduction_vs_pre=schedule_change,
                assumptions="Two regimes assessed separately. Each regime has 12 confirmatory group contrasts, "
                            "including each of the two D-specific comparators; Bonferroni two-sided intervals. "
                            "Native NLL uses the conditional polarity at position 2 of the generated answer.",
                prediction_seal=sha(ROOT/"prediction-seal.json"))


if __name__=="__main__":
    ap=argparse.ArgumentParser(__doc__);ap.add_argument("--verify",action="store_true");args=ap.parse_args()
    result=evaluate()
    if args.verify:
        assert result==load(ROOT/"results.json")
    else:
        create_json(ROOT/"results.json",result)
    print(json.dumps(result["verdict"],indent=2))

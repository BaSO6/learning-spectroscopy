"""Audit on the same inputs, after the restricted forecasts have been sealed."""
from collections import Counter, defaultdict
import hashlib
import importlib.util
import math
import json
from pathlib import Path

import numpy as np
from estimate import CHANNELS, CONFIG, HERE, ROOT, cells, decode, design, load, read_effects, write


def original_estimator():
    spec=importlib.util.spec_from_file_location("archived_decoder",ROOT/"channel_audit/estimate.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.estimate


def classify(decision,gold):
    if gold is None:
        return "false_accept" if decision["accepted"] else "control_reject"
    if not decision["accepted"]:
        return "reject"
    if decision["configs"]==[gold]:
        return "exact"
    return "set_contains" if gold in decision["configs"] else "wrong"


def score_old(plan,effect,decoder):
    groups=defaultdict(list)
    for i,(s,n,d,t) in enumerate(plan):
        groups[s,n,d].append(i)
    records=[]
    for (s,n,d), idx in groups.items():
        ii,ij,ji,jj=effect[idx].mean(0).reshape(-1)
        records.append(dict(split=s,n=n,d=d,ii=ii,ij=ij,ji=ji,jj=jj,p_correct="nan"))
    return decoder(records)


def phase_audit(plan, full, lower, mass, gold):
    full_cells=cells(plan,full)
    lower_cells=cells(plan,lower)
    mass_cells=cells(plan,np.broadcast_to(mass[:,None,None]/2,lower.shape))
    agree=[a[4]>0 and b[4]>0 for a,b in zip(full_cells,lower_cells)]
    i=CONFIG.tolist().index(gold)
    fields={}
    for sec,held in (("train",False),("test",True)):
        pick=lambda r: (r[0] not in ("fit","supp"))==held
        full_grid=[r for r,v in zip(full_cells,agree) if v and pick(r)]
        low_grid=[r for r,v in zip(lower_cells,agree) if v and pick(r)]
        vis_grid=[r for r,v in zip(mass_cells,agree) if v and pick(r)]
        x, f, _=design(full_grid,True)
        _, l, _=design(low_grid,True)
        _, fr, _=design(full_grid,False)
        _, lr, _=design(low_grid,False)
        _, vis, _=design(vis_grid,True)
        fields[sec]=(x[i],np.column_stack((f,fr)),np.column_stack((l,lr)),vis[:,0])
    x,F,L,V=fields["test"]
    xt,Ft,Lt,_=fields["train"]
    coef=lambda a,b: np.sum(a*b)/max(1e-24,np.dot(a,a))
    def forecast(s,y):
        pred=x*s
        return float((pred*(2*y-pred)).sum()/max(1e-24,np.dot(y,y)))
    output={}
    for j,k in enumerate(("own","cross","ratio")):
        f,l=F[:,j],L[:,j]
        output[k]=dict(full_slope=float(coef(x,f)),lower_slope=float(coef(x,l)),
                       censoring_slope=float(coef(x,f-l)),
                       retained_shape_correlation=float(np.corrcoef(f,l)[0,1]),
                       relative_rms_error=float(np.linalg.norm(f-l)/max(1e-24,np.linalg.norm(f))),
                       held_r2_full=forecast(coef(xt,Ft[:,j]),f),
                       held_r2_lower=forecast(coef(xt,Lt[:,j]),l))
    output["visible_mass_slope"]=float(coef(x,V))
    return output


def diagonal(full,lower,probs,ids,visible,plan,gold):
    assert full.shape==lower.shape and np.max(lower-full)<4e-7
    assert np.array_equal(np.argsort(-probs,axis=-1,kind="stable")[...,:5],ids)
    assert np.array_equal(np.take_along_axis(probs,ids,axis=-1),visible)
    # No channel-specific candidate, slope or test position is tuned using the audit.
    mass=visible.sum(-1,dtype=float)
    return dict(pairs=int(full.size),visible_mass=float(mass.mean()),
                mean_tv_gap=float((full-lower).mean()),max_tv_gap=float((full-lower).max()),
                phase=phase_audit(plan,full,lower,mass.mean((1,2)),gold) if gold is not None else None)


def audit_group(fresh, cell_log):
    decoder=original_estimator()
    truth={}
    if fresh:
        plan=load(HERE/"inputs_64019.json")["plan"]
        restricted=load(HERE/"restricted_decisions.json")
        assert hashlib.sha256((HERE/"restricted_decisions.json").read_bytes()).hexdigest()==(HERE/"restricted_decisions.sha256").read_text().strip()
        for path in sorted(HERE.glob("truth_*.json")):
            truth.update({r["uid"]:r for r in load(path)})
        assert len(truth)==12
    else:
        old_rows=load(ROOT/"budget_pilot/query_plan.json")
        plan=[(r["split"],r["n"],r["d"],r["source"]) for r in old_rows]
        for r in load(ROOT/"position_confirmation/sealed_manifest.json")["truth"]:
            gold=None if r["mode"] in ("full","irregular") else [r["spans"][0],r["window"],r["phase"]]
            truth[r["endpoint"]]=dict(geometry=gold,mode=r["mode"],seed=r["seed"])
    counters=defaultdict(Counter)
    details=[]
    arms=defaultdict(dict)
    original_set=load(ROOT/"budget_pilot/results.json")["endpoints"]
    original_map={(r["run"],r["channel"]):r for r in original_set}
    for uid,t in truth.items():
        if fresh:
            with np.load(HERE/"audit_only"/f"{uid}.npz") as obs:
                raw=obs["prob"]
            with np.load(HERE/"restricted"/f"{uid}.npz") as obs:
                ids, visible=obs["ids"],obs["prob"]
        else:
            with np.load(ROOT/"channel_audit/records"/f"{uid}.npz") as obs:
                bank=obs["prob"]
                raw=np.stack([bank[r["cell"],:,:,r["source"],:] for r in old_rows])
            with np.load(ROOT/"budget_pilot/observations"/f"{uid}-top5.npz") as obs:
                ids,visible=obs["ids"],obs["probability"]
        prob=raw.astype(float)
        full=.5*np.abs(prob[:,:,1:]-prob[:,:,:1]).sum(-1)
        lower=read_effects(ids,visible,"top5p")
        gold=t["geometry"]
        result=diagonal(full,lower,raw,ids,visible,plan,gold)
        evaluated_full=cells(plan,full)
        evaluated_lower=cells(plan,lower)
        mass=visible.sum(axis=-1,dtype=float).mean((1,2))
        mass_grid=cells(plan,np.broadcast_to(mass[:,None,None]/2,lower.shape))
        for a,b,m in zip(evaluated_full,evaluated_lower,mass_grid):
            stage,n,d,count,s,c=a
            assert a[:4]==b[:4]==m[:4]
            sl,cl=b[4:]
            ratio=c/s if s>0 else None
            ratio_l=cl/sl if sl>0 else None
            cell_log.write(json.dumps(dict(cohort="fresh" if fresh else "archive",uid=uid,
                stage=stage,n=n,d=d,trials=count,top5_mass=m[4],full_S=s,full_C=c,
                top5_S=sl,top5_C=cl,missing_S=s-sl,missing_C=c-cl,
                full_ratio=ratio,top5_ratio=ratio_l,
                ratio_difference=ratio-ratio_l if ratio is not None and ratio_l is not None else None),
                allow_nan=False)+"\n")
        if fresh:
            decisions=dict(restricted[uid])
            data=cells(plan,full)
            decisions["full"]=decode(data)
            decisions["full_vector"]=decode(data,True)
            far=np.array([[r[4],r[5]] for r in data if r[0] in ("near","far")])
            far_low=np.array([[r[4],r[5]] for r in cells(plan,lower) if r[0] in ("near","far")])
            arms[t["seed"]][t["space"],t["rounds"]]=np.stack((far,far_low))
        else:
            decisions={ch:score_old(plan,read_effects(ids,visible,ch),decoder) for ch in CHANNELS}
            decisions["full"]=score_old(plan,full,decoder)
            for k,original in (("top5p","top5"),("greedy","greedy")):
                prior=original_map[uid,original]
                assert decisions[k]["accepted"]==prior["accepted"] and decisions[k]["configs"]==prior["configs"]
        for ch,dec in decisions.items():
            counters[ch][classify(dec,gold)]+=1
        details.append(dict(uid=uid,**{k:v for k,v in t.items() if k!="uid"},**result,
                            decisions={k:dict(outcome=classify(v,gold),accepted=v["accepted"],candidates=v["configs"]) for k,v in decisions.items()}))
    interactions={}
    for seed,tail in arms.items():
        base=tail[False,False]
        space=tail[True,False]
        rounds=tail[False,True]
        both=tail[True,True]
        predictions={"additive":space+rounds-base,"space_only":space,"round_only":rounds}
        interactions[seed]={}
        for i,ch in enumerate(("full","top5p")):
            interactions[seed][ch]={k:np.abs(v[i]-both[i]).mean(0).tolist() for k,v in predictions.items()}
    return dict(tallies=counters,details=details,paired_axes_mae=interactions)


def main():
    with (HERE/"phase_cells.jsonl").open("w") as cell_log:
        old=audit_group(False,cell_log)
        new=audit_group(True,cell_log)
    counts=load(ROOT/"budget_design/geometry.json")["number_of_classes_by_size"]
    tot=sum(int(s)*n for s,n in counts.items())
    entropy=-sum(n*(int(s)/tot)*math.log2(int(s)/tot) for s,n in counts.items())
    write(HERE/"audit.json",dict(archive=old,fresh=new,noiseless_template=dict(prior="uniform over triples",
          triples=tot,distinct=sum(counts.values()),input_bits=math.log2(tot),shape_bits=entropy,
          unresolved_bits=math.log2(tot)-entropy)))


if __name__=="__main__":
    main()

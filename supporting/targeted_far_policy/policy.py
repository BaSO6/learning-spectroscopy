"""Independent far tests of selected geometry and of windows that had tied on coarse data."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from reference import (ACTIVE_N, CONFIG, FIT_D, FIT_N, arrays, centered, choose, fit, grid,
                       membership, top5_lower)

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent / "targeted_far_builder" / "anonymous"
CLUSTERS = (tuple(range(96,104)),tuple(range(164,172)))
LABELS = ("n96","n164")


def store(name, value):
    path=HERE/name
    data=json.dumps(value,indent=2,sort_keys=True,allow_nan=False).encode()
    if path.exists() and data != path.read_bytes():
        raise ValueError(f"Immutable output {name} already differs.")
    path.write_bytes(data)
    return sha256(data).hexdigest()


def read(name):
    return json.loads((HERE/name).read_bytes())


def schedule(d):
    return (grid(CLUSTERS[0]+CLUSTERS[1],[d],range(30,35))
            +grid(CLUSTERS[0],[32],range(40,44))+grid(CLUSTERS[1],[32],range(40,43)))


def load(stage,uid,plan):
    with np.load(PUBLIC/stage/f"{uid}.npz") as z:
        assert set(z.files)=={"ids","probability"}
        ids,prob=z["ids"],z["probability"]
    assert ids.shape==prob.shape==(len(plan),2,3,5)
    cells=defaultdict(list)
    for (n,d,_), v in zip(plan,top5_lower(ids,prob)):
        group=stage if stage!="far" else LABELS[int(n in CLUSTERS[1])]
        cells[group,n,d].append((v[0,0]+v[1,1],v[1,0]+v[0,1]))
    return [(group,n,d,len(v),float(np.mean(v,axis=0)[0]),float(np.mean(v,axis=0)[1]))
            for (group,n,d),v in sorted(cells.items())]


def window_tie(frozen):
    candidates=CONFIG[frozen["indices"]]
    return bool(frozen["eligible"] and len(candidates)>1 and
                len(set(candidates[:,0]))==len(set(candidates[:,2]))==1)


def pos_test(cells, fit_event):
    r2={}
    for group in ("pooled",*LABELS):
        subset=cells if group=="pooled" else [r for r in cells if r[0]==group]
        y,mat,coverage=arrays(subset)
        sst=float(y@y)
        if not coverage or sst<=1e-24:
            r2[group]=None
            continue
        pred=mat[fit_event["indices"]]*np.array(fit_event["slope"])[:,None]
        values=(pred*(2*y-pred)).sum(1)/sst
        r2[group]=[float(min(values)),float(max(values))]
    accepted=(fit_event["eligible"] and all(x is not None for x in r2.values()) and
              r2["pooled"][0]>=.10 and min(r2[g][0] for g in LABELS)>0.)
    return dict(accepted=bool(accepted),configs=CONFIG[fit_event["indices"]].tolist(),r2=r2)


def local_window_race(rows, event):
    y,x,coverage=arrays(rows)
    ids=event["indices"]
    pred=x[ids]*np.array(event["slope"])[:,None]
    sse=((pred-y)**2).sum(1)
    distances=((pred[:,None,:]-pred[None,:,:])**2).sum(2)
    result=dict(candidate_indices=ids,sse=sse.tolist(),curve_squared_distances=distances.tolist(),
                denominator_coverage=coverage,lowest_sse_indices=[],winner=None)
    if not coverage:
        return result
    smallest=float(min(sse))
    winners=np.flatnonzero(sse-smallest<=1e-12)
    result["lowest_sse_indices"]=[ids[i] for i in winners]
    if len(winners)!=1:
        return result
    w=int(winners[0])
    other=np.arange(len(ids))!=w
    dist=distances[w,other]
    if np.any(dist<=1e-12):
        return result
    margins=(sse[other]-sse[w])/dist
    result["minimum_normalized_margin"]=float(min(margins))
    if min(margins)>=.10:
        result["winner"]=ids[w]
    return result


def window_test(cells, coarse, active, position, chosen):
    if not window_tie(coarse):
        return dict(status="not_applicable")
    target=[r for r in cells if r[2]==chosen]
    races={g:local_window_race([r for r in target if r[0]==g],coarse) for g in LABELS}
    near=active["indices"][0] if active["eligible"] and len(active["indices"])==1 else None
    common=races[LABELS[0]]["winner"]
    if common is None or common!=races[LABELS[1]]["winner"]:
        reason="far_winner_not_supported_in_both_clusters"
    elif near!=common:
        reason="near_active_and_far_disagree_or_near_tied"
    elif not position["accepted"]:
        reason="general_position_forecast_rejected"
    else:
        reason="confirmed"
    return dict(status=reason,coarse=CONFIG[coarse["indices"]].tolist(),active_config=CONFIG[near].tolist() if near is not None else None,
                chosen_d=chosen,races=races,winner=CONFIG[common].tolist() if reason=="confirmed" else None)


def main(cmd):
    ids=json.loads((PUBLIC/"endpoint_ids.json").read_bytes())
    assert len(ids)==10
    if cmd=="initial":
        store("fit_requests.json",{uid:grid(FIT_N,FIT_D,range(4)) for uid in ids})
    if cmd=="select":
        fit_plan=read("fit_requests.json")
        choices={uid:choose(load("fit",uid,fit_plan[uid])) for uid in ids}
        print("selected",store("selection.json",choices))
        store("active_requests.json",{uid:grid(ACTIVE_N,[c["selected_d"]],range(8,12)) for uid,c in choices.items()})
    if cmd=="seal":
        fit_plan=read("fit_requests.json")
        active=read("active_requests.json")
        sel=read("selection.json")
        fits={}
        for uid in ids:
            coarse=load("fit",uid,fit_plan[uid])
            updated=coarse+load("active",uid,active[uid])
            fits[uid]={"coarse":fit(coarse)[0],"active":fit(updated)[0],"chosen_d":sel[uid]["selected_d"]}
        print("before far",store("before_far.json",fits))
        plans={uid:schedule(f["chosen_d"]) for uid,f in fits.items()}
        assert all(len(p)==len(set(map(tuple,p)))==136 for p in plans.values())
        store("far_requests.json",plans)
    if cmd=="score":
        fits=read("before_far.json");plans=read("far_requests.json")
        outcomes={}
        for uid in ids:
            cells=load("far",uid,plans[uid]);event=fits[uid]
            position=pos_test(cells,event["active"])
            outputs=window_test(cells,event["coarse"],event["active"],position,event["chosen_d"])
            outcomes[uid]=dict(position=position,window=outputs)
        print("blind far decision",store("anonymous_decisions.json",outcomes))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["initial","select","seal","score"])
    main(parser.parse_args().action)

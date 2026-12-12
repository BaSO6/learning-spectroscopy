"""Recompute Huawei selections and predictions from archived restricted observations."""
import json
from collections import Counter
from pathlib import Path

import numpy as np

import policy

HERE=Path(__file__).resolve().parent


def close_tree(a,b):
    if isinstance(a,dict):
        assert {str(k) for k in a}=={str(k) for k in b}
        for k in a:
            v = b[k] if k in b else b[str(k)]
            close_tree(a[k],v)
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            close_tree(x,y)
    elif isinstance(a,float):
        assert np.isclose(a,b,rtol=1e-8,atol=1e-10), (a,b)
    else:
        assert a==b,(a,b)


def main():
    plans={s:policy.read(f"{s}_requests.json") for s in ("fit","active","far")}
    sel=policy.read("selection.json")
    fits=policy.read("before_far.json")
    verdicts=policy.read("anonymous_decisions.json")
    label_rows={r["endpoint"]:r for r in policy.read("results.json")["endpoints"]}
    cross_machine=[]
    stable_summary={arm:{"regular":Counter(),"control":Counter()} for arm in ("coarse","fixed","active")}
    robust_differences=[]
    for uid in sorted(sel):
        close_tree(policy.choose(policy.load_cells("fit",uid,plans["fit"][uid])),sel[uid])
        cells=policy.load_cells("far",uid,plans["far"][uid])
        for arm in ("coarse","fixed","active"):
            fit=policy.predictions(plans,uid,arm)
            close_tree(fit,fits[uid][arm])
            replay=policy.evaluate(cells,fit)
            known=verdicts[uid][arm].copy()
            source_verdict=known.pop("accepted")
            if replay.pop("accepted") != source_verdict:
                cross_machine.append((uid,arm))
            close_tree(replay,known)
            stable_r2={}
            for group in ["pooled","near_cluster","far_cluster"]:
                rows=cells if group=="pooled" else [r for r in cells if r[0]==group]
                y,x,ok=policy.arrays(rows)
                if not ok or y@y<=1e-24:
                    stable_r2[group]=None
                else:
                    pred=x[fit["indices"]] * np.array(fit["slope"])[:,None]
                    stable_r2[group]=float(np.min(np.sum(pred*(2*y-pred),axis=1)/(y@y)))
            minimum=min((v for v in stable_r2.values() if v is not None), default=0.)
            accepted=bool(fit["eligible"] and all(v is not None for v in stable_r2.values()) and
                          stable_r2["pooled"]>=.10 and minimum > 0)
            r=label_rows[uid]
            pred=known["configs"]
            outcome="reject"
            if accepted:
                if r["truth"] is None: outcome="false_accept"
                elif pred==[r["truth"]]: outcome="exact"
                elif r["truth"] in pred: outcome="tied_contains_truth"
                else: outcome="wrong"
            stable_summary[arm]["regular" if r["truth"] else "control"][outcome]+=1
            if accepted!=source_verdict:
                robust_differences.append(dict(uid=uid,arm=arm,preregistered=source_verdict,stable=accepted,
                                               stable_r2=stable_r2,outcome=outcome))
    receipt=dict(recomputed_selection_rows=len(sel),recomputed_fits=3*len(sel),
                 recomputed_decisions=3*len(sel),floating_point_rtol=1e-8,floating_point_atol=1e-10,
                 different_boolean_vs_huawei=cross_machine,stable_tallies=stable_summary,
                 stable_vs_frozen_huawei=robust_differences)
    (HERE/"replication.json").write_text(json.dumps(receipt,indent=2))


if __name__=="__main__":
    main()

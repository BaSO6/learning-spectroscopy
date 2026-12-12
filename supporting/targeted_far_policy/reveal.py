"""Join the sealed Top-5 decisions to the builder's true labels after querying finishes."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from policy import CLUSTERS, LABELS, CONFIG, pos_test, window_test, choose, fit, load, read

import numpy as np

HERE=Path(__file__).resolve().parent


def check_same(actual,recorded):
    if isinstance(actual,dict):
        assert {str(k) for k in actual}=={str(k) for k in recorded}
        for k,v in actual.items():
            check_same(v,recorded[k] if k in recorded else recorded[str(k)])
    elif isinstance(actual,list):
        assert len(actual)==len(recorded)
        for a,b in zip(actual,recorded): check_same(a,b)
    elif isinstance(actual,float):
        assert np.isclose(actual,recorded,rtol=1e-8,atol=1e-10),(actual,recorded)
    else:
        assert actual==recorded,(actual,recorded)


def main():
    raw_key=(HERE.parent/"targeted_far_builder"/"sealed_manifest.json").read_bytes()
    assert sha256(raw_key).hexdigest()=="2624b6a0d75b6808d6c4214551e6bf6d8c3ee62fad86c1fb85f73d07cb78b330"
    key=json.loads(raw_key)
    out=read("anonymous_decisions.json"); frozen=read("before_far.json"); selection=read("selection.json")
    assert sha256((HERE/"before_far.json").read_bytes()).hexdigest()=="834fe6fd6e00e902050591e084bd75e424585c9423076216bc02992b5e292dc3"
    assert sha256((HERE/"anonymous_decisions.json").read_bytes()).hexdigest()=="b2a1c6f533964c93c7eaae8f64492f64c2f9239b7ab7f9bb09c6ef144fd4cbd5"
    plans={s:read(f"{s}_requests.json") for s in ("fit","active","far")}
    tallies={m:{"regular":Counter(),"control":Counter()} for m in ("position","strict")}
    rows=[]
    for r in key["truth"]:
        uid=r["endpoint"]; positive=r["mode"] in ("mean","gated","selected")
        truth=[r["spans"][0],r["window"],r["phase"]] if positive else None
        charge=[]
        for sp in ("fit","active","far"):
            requests=plans[sp][uid]
            charge.append(len(set(map(tuple,requests)))*6)
            assert charge[-1]==len(requests)*6
        assert charge==[960,216,816]
        coarse=load("fit",uid,plans["fit"][uid])
        active=load("active",uid,plans["active"][uid])
        far=load("far",uid,plans["far"][uid])
        check_same(choose(coarse),selection[uid])
        check_same(fit(coarse)[0],frozen[uid]["coarse"])
        check_same(fit(coarse+active)[0],frozen[uid]["active"])
        pos=pos_test(far,frozen[uid]["active"])
        check_same(pos,out[uid]["position"])
        sw=window_test(far,frozen[uid]["coarse"],frozen[uid]["active"],pos,frozen[uid]["chosen_d"])
        check_same(sw,out[uid]["window"])
        pos=out[uid]["position"]
        sw=out[uid]["window"]
        if not pos["accepted"]: outcome="reject"
        elif not positive: outcome="false_accept"
        elif pos["configs"]==[truth]: outcome="exact"
        elif truth in pos["configs"]: outcome="tied_contains_truth"
        else: outcome="wrong"
        win_outcome=sw["status"]
        if win_outcome=="confirmed": win_outcome="false_accept" if not positive else "exact" if sw["winner"]==truth else "wrong"
        kind="regular" if positive else "control"
        tallies["position"][kind][outcome]+=1; tallies["strict"][kind][win_outcome]+=1
        rows.append(dict(uid=uid,seed=r["seed"],mode=r["mode"],actual_spans=r["spans"],truth=truth,
                         chosen_d=frozen[uid]["chosen_d"],coarse_configs=CONFIG[frozen[uid]["coarse"]["indices"]].tolist(),
                         n_scheduled=sum(charge),position_outcome=outcome,strict_outcome=win_outcome,
                         position=pos,window=sw))
    result=dict(tallies=tallies,total_queries=sum(r["n_scheduled"] for r in rows),
                key_sha256=sha256(raw_key).hexdigest(),decisions_sha256=sha256((HERE/"anonymous_decisions.json").read_bytes()).hexdigest(),
                rows=rows)
    (HERE/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(tallies,indent=2))
    for r in rows:
        print(r["seed"],r["mode"],r["actual_spans"],r["truth"],r["coarse_configs"],r["chosen_d"],r["position_outcome"],r["strict_outcome"],
              [(c,d["winner"],d.get("minimum_normalized_margin")) for c,d in r["window"].get("races",{}).items()])


if __name__=="__main__":
    main()

"""Verify saved choices/charging and compare each actual geometry to the best far pattern."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from policy import ACTIVE_DISTANCES, CONFIG, FAR_CLUSTERS, FAR_D, centered, membership

HERE = Path(__file__).resolve().parent


def load(file):
    return json.loads((HERE / file).read_bytes())


def main():
    endpoints = load("results.json")["endpoints"]
    selection = load("selection.json")
    plans = {stage: load(f"{stage}_requests.json") for stage in ("fit", "active", "far")}
    signatures = np.hstack([centered(membership(ns, d)) for ns in FAR_CLUSTERS for d in FAR_D])
    config_index = {tuple(c): i for i, c in enumerate(CONFIG)}
    audit = []
    for r in endpoints:
        uid = r["endpoint"]
        event = selection[uid]
        utility = event["utility"]
        assert len(utility)==len(ACTIVE_DISTANCES) and max(utility.values())-utility[str(r["selected_d"])]<=1e-15
        per_stage = [len({tuple(t) for t in plans[s][uid]}) for s in ("fit","active","far")]
        assert per_stage==[160,72,100]
        assert sorted({d for n,d,t in plans["active"][uid] if t<12}) == [r["selected_d"]]
        assert sorted({d for n,d,t in plans["active"][uid] if t>=12}) == [8]
        assert set(tuple(t) for t in load("far_schedule.json"))=={tuple(t) for t in plans["far"][uid]}
        for stage in plans:
            rows = plans[stage][uid]
            path = HERE.parent / "active_budget_builder" / "anonymous" / stage / f"{uid}.npz"
            with np.load(path) as f:
                assert set(f.files)=={"ids","probability"}
                idx,p = f["ids"],f["probability"]
                assert idx.shape==p.shape==(len(rows),2,3,5)
                assert np.all(idx <16) and np.all(np.diff(np.sort(idx,axis=-1),axis=-1)>0)
                assert np.all(p>=0) and np.all(np.diff(p,axis=-1)<=0) and np.all(p.sum(-1)<=1.000001)
        row=dict(uid=uid,queried=6*sum(per_stage))
        if r["truth"]:
            truth=signatures[config_index[tuple(r["truth"])]]
            pred=r["result"]["active"]["candidates"]
            row["active_candidates_exactly_same_far_template_as_truth"] = [np.array_equal(signatures[config_index[tuple(v)]],truth) for v in pred]
        audit.append(row)
    hashes = {name: sha256((HERE/name).read_bytes()).hexdigest()
              for name in ("selection.json","before_far.json","anonymous_decisions.json")}
    assert list(hashes.values())==[
        "cc09a1dce0120a706899422bca6a2f3ffdb8751f0009790f9d1f1419b631a4fe",
        "df254aca7c2d2faf27b2614cc77983cb94a6c97344e44708edc56a17f761eea6",
        "a5a6d829b7f14dcd27abec00cd61c23c6702a097b07b1186036845a7f9d4f3f3"]
    data=dict(sha256=hashes, unique_charged_per_endpoint=1992, total=sum(x["queried"] for x in audit),
              output_views_validated=3*len(endpoints), arms=3, endpoints=audit)
    (HERE/"audit.json").write_text(json.dumps(data,indent=2))


if __name__=="__main__":
    main()

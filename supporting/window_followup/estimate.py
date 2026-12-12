"""Compare three frozen position patterns, receiving only prior cells and Top-5 views."""
import csv
import json
import os
import numpy as np
from common import HERE, OLD, ENDPOINT, LENGTHS, WINDOWS, trials
os.environ["CHANNEL_AUDIT"] = str(OLD / "channel_geometry")
os.environ["POSITION_CONFIRMATION"] = str(OLD)
from pilot_estimator import top5_bounds
from reference.infer import unpack, pattern, coefficient

def scores(ns, y, slopes):
    ns = np.asarray(ns)
    observed = y - y.mean()
    predicted = np.stack([s * pattern(ns, np.full_like(ns, 5), 3, w, 1) for s, w in zip(slopes, WINDOWS)])
    sse = np.sum((predicted - observed) ** 2, axis=1)
    denom = float(observed @ observed)
    ranked = np.argsort(sse)
    best = int(ranked[0])
    cmp = {}
    for rival in ranked[1:]:
        norm = np.sum((predicted[best] - predicted[rival]) ** 2)
        cmp[WINDOWS[rival]] = float((sse[rival] - sse[best]) / norm) if norm > 0 else None
    return dict(winner=WINDOWS[best] if sse[ranked[1]]-sse[best]>1e-10 else None,
        squared_errors=dict(zip(WINDOWS, sse.tolist())), r2=dict(zip(WINDOWS,(1-sse/denom).tolist())) if denom>0 else None,
        margins_against_rivals=cmp)

def main():
    with (OLD / "cells.csv").open() as f:
        old = [r for r in csv.DictReader(f) if r["run"]==ENDPOINT and r["split"]=="fit" and r["channel"]=="top5"
               and float(r["ii"])+float(r["jj"])>0]
    n, d, y = unpack(old)
    slopes = [max(0.,coefficient(pattern(n,d,3,w,1),y)) for w in WINDOWS]
    assert np.ptp(slopes)<1e-10
    with np.load(HERE / "top5.npz") as obs:
        assert set(obs.files) == {"ids", "probability"}
        effects, _ = top5_bounds(obs["ids"],obs["probability"])
    assert effects.shape == (13,2,2)
    ratios=[]; cells=[]; start=0
    for n in LENGTHS:
        count=len(trials(n))
        ii,ij,ji,jj=effects[start:start+count].mean(0).reshape(4)
        own=ii+jj; cross=ij+ji
        ratios.append(float(cross/own) if own>0 else None)
        cells.append(dict(n=n,trajectories=count,own=float(own),cross=float(cross),ratio=ratios[-1]))
        start+=count
    result=dict(prior_slopes=dict(zip(WINDOWS,slopes)),cells=cells, accepted_window=None)
    if None not in ratios:
        ns=np.array(LENGTHS); ratios=np.asarray(ratios)
        main_score=scores(ns,ratios,slopes)
        omit={int(n):scores(ns[ns!=n],ratios[ns!=n],slopes) for n in ns}
        winner=main_score["winner"]
        margins=main_score["margins_against_rivals"].values()
        stable=winner is not None and all(s["winner"]==winner for s in omit.values())
        if stable and all(x is not None and x>=.20 for x in margins):
            result["accepted_window"]=winner
        result.update(scores=main_score,omit_length=omit,consistent_all_omissions=stable)
    (HERE / "results.json").write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ("cells","omit_length")},indent=2))

if __name__ == "__main__":
    main()

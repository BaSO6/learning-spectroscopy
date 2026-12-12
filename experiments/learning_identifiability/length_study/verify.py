"""Independent checks on task splits, labels, the zero control, and the noise integral."""
from pathlib import Path
import itertools
import json
import re
import hashlib
import numpy as np
import pandas as pd
from scipy.special import ndtr

ROOT=Path(__file__).resolve().parent
def load(p):
    return json.loads(p.read_text())


def main():
    checks=[]
    tasks={}
    for arm in ("untouched","task_only","structured"):
        a=load(ROOT/"results"/f"curve_{arm}.json")
        tasks[arm]={tuple(sorted(map(int,re.findall(r"\d+",v["prompt"])[:2]))) for v in a["items"].values()}
        assert len(tasks[arm])==6
        for r in a["rows"]:
            assert sum(r["lengths"])==20
            if r["k"]==0:
                assert r["seq"]==r["tok"] and r["pred_tok"]==r["pred_seq"]
        for r in a["multistep"]:
            if r["k"]==0:
                assert r["seq1"]==r["tok1"] and r["seq3"]==r["tok3"]
    assert tasks["untouched"]==tasks["task_only"]==tasks["structured"]
    checks.append("All arms use the same six items. All equal-length control responses coincide in the one- and three-step runs.")
    for name,root in [("primary",ROOT),("answer_first",ROOT/"answer_first")]:
        library,support,items=[load(root/"results"/f"transfer_{k}.json") for k in ("library","support","items")]
        pairs={tuple(sorted(map(int,re.findall(r"\d+",r["prompt"])[:2]))) for seq in items.values() for r in seq}
        assert len(pairs)==36
        tasks[name]=pairs
        visible=[r["token_ids"][0][:2]!=r["token_ids"][1][:2] for seq in items.values() for r in seq]
        assert all(visible) if name=="answer_first" else not any(visible)
        for r in list(library)+list(support.values()):
            assert len(r["readouts"])==36 and np.isfinite(r["readouts"]).all()
        pred=pd.read_csv(root/"tables"/"transfer_predictions.csv")
        assert len(pred)==2*3*128 and pred.trial.nunique()==128
    for a,b in itertools.combinations(("untouched","primary","answer_first"),2):
        assert tasks[a].isdisjoint(tasks[b])
    checks.append("The 6+36+36 sum problems are mutually disjoint even after swapping operands. Both masked datasets contain 128 trials; answer tokens differ at 2 tokens only in the secondary study.")
    tab=pd.read_csv(ROOT/"tables"/"sensitivity.csv")
    assert len(tab)==3*4*3*3*9
    assert np.max(np.abs(tab[tab.delta==0].balanced_accuracy-.5))==0
    assert np.min(tab.known_means_accuracy-tab.balanced_accuracy)>-1e-12
    checks.append("All 972 sensitivity cells are present. Equal-length balanced accuracy is 0.5. Known-means accuracy upper-bounds measured tangent-classifier accuracy throughout.")
    trial=load(ROOT/"results"/"curve_untouched.json")["rows"][61]
    p,q,a,b=[np.array(trial[k]) for k in ("pred_seq","pred_tok","seq","tok")]
    sep=np.linalg.norm(q-p)
    assert sep>0
    n=(q-p)/sep
    exact=(ndtr(np.dot((p+q)/2-a,n)/.005)+ndtr(np.dot(b-(p+q)/2,n)/.005))/2
    rng=np.random.default_rng(3272)
    hits=0
    for cls,mu in enumerate((a,b)):
        for _ in range(20):
            obs=mu+.005*rng.normal(size=(5000,len(mu)))
            nearest=np.sum((obs-q)**2,axis=1)<np.sum((obs-p)**2,axis=1)
            hits+=np.count_nonzero(nearest==bool(cls))
    monte=hits/200000
    assert abs(monte-exact)<.005
    checks.append(f"Direct 24-dimensional Gaussian Monte Carlo check: {monte:.6f} vs analytic {exact:.6f} on 200,000 draws (fixed seed).")
    print("\n".join(checks))


if __name__=="__main__":
    main()

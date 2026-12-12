"""Join the sealed server decisions to their model configurations after all far scoring."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = ROOT / "active_budget_builder" / "sealed_manifest.json"
ARMS = ("coarse","fixed","active")


def read(name):
    return json.loads((HERE / name).read_bytes())


def decision(positive, truth, pred):
    if not pred["accepted"]:
        return "reject"
    if not positive:
        return "false_accept"
    if pred["configs"] == [truth]:
        return "exact"
    if truth in pred["configs"]:
        return "tied_contains_truth"
    return "wrong"


def main():
    decisions = read("anonymous_decisions.json")
    choices = read("selection.json")
    hash_path = MODELS.read_bytes()
    assert hashlib.sha256(hash_path).hexdigest() == "93f3b0a70b18fcc8b75a0c9f25b653de7bd383b6a89c0469dfb81cf3176995e2"
    labels = json.loads(hash_path)["truth"]
    assert set(choices) == set(decisions) == {r["endpoint"] for r in labels}
    rows = []
    tallies = {arm: {"regular": Counter(),"control": Counter()} for arm in ARMS}
    for row in labels:
        uid, mode = row["endpoint"], row["mode"]
        positive = mode in ("mean","selected","gated")
        truth = [row["spans"][0],row["window"],row["phase"]] if positive else None
        by_arm = {}
        for arm, pred in decisions[uid].items():
            outcome = decision(positive, truth, pred)
            by_arm[arm] = dict(outcome=outcome, candidates=pred["configs"], far_r2=pred["far_r2"],
                               fit_r2=pred["fit_r2"])
            tallies[arm]["regular" if positive else "control"][outcome] += 1
        event = choices[uid]
        utility = event["utility"]
        delta = utility[str(event["selected_d"])] - utility[str(event["fixed_d"])]
        assert delta >= -1e-15 and max(utility.values()) - utility[str(event["selected_d"])] <= 1e-15
        rows.append(dict(endpoint=uid, seed=row["seed"], mode=mode, truth=truth, result=by_arm,
                         selected_d=event["selected_d"], gain_utility=delta,
                         possible_candidates=len(event["shortlist"])))
    paired = {}
    for subset, selected in [("regular", [r for r in rows if r["truth"]]), ("control",[r for r in rows if not r["truth"]])]:
        pairs = []
        for row in selected:
            fixed = row["result"]["fixed"]["far_r2"]["pooled"]
            active = row["result"]["active"]["far_r2"]["pooled"]
            if fixed is not None and active is not None:
                pairs.append(active[0]-fixed[0])
        paired[subset] = dict(n=len(pairs), active_higher=sum(x>1e-10 for x in pairs),
                              tied=sum(abs(x)<=1e-10 for x in pairs), active_lower=sum(x< -1e-10 for x in pairs),
                              median_delta=float(np.median(pairs)) if pairs else None, paired_deltas=pairs)
    result = dict(outcomes=tallies, paired=paired, selected_distances=Counter(r["selected_d"] for r in rows),
                  higher_utility=sum(r["gain_utility"]>1e-15 for r in rows), endpoints=rows)
    (HERE/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!="endpoints"},indent=2))
    for r in rows:
        print(r["seed"],r["mode"],r["truth"],r["selected_d"],r["possible_candidates"],
              [(a,r["result"][a]["outcome"],r["result"][a]["far_r2"]["pooled"]) for a in ARMS])

if __name__ == "__main__":
    main()

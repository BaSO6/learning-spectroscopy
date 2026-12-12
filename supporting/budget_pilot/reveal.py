"""After anonymous estimates freeze, join the truth and audit actual TV coverage."""

from collections import Counter
import csv
import json
import os
from pathlib import Path
import numpy as np
from estimate import top5_bounds
from render import ARCHIVE, HERE


def main():
    original = Path(
        os.environ.get(
            "POSITION_CONFIRMATION", str(HERE.parent / "position_confirmation")
        )
    )
    truth = {
        v["endpoint"]: v
        for v in json.loads((original / "sealed_manifest.json").read_text())["truth"]
    }
    es = json.loads((HERE / "anonymous_estimates.json").read_text())
    rows = []
    totals = []
    for ch in ["greedy", "top5"]:
        cnt = Counter()
        for r in [v for v in es if v["channel"] == ch]:
            t = truth[r["run"]]
            regular = t["mode"] in ("mean", "gated", "selected")
            actual = [t["spans"][0], t["window"], t["phase"]] if regular else None
            if not regular:
                result = "negative_false_accept" if r["accepted"] else "negative_reject"
            elif not r["accepted"]:
                result = "positive_reject"
            elif r["configs"] == [actual]:
                result = "positive_exact"
            elif actual in r["configs"]:
                result = "positive_ambiguous_contains_truth"
            else:
                result = "positive_wrong"
            cnt[result] += 1
            rows.append(dict(r, truth=actual, mode=t["mode"], outcome=result))
        assert sum(cnt.values()) == 10
        totals.append(
            dict(
                channel=ch,
                queries=1920,
                **{
                    key: cnt[key]
                    for key in [
                        "positive_exact",
                        "positive_ambiguous_contains_truth",
                        "positive_wrong",
                        "positive_reject",
                        "negative_false_accept",
                        "negative_reject",
                    ]
                },
            )
        )
    with (HERE / "table.csv").open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=totals[0])
        w.writeheader()
        w.writerows(totals)
    (HERE / "results.json").write_text(
        json.dumps(dict(totals=totals, endpoints=rows), indent=2)
    )
    print(totals)
    # Only after the predictions, compare legal observable statistic with full TV.
    plan = json.loads((HERE / "query_plan.json").read_text())
    coverage = []
    for eid in truth:
        with np.load(ARCHIVE / "records" / f"{eid}.npz") as f:
            raw = f["prob"].astype("float64")
            ps = np.stack([raw[t["cell"], :, :, t["source"]] for t in plan])
            true = 0.5 * np.abs(ps[:, :, 1:] - ps[:, :, 0:1]).sum(-1)
        with np.load(HERE / "observations" / f"{eid}-top5.npz") as f:
            lo, hi = top5_bounds(f["ids"], f["probability"])
        slack = float(max(0.0, (lo - true).max(), (true - hi).max()))
        assert slack < 4e-7
        coverage.append(
            dict(
                run=eid,
                pairs=true.size,
                mean_actual_tv=float(true.mean()),
                mean_lower_tv=float(lo.mean()),
                mean_unseen_diff=float((true - lo).mean()),
                max_outside_numeric_tolerance=slack,
            )
        )
    (HERE / "posthoc_tv_check.json").write_text(json.dumps(coverage, indent=2))


if __name__ == "__main__":
    main()

"""Estimate geometry from the rendered interface; no raw full distributions or key."""

from collections import defaultdict
import csv
import importlib.util
import json
import os
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = Path(os.environ.get("CHANNEL_AUDIT", str(HERE.parent / "channel_audit")))
spec = importlib.util.spec_from_file_location(
    "frozen_estimator", ARCHIVE / "estimate.py"
)
frozen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frozen)


def top5_bounds(idx, prob):
    ids_x = idx[:, :, 0:1, :]
    ids_y = idx[:, :, 1:, :]
    p_x = prob[:, :, 0:1, :].astype("float64")
    p_y = prob[:, :, 1:, :].astype("float64")
    agreement = ids_x[..., None] == ids_y[..., None, :]
    shared_x = agreement.any(-1)
    shared_y = agreement.any(-2)
    y_at_x = (agreement * p_y[..., None, :]).sum(-1)
    x_at_y = (agreement * p_x[..., None]).sum(-2)
    u_x = np.maximum(0, np.minimum(p_x[..., -1], 1 - p_x.sum(-1) + 3e-7))
    u_y = np.maximum(0, np.minimum(p_y[..., -1], 1 - p_y.sum(-1) + 3e-7))
    max_y = np.where(shared_x, y_at_x, u_y[..., None])
    max_x = np.where(shared_y, x_at_y, u_x[..., None])
    lower = np.maximum(
        np.maximum(0, p_x - max_y).sum(-1), np.maximum(0, p_y - max_x).sum(-1)
    )
    upper = 1.0 - np.minimum(p_x, y_at_x).sum(-1)
    return np.clip(lower, 0, 1), np.clip(upper, 0, 1)


def main():
    items = json.loads((HERE / "query_plan.json").read_text())
    bycell = defaultdict(list)
    for i, t in enumerate(items):
        bycell[t["split"], t["n"], t["d"]].append(i)
    assert sum(6 * len(ix) for ix in bycell.values()) == 1920
    est = []
    stats = []
    cells_for_file = []
    for filename in sorted((HERE / "observations").glob("*.npz")):
        run, channel = filename.stem.split("-")
        obs = np.load(filename)
        fields = set(obs.files)
        if channel == "greedy":
            assert fields == {"token"}
            z = obs["token"]
            vectors = (z[:, :, 1:] != z[:, :, 0:1]).astype(float)
        else:
            assert fields == {"ids", "probability"}
            probs = obs["probability"]
            vectors, upper = top5_bounds(obs["ids"], probs)
            w = upper - vectors
            assert np.min(w) >= -1e-6
            mass = probs.sum(-1)
            stats.append(
                dict(
                    run=run,
                    mean_top5_mass=float(mass.mean()),
                    min_top5_mass=float(mass.min()),
                    mean_tv_width=float(w.mean()),
                    p95_tv_width=float(np.quantile(w, 0.95)),
                    max_tv_width=float(w.max()),
                )
            )
        grid = []
        for (sp, n, d), ix in bycell.items():
            v = vectors[ix].mean(0).reshape(-1)
            rec = dict(
                split=sp, n=n, d=d, ii=v[0], ij=v[1], ji=v[2], jj=v[3], p_correct="nan"
            )
            grid.append(rec)
            cells_for_file.append(
                dict(
                    run=run,
                    channel=channel,
                    split=sp,
                    n=n,
                    d=d,
                    trajectories=len(ix),
                    ii=v[0],
                    ij=v[1],
                    ji=v[2],
                    jj=v[3],
                )
            )
        est.append(
            dict(run=run, channel=channel, queries=1920, **frozen.estimate(grid))
        )
    assert len(est) == 20
    (HERE / "anonymous_estimates.json").write_text(json.dumps(est, indent=2))
    (HERE / "top5_widths.json").write_text(json.dumps(stats, indent=2))
    with (HERE / "cells.csv").open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(cells_for_file[0]))
        w.writeheader()
        w.writerows(cells_for_file)


if __name__ == "__main__":
    main()

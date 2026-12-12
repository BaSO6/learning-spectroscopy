"""Infer effective exchangeable and silent positions using only endpoint responses."""
import argparse
import csv
import gzip
import itertools
import json
from pathlib import Path

import numpy as np


def read(path):
    with gzip.open(path, "rt") as src:
        return list(csv.DictReader(src))


def encode(rows):
    length, left, right = (np.array([int(r[k]) for r in rows]) for k in ("length", "i", "j"))
    measures = np.array([[float(r[k]) for k in ("tv_swap", "tv_edit")] for r in rows])
    known = (measures <= 1e-5) | (measures >= .01)
    return (length, left, right), measures >= .01, known


def speculate(name, width, window, phase, pos):
    length, left, right = pos
    old_left, old_right = left < length - window, right < length - window
    if name == "drop":
        return np.column_stack((~old_right, ~old_left))
    if name == "pool":
        same = (left + phase) // width == (right + phase) // width
        change = ~(old_left & old_right & same)
    else:
        change = np.ones_like(left, dtype=bool)
    return np.column_stack((change, np.ones_like(change)))


def score(pred, obs, known):
    return ((pred != obs) & known).sum(axis=(-2, -1))


def inspect(path):
    rows = read(path)
    (train, y, mask), (test, yt, mt) = [
        encode([r for r in rows if r["split"] == split]) for split in ("fit", "heldout")
    ]
    candidates = [("dense", 1, 0, 0)] + [("drop", 1, w, 0) for w in range(1, 17)]
    for width, window in itertools.product(range(2, 11), range(17)):
        candidates.extend(("pool", width, window, phase) for phase in range(width))
    train_h = np.stack([speculate(*h, train) for h in candidates])
    errors = score(train_h, y, mask)
    chosen = [candidates[i] for i in np.flatnonzero(errors == errors.min())]
    test_h = np.stack([speculate(*h, test) for h in chosen])
    test_errors = score(test_h, yt, mt)
    baseline = ((y & mask).sum(axis=0) * 2 >= mask.sum(axis=0))
    train_acc = float(1 - errors.min() / mask.sum())
    return dict(run=path.name.partition(".")[0], train_coverage=float(mask.mean()),
                test_coverage=float(mt.mean()), fit_score=train_acc,
                accept=bool(mask.mean() >= .95 and train_acc >= .98),
                best_fits=chosen,
                heldout_score_range=[float(1-test_errors.max()/mt.sum()), float(1-test_errors.min()/mt.sum())],
                heldout_majority=float(1 - score(baseline, yt, mt) / mt.sum()),
                heldout_mean_accuracy=float(np.mean([float(r["accuracy"]) for r in rows if r["split"] == "heldout"])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    rows = [inspect(p) for p in sorted(args.directory.glob("*.csv.gz"))]
    if not rows:
        raise SystemExit("No endpoint responses")
    args.result.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

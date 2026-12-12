"""Fit one covariance SGD rate by dev path length, lock it, and confirm on new episodes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT.parent / "unseen"
spec = importlib.util.spec_from_file_location("e3b_objectives", ORIGINAL / "run.py")
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
import analysis as e2_stats


DEV = tuple(range(465000, 465004))
TEST = tuple(range(874000, 874012))
INITS = original.e2.INITS
RULES = ("familiar", "covariance_original", "covariance_fixed")
METRICS = ("exact", "invalid", "nll", "ordinary_accuracy", "path_length")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        f.write("\n")


def fixed_step(model, state, batch, name, lr):
    active = {k: p.detach().requires_grad_() for k, p in state.items()}
    logits, hidden, y = original.e2.core._numeric(model, active, batch, "train")
    loss = original.loss_for(name, logits, hidden, y, batch["pair"])
    gradients = torch.autograd.grad(loss, tuple(active.values()), allow_unused=True)
    with torch.no_grad():
        end = {k: p if g is None else p - lr*g for (k, p), g in zip(active.items(), gradients)}
        # Take differences of actual FP32 parameter values; accumulate lengths in FP64.
        distance = original.e2.e1.distance(end, state)
    if not math.isfinite(distance):
        raise ArithmeticError("Nonfinite SGD step")
    return {k: p.detach() for k, p in end.items()}, distance


def worker(job):
    init, seeds, loss, lr, with_scores = job
    torch.set_num_threads(1)
    saved = torch.load(original.E2 / f"checkpoint-{init}.pt", map_location="cpu", weights_only=True)
    if saved["init"] != init:
        raise ValueError("Unexpected initialization")
    model = original.e2.core.make_model(init)
    start = original.e2.e1.add(saved["base"], saved["prep"])
    rows = []
    for seed in seeds:
        data = original.e2.core.episode(seed)
        batches = [original.trajectory.suffix_batch(seed, i) for i in range(1, 65)]
        for first in (0, 1):
            state = original.trajectory.trace(model, start, seed, bool(first), (0,))[0]
            lengths = []
            for batch in batches:
                state, distance = fixed_step(model, state, batch, loss, lr)
                lengths.append(distance)
            row = dict(init=init, seed=seed, first=first, path_length=sum(lengths))
            if with_scores:
                with torch.no_grad():
                    score = original.e2.e1.answer_scores(model, state)
                    tokens = original.decode(model, state)
                    row.update(tokens=tokens, step_lengths=lengths,
                               nll=(-score.log_softmax(-1)[:, first]).tolist(),
                               ordinary_accuracy=float(original.e2.core.normal_accuracy(model, state, data)))
            rows.append(row)
    return rows


def conditions(pool, seeds, loss, lr, scores=False):
    jobs = [(i, seeds, loss, lr, scores) for i in INITS]
    return [r for group in pool.map(worker, jobs) for r in group]


def implementation_check():
    model = original.e2.core.make_model(499)
    start = dict(model.named_parameters())
    batch = original.trajectory.suffix_batch(465050, 1)
    for name in ("familiar", "covariance"):
        new, _ = fixed_step(model, start, batch, name, 0.08)
        old, _ = original.update(model, start, batch, name, "sgd")
        assert all(torch.equal(new[k], old[k]) for k in new)
    return True


def fit(pool):
    original.check_seal()
    if (ROOT / "manifest.json").exists():
        raise FileExistsError("The development choice is already frozen.")
    implementation_check()
    ref = conditions(pool, DEV, "familiar", 0.08)
    target = mean(r["path_length"] for r in ref)
    trials = {}
    def evaluate_rate(lr):
        rows = conditions(pool, DEV, "covariance", lr)
        length = mean(r["path_length"] for r in rows)
        trials[lr] = dict(lr=lr, mean_path=length, difference=length-target, data=rows)
        print("dev", lr, length, "target", target, flush=True)
    grid = [0.0003125 * 2**k for k in range(9)]
    for lr in grid:
        evaluate_rate(lr)
    brackets = [(a,b) for a,b in zip(grid[:-1], grid[1:])
                if trials[a]["difference"] * trials[b]["difference"] <= 0]
    if brackets:
        lo, hi = min(brackets, key=lambda p: sum(abs(trials[x]["difference"]) for x in p))
        for _ in range(6):
            mid = math.sqrt(lo * hi)
            evaluate_rate(mid)
            if trials[lo]["difference"] * trials[mid]["difference"] <= 0:
                hi = mid
            else:
                lo = mid
    best = min(trials, key=lambda lr: (abs(trials[lr]["difference"]), lr))
    fitting = dict(development=DEV, seeds_per_init=len(DEV), target=target,
                   familiar=ref, candidates=list(trials.values()), best_lr=best)
    write(ROOT / "fit.json", fitting)
    deps = {name: sha(ROOT / name) for name in
            ("protocol.md", "confirm.py", "fit.json", "../unseen/manifest.json",
             "../unseen/run.py", "../../semantic_history_e2/analysis.py")}
    write(ROOT / "manifest.json", dict(files=deps, initializations=INITS, test=TEST,
                                       chosen_fixed_lr=best, conditions=RULES, horizon=64))
    print("Locked covariance SGD LR", best, flush=True)


def sealed():
    original.check_seal()
    m = json.loads((ROOT / "manifest.json").read_text())
    assert all(sha(ROOT/n) == h for n,h in m["files"].items())
    assert set(m["test"]).isdisjoint(DEV) and m["test"] == list(TEST)
    assert m["initializations"] == list(INITS) and m["conditions"] == list(RULES)
    fit_result = json.loads((ROOT/"fit.json").read_text())
    best = min(fit_result["candidates"], key=lambda z:(abs(z["difference"]),z["lr"]))
    assert m["chosen_fixed_lr"] == best["lr"]
    return m


def matrix(rows):
    data = {(r["init"], r["seed"], r["first"]):r for r in rows}
    assert len(rows) == len(data) == len(INITS) * len(TEST) * 2
    out = np.empty((len(INITS), len(TEST), len(METRICS)))
    for i, init in enumerate(INITS):
        for j, seed in enumerate(TEST):
            values = []
            for first in (0,1):
                r = data[init, seed, first]
                assert len(r["step_lengths"]) == 64 and sum(r["step_lengths"]) == r["path_length"]
                tokens = [tuple(x) for x in r["tokens"]]
                exact = mean(w == original.e2.core.ANSWERS[q][first] for q,w in enumerate(tokens))
                invalid = mean(w not in original.e2.core.ANSWERS[q] for q,w in enumerate(tokens))
                values.append([exact, invalid, mean(r["nll"]), r["ordinary_accuracy"], r["path_length"]])
            out[i,j] = np.mean(values, axis=0)
    return out


def score(rows):
    w = e2_stats.bootstrap_weights(len(INITS),len(TEST))
    def describe(a):
        mat = a.reshape(-1,len(METRICS))
        ci = np.quantile(w @ mat,[.025,.975], axis=0)
        return {k:dict(mean=float(mat[:,i].mean()), ci95=ci[:,i].tolist()) for i,k in enumerate(METRICS)}
    mats = {k:matrix(rows[k]) for k in RULES}
    def gains(a,b):
        return describe(mats[a]-mats[b])
    stats = {k: describe(mats[k]) for k in RULES}
    for k,m in mats.items():
        stats[k].update(sentences=m[:,:,0].size*4,
                        exact_count=int(np.rint(4*m[:,:,0].sum())), invalid_count=int(np.rint(4*m[:,:,1].sum())),
                        per_init={str(init):dict(
                            exact_count=int(np.rint(4*m[i,:,0].sum())),
                            invalid_count=int(np.rint(4*m[i,:,1].sum())),
                            mean_path=float(m[i,:,4].mean())) for i,init in enumerate(INITS)})
    ratio = stats["covariance_fixed"]["path_length"]["mean"] / stats["familiar"]["path_length"]["mean"]
    return dict(conditions=stats, fixed_minus_original=gains("covariance_fixed","covariance_original"),
                fixed_minus_familiar=gains("covariance_fixed","familiar"),
                test_mean_path_ratio=ratio, meets_predefined_5pct=bool(abs(ratio-1)<=.05))


def test(pool):
    m = sealed()
    data = {}
    for rule, objective, lr in zip(RULES, ("familiar","covariance","covariance"),
                                   (0.08,0.08,m["chosen_fixed_lr"])):
        data[rule] = conditions(pool, TEST, objective, lr, True)
    write(ROOT/"results.json",dict(manifest_sha256=sha(ROOT/"manifest.json"),
                                   rows=data,summary=score(data)))


def verify():
    sealed()
    z=json.loads((ROOT/"results.json").read_text())
    assert z["manifest_sha256"] == sha(ROOT/"manifest.json")
    assert score(z["rows"]) == z["summary"]
    assert implementation_check()
    print("Verified", {k:(v["exact_count"],v["invalid_count"]) for k,v in z["summary"]["conditions"].items()})


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("fit","evaluate","verify"))
    p.add_argument("--workers",type=int,default=3,choices=range(1,6))
    a=p.parse_args()
    if a.mode=="verify":
        verify()
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as executor:
            (fit if a.mode=="fit" else test)(executor)

"""E2 white-box retention diagnostics, independent of the native semantic readout.

    python geometry.py fit --workers 3
    python geometry.py evaluate --workers 3

The classifier sees one complete endpoint parameter vector. It receives neither
its counterfactual twin nor its episode seed. Calibration is specific to the base
initialization, preparation arm and known suffix length. Paired parameter and logit
distances, in contrast, use both branches for scientific measurement. The probe
uses no words, language-reader offsets, or semantic reporting loss.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path

# Each process owns one initialization. Limit nested BLAS pools on macOS and Linux.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import torch
from torch.func import functional_call

from trajectory import LENGTHS, core, trace


ROOT = Path(__file__).resolve().parent
INITS = (501, 509, 521, 523, 541)
DEV = tuple(range(360000, 360032))
ARMS = ("plain", "prepared")
RIDGE = 1 / 64
PROBE_SEED = 537002
FIT_FILE = "geometry-fit.npz"


def sigmoid(x):
    return np.exp(-np.logaddexp(0, -x))


def mv(a, b):
    # Avoid platform BLAS floating-point status warnings for tall or strided arrays.
    return np.einsum("ij,j->i", a, b, optimize=False)


def finite(array, label):
    if not np.all(np.isfinite(array)):
        raise ArithmeticError(f"Nonfinite values in {label}")
    return array


def fit_logistic(x, y):
    """Fixed-ridge logistic regression in the at-most 63-dimensional training span."""
    x = finite(np.asarray(x, dtype=np.float64), "development parameters")
    center = x.mean(axis=0)
    sd = x.std(axis=0)
    active = (np.ptp(x, axis=0) > 0) & (sd > 0)
    inverse_sd = np.zeros_like(sd)
    inverse_sd[active] = 1 / (sd[active] * np.sqrt(active.sum()))
    z = (x - center) * inverse_sd
    gram = finite(np.einsum("ik,jk->ij", z, z, optimize=False), "Gram matrix")
    eig, u = np.linalg.eigh(gram)
    keep = eig > max(0, eig[-1]) * 1e-12
    eig, u = eig[keep], u[:, keep]
    design = np.column_stack((u * np.sqrt(eig), np.ones(len(y))))
    beta = np.zeros(design.shape[1])
    penalty = np.full_like(beta, RIDGE)
    penalty[-1] = 0

    def objective(b):
        f = mv(design, b)
        return np.mean(np.logaddexp(0, f) - y * f) + np.sum(penalty * b * b) / 2

    for _ in range(50):
        p = sigmoid(mv(design, beta))
        grad = mv(design.T, p - y) / len(y) + penalty * beta
        if np.max(np.abs(grad)) < 1e-10:
            break
        h = np.einsum("ki,k,kj->ij", design, p*(1-p), design, optimize=False)
        h = h / len(y) + np.diag(penalty)
        step = np.linalg.solve(h, grad)
        scale, previous = 1.0, objective(beta)
        while scale > 1e-8 and objective(beta - scale * step) > previous:
            scale *= 0.5
        beta -= scale * step
    # The center and raw-coordinate weights alone suffice at test time.
    weights = finite(inverse_sd * mv(z.T, mv(u, beta[:-1] / np.sqrt(eig))), "coefficients")
    logits = finite(mv(x - center, weights) + beta[-1], "exported development scores")
    score_error = np.max(np.abs(logits - mv(design, beta)))
    gradient = mv(design.T, sigmoid(mv(design, beta)) - y) / len(y) + penalty * beta
    gradient_max = np.max(np.abs(gradient))
    nll = np.mean(np.logaddexp(0, logits * (1-2*y)))
    checks = finite([nll, np.mean((logits > 0) == y), objective(beta), gradient_max,
                     score_error], "fit diagnostics")
    if score_error > 1e-7 or gradient_max > 1e-7 or objective(beta) > np.log(2) + 1e-9:
        raise ArithmeticError(f"Failed development fit checks (NLL, acc, loss, grad, error): {checks}")
    return center, weights, beta[-1], checks


def parameters(state):
    return torch.cat([state[k].detach().flatten() for k in sorted(state)]).cpu().double().numpy()


@torch.no_grad()
def ordinary_margins(model, state, inputs):
    logits, _ = functional_call(model, state, (), {"numeric": inputs})
    return (logits[:, 3].double() - logits[:, 2].double()).cpu().numpy()


def ratio(value, initial):
    return None if initial == 0 else float(value / initial)


def work(job):
    mode, root, init, seeds = job
    torch.set_num_threads(1)
    np.seterr(divide="raise", invalid="raise", over="raise", under="ignore")
    model = core.make_model(init)
    saved = torch.load(root / f"checkpoint-{init}.pt", map_location="cpu", weights_only=True)
    if saved["init"] != init:
        raise ValueError(f"Unexpected initialization in checkpoint {init}")
    inputs = core.episode(PROBE_SEED)["eval_x"][:32]
    prefix = f"i{init}_"
    fitted, records = {}, []
    if mode == "evaluate":
        with np.load(root / FIT_FILE, allow_pickle=False) as archive:
            for arm in ARMS:
                for name in ("centers", "weights", "biases"):
                    key = prefix + arm + "_" + name
                    fitted[key] = archive[key]
    for arm in ARMS:
        key = prefix + arm + "_"
        start = saved["base"]
        if arm == "prepared":
            start = {k: p + saved["prep"][k] for k, p in start.items()}
        if mode == "fit":
            x = np.empty((len(LENGTHS), 2 * len(seeds), len(parameters(start))), dtype=np.float64)
        for j, seed in enumerate(seeds):
            ab = trace(model, start, seed, False, LENGTHS)
            ba = trace(model, start, seed, True, LENGTHS)
            for idx, length in enumerate(LENGTHS):
                pair = np.stack((parameters(ab[length]), parameters(ba[length])))
                if mode == "fit":
                    x[idx, 2*j:2*j+2] = pair
                    continue
                gap = float(np.linalg.norm(pair[1] - pair[0]))
                diff = ordinary_margins(model, ba[length], inputs) - ordinary_margins(
                    model, ab[length], inputs)
                margin_rms = float(np.sqrt(np.mean(diff**2)))
                if length == 0:
                    gap0, margin0 = gap, margin_rms
                logits = finite(mv(pair - fitted[key+"centers"][idx], fitted[key+"weights"][idx])
                                + fitted[key+"biases"][idx], "endpoint scores")
                # Ties consistently predict AB. Keep both scores to audit individual trials.
                hits = [int(logits[0] <= 0), int(logits[1] > 0)]
                loss = np.logaddexp(0, logits * np.array([1, -1]))
                records.append(dict(init=init, episode=seed, arm=arm, length=length,
                                    param_l2=gap, param_l2_rel0=ratio(gap, gap0),
                                    margin_rms=margin_rms, margin_rms_rel0=ratio(margin_rms, margin0),
                                    hits=hits, nll=loss.tolist(), ba_logits=logits.tolist()))
        if mode == "fit":
            labels = np.tile([0., 1.], len(seeds))
            centers, weights, biases, checks = zip(*(fit_logistic(v, labels) for v in x))
            fitted.update({key+"centers": np.stack(centers), key+"weights": np.stack(weights),
                           key+"biases": np.array(biases), key+"dev_checks": np.stack(checks)})
    return fitted if mode == "fit" else records


def summarize(rows):
    stats = {"pairs": len(rows), "endpoints": 2 * len(rows),
             "hits": sum(sum(r["hits"]) for r in rows),
             "accuracy": float(np.mean([r["hits"] for r in rows])),
             "both_correct": float(np.mean([all(r["hits"]) for r in rows])),
             "nll": float(np.mean([r["nll"] for r in rows]))}
    for name in ("param_l2", "param_l2_rel0", "margin_rms", "margin_rms_rel0"):
        vals = [r[name] for r in rows if r[name] is not None]
        stats[name] = float(np.mean(vals)) if vals else None
        if len(vals) != len(rows):
            stats[name+"_undefined"] = len(rows)-len(vals)
    return stats


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "evaluate"))
    parser.add_argument("--directory", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    root = args.directory
    seeds = DEV
    if args.mode == "evaluate":
        manifest = json.loads((root / "manifest.json").read_text())
        files = manifest["files"]
        if FIT_FILE not in files:
            raise ValueError("The white-box readout must be sealed before evaluation")
        for name, expected in files.items():
            if sha(root / name) != expected:
                raise ValueError(f"Sealed file mismatch: {name}")
        seeds = tuple(manifest["evaluation_seeds"])
        if not seeds or len(seeds) != len(set(seeds)) or set(seeds) & set(DEV):
            raise ValueError("Repeated, missing or calibration-overlapping evaluation seeds")
    jobs = [(args.mode, root, init, seeds) for init in INITS]
    if args.workers == 1:
        chunks = list(map(work, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            chunks = list(pool.map(work, jobs))
    if args.mode == "fit":
        coefficients = {key: value for chunk in chunks for key, value in chunk.items()}
        with (root / (FIT_FILE + ".tmp")).open("wb") as stream:
            np.savez_compressed(stream, **coefficients, lengths=LENGTHS, dev_seeds=DEV,
                                check_columns=["nll", "accuracy", "penalized_loss",
                                               "max_gradient", "score_roundtrip_error"])
        (root / (FIT_FILE + ".tmp")).replace(root / FIT_FILE)
        print(root / FIT_FILE)
        return
    records = [row for chunk in chunks for row in chunk]
    summary, by_init = {}, {}
    for arm in ARMS:
        summary[arm], by_init[arm] = {}, {}
        for length in LENGTHS:
            subset = [r for r in records if (r["arm"], r["length"]) == (arm, length)]
            summary[arm][str(length)] = summarize(subset)
            by_init[arm][str(length)] = {str(i): summarize([r for r in subset if r["init"] == i])
                                         for i in INITS}
    result = {
        "access": "White-box logistic classifier of one endpoint's full parameters, calibrated "
                  "on labeled AB/BA examples for the same initialization, arm and known length. "
                  "No language reader, second endpoint, seed or pre-event measures enter the classifier.",
        "interpretation": "A surviving difference in weights can coexist with weak native reporting. "
                          "This readout tests whether a fixed linear probe can exploit it on new episodes.",
        "scaling": "Per coordinate dev mean/std, exact constants removed; divide by sqrt(active count).",
        "ridge_mean_logloss": RIDGE, "probability_target": "BA = 1, AB = 0",
        "distances": "Paired full-weight Euclidean distance and RMS difference of ordinary "
                     "class-1 minus class-0 logit margins over 32 fixed numeric inputs. "
                     "Relative numbers divide each episode by its own length-zero distance.",
        "ordinary_probe_seed": PROBE_SEED, "calibration_seeds": list(DEV),
        "evaluation_seeds": list(seeds), "initializations": list(INITS),
        "fit_sha256": sha(root / FIT_FILE), "summary": summary, "by_init": by_init, "records": records,
    }
    (root / "geometry.json").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False))
    print(root / "geometry.json")


if __name__ == "__main__":
    main()

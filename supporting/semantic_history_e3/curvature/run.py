"""Audit finite BA−AB increments using independent Hessian quadrature on matched SGD trajectories."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys
from concurrent.futures import ProcessPoolExecutor

for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[env] = "1"

import numpy as np
import torch
from torch.func import functional_call, grad, jacrev, jvp, vmap
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parent
E2 = ROOT.parents[1] / "semantic_history_e2"
sys.path.insert(0, str(E2))
import experiment as exp
import trajectory as traj


LENGTHS = traj.LENGTHS
ETA = traj.SUFFIX_LR
NODES = {"AB": ([0.0], [1.0]), "mid": ([0.5], [1.0])}
for degree in (2, 4, 8, 16, 32):
    nodes, weights = np.polynomial.legendre.leggauss(degree)
    NODES[str(degree)] = ((0.5 * (1 + nodes)).tolist(), (0.5 * weights).tolist())
GRID = torch.tensor([p for nodes, _ in NODES.values() for p in nodes], dtype=torch.float64)
WEIGHTS = {name: torch.tensor(weights, dtype=torch.float64) for name, (_, weights) in NODES.items()}
SIGN_EPS = 1e-9
FINE = "32"


class Coordinates:
    def __init__(self, state):
        self.names = list(state)
        self.shapes = [state[k].shape for k in self.names]
        self.sizes = [shape.numel() for shape in self.shapes]

    def flat(self, state):
        return torch.cat([state[k].flatten() for k in self.names])

    def parameters(self, vector):
        chunks = vector.split(self.sizes)
        return {k: v.view(shape) for k, v, shape in zip(self.names, chunks, self.shapes)}


def averages(samples):
    groups = samples.split([len(w) for w in WEIGHTS.values()])
    return {name: torch.tensordot(w, g, dims=1) for (name, w), g in zip(WEIGHTS.items(), groups)}


def rel(est, true):
    denom = float(true.norm())
    return float((est - true).norm()) / denom if denom else None


def cos(est, true):
    prod = float(est.norm() * true.norm())
    return float(torch.dot(est, true) / prod) if prod else None


def numerics(model, coord):
    def loss(theta, x, y):
        logits, h = functional_call(model, coord.parameters(theta), (), {"numeric": x})
        return F.cross_entropy(logits[:, 2:4], y) + traj.SUFFIX_PENALTY * h.square().sum(-1).mean()

    gradient = grad(loss)

    def hv(theta, direction, x, y):
        return jvp(lambda z: gradient(z, x, y), (theta,), (direction,))[1]

    def odds(theta):
        score = exp.e1.answer_scores(model, coord.parameters(theta))
        return score[:, 1] - score[:, 0]

    return vmap(gradient, in_dims=(0, None, None)), vmap(hv, in_dims=(0, 0, None, None)), odds, vmap(jacrev(odds))


def readout(ab, ba, initial, rolled, rad_sum, perp_sum, odds, batch_jac):
    delta = ba - ab
    actual = odds(ba) - odds(ab)
    jacobians = averages(batch_jac(ab[None] + GRID[:, None] * delta))
    js = {k: (j @ delta).tolist() for k, j in jacobians.items()}
    pred = {}
    for k, v in {"identity": initial, **rolled}.items():
        pred[k] = dict(parameter_rel=rel(v, delta), parameter_cos=cos(v, delta),
                       semantic_ab=(jacobians["AB"] @ v).tolist(),
                       semantic_integrated=(jacobians[FINE] @ v).tolist())
    projection = {k: (jacobians[FINE] @ vec).tolist()
                  for k, vec in (("initial", initial), ("radial", rad_sum), ("transverse", perp_sum))}
    denom = jacobians[FINE].norm(dim=1) * delta.norm()
    alignment = ((jacobians[FINE] @ delta) / denom).tolist()
    return dict(parameter_norm=float(delta.norm()), actual=actual.tolist(),
                jacobian_on_true_delta=js, combined=pred, projected_accumulated=projection,
                semantic_alignment=alignment)


def one_case(saved, seed, prepared, horizon=64):
    native = exp.e1.add(saved["base"], saved["prep"]) if prepared else saved["base"]
    model = traj.core.make_model(saved["init"]).double()
    start = {k: v.detach().double() for k, v in native.items()}
    # Two actual paths. Quadrature predicts increments using AD of the loss and has
    # no access to the measured post-step displacement or the endpoint gradients.
    all_lengths = list(range(horizon + 1))
    ab = traj.trace(model, start, seed, False, all_lengths)
    ba = traj.trace(model, start, seed, True, all_lengths)
    coord = Coordinates(start)
    ab, ba = ({k: coord.flat(s) for k, s in p.items()} for p in (ab, ba))
    gradients, hvps, odds, jacobians = numerics(model, coord)
    initial = ba[0] - ab[0]
    rolled = {name: initial.clone() for name in NODES}
    rad_sum, perp_sum = torch.zeros_like(initial), torch.zeros_like(initial)
    steps, snapshots = [], {}
    for n in range(horizon + 1):
        a, b = ab[n], ba[n]
        d = b - a
        if n in LENGTHS:
            snapshots[n] = readout(a, b, initial, rolled, rad_sum, perp_sum, odds, jacobians)
        if n == horizon:
            break
        data = traj.suffix_batch(seed, n + 1)
        x, y = data["train_x"].double(), data["train_y"]
        ga, gb = gradients(torch.stack((a, b)), x, y)
        dg = gb - ga
        nodes = a + GRID[:, None] * d
        # Gauss rules are independent. v is an uncorrected running prediction,
        # while delta is the true pre-step displacement used for local comparison.
        trials = torch.cat([v.expand(len(WEIGHTS[k]), -1) for k, v in rolled.items()])
        hv = hvps(torch.cat([nodes, nodes]), torch.cat([d.expand_as(nodes), trials]), x, y)
        local, propagated = (averages(chunk) for chunk in hv.chunk(2))
        for name in rolled:
            rolled[name] = rolled[name] - ETA * propagated[name]
        d2 = torch.dot(d, d)
        kappa = torch.dot(dg, d) / d2
        dr = -ETA * kappa * d
        dt = -ETA * dg - dr
        rad_sum += dr
        perp_sum += dt
        next_delta = ba[n + 1] - ab[n + 1]
        observed = float(next_delta.square().sum() / d2 - 1)
        radial = float((1 - ETA * kappa).square() - 1)
        transverse = float(dt.square().sum() / d2)
        steps.append(dict(n=n, gradient_diff_norm=float(dg.norm()),
                          local_hvp_relative={k: rel(v, dg) for k, v in local.items()},
                          local_hvp_absolute={k: float((v - dg).norm()) for k, v in local.items()},
                          one_step_sgd_residual=float((next_delta - (d - ETA * dg)).norm()),
                          radial_gain=radial, transverse_gain=transverse, observed_gain=observed,
                          gain_residual=abs(observed-radial-transverse), rayleigh=float(kappa),
                          transverse_update_norm=float(dt.norm()), radial_update_norm=float(dr.norm())))
    return dict(init=saved["init"], episode=seed, arm="prepared" if prepared else "plain",
                steps=steps, snapshots=snapshots)


def aggregate(cases):
    steps = [st for c in cases for st in c["steps"]]
    expanded = [s for s in steps if s["observed_gain"] > 0]
    result = dict(pairs=len(cases), steps=len(steps), expanded=len(expanded),
                  contracted=sum(s["observed_gain"] < 0 for s in steps),
                  expanded_with_radial_gain=sum(s["radial_gain"] > 0 for s in expanded),
                  expansion_needs_transverse=sum(s["radial_gain"] <= 0 for s in expanded),
                  mean_radial_gain=mean(s["radial_gain"] for s in steps),
                  mean_transverse_gain=mean(s["transverse_gain"] for s in steps),
                  max_gain_identity_residual=max(s["gain_residual"] for s in steps),
                  max_sgd_residual=max(s["one_step_sgd_residual"] for s in steps),
                  local_hvp={}, by_length={})
    for name in NODES:
        errors = np.array([s["local_hvp_relative"][name] for s in steps])
        result["local_hvp"][name] = dict(mean=float(errors.mean()), median=float(np.median(errors)),
                                         max=float(errors.max()), p95=float(np.quantile(errors, .95)))
    for n in cases[0]["snapshots"]:
        snap = [c["snapshots"][n] for c in cases]
        actual = np.array([s["actual"] for s in snap])
        def err(pred):
            pred = np.array(pred)
            mask = np.abs(actual) > SIGN_EPS
            return dict(mae=float(np.mean(abs(pred - actual))),
                        max_abs=float(np.max(abs(pred - actual))),
                        sign_hits=int(np.sum((pred[mask] * actual[mask] > 0) & (abs(pred[mask]) > SIGN_EPS))),
                        sign_n=int(mask.sum()))
        part = dict(true_norm=mean(s["parameter_norm"] for s in snap), rolled={}, jacobian={}, projection={},
                    mean_abs_observed_logodds=float(np.abs(actual).mean()),
                    mean_abs_semantic_alignment=float(np.abs([s["semantic_alignment"] for s in snap]).mean()))
        for name in ("identity", *NODES):
            p = [s["combined"][name] for s in snap]
            part["rolled"][name] = dict(
                parameter_mean_relative=mean(z["parameter_rel"] for z in p),
                parameter_mean_cosine=mean(z["parameter_cos"] for z in p),
                ab_jacobian=err([z["semantic_ab"] for z in p]),
                integrated_jacobian=err([z["semantic_integrated"] for z in p]))
        for name in NODES:
            part["jacobian"][name] = err([s["jacobian_on_true_delta"][name] for s in snap])
        decomposition = {k: np.array([s["projected_accumulated"][k] for s in snap])
                         for k in ("initial", "radial", "transverse")}
        part["projection"] = {k: dict(mean_abs=float(abs(v).mean()), mean_signed=float(v.mean()))
                              for k, v in decomposition.items()}
        part["projection"]["sum_error"] = err(sum(decomposition.values()))
        result["by_length"][n] = part
    return result


def work(job):
    init, seeds, horizon = job
    torch.set_num_threads(1)
    state = torch.load(E2 / f"checkpoint-{init}.pt", map_location="cpu", weights_only=True)
    assert state["init"] == init
    return [one_case(state, s, prepared, horizon) for s in seeds for prepared in (False, True)]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(development, workers):
    manifest = exp.check_manifest()
    inits = manifest["initializations"]
    seeds = manifest["evaluation_seeds"][:4]
    horizon = 64
    if development:
        inits, seeds, horizon = inits[:1], [360001], 8
    jobs = [(i, seeds, horizon) for i in inits]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            cases = [row for group in pool.map(work, jobs) for row in group]
    else:
        cases = [row for group in map(work, jobs) for row in group]
    summary = {arm: aggregate([c for c in cases if c["arm"] == arm]) for arm in ("plain", "prepared")}
    for arm, r in summary.items():
        assert r["max_sgd_residual"] < 1e-11 and r["max_gain_identity_residual"] < 1e-11
        print(arm, "steps", r["steps"], "local relative errors",
              {k: round(v["mean"], 9) for k, v in r["local_hvp"].items()},
              "expansions", r["expanded"], flush=True)
    result = dict(source_manifest_sha256=sha(E2 / "manifest.json"), script_sha256=sha(Path(__file__)),
                  precision="FP32 frozen starting parameters promoted to FP64 before AB and BA; "
                            "the event and suffix steps use the original E2 code.",
                  panel="Same first four test episodes as E2 transport; descriptive mechanistic reuse.",
                  access="Both reference paths are required to locate each line segment. "
                         "No measured BA displacement resets any rolled vector after length zero.",
                  summary=summary, cases=cases)
    if not development:
        path = ROOT / "results.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
        tmp.replace(path)
        print(path)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("mode", choices=("dev", "evaluate"))
    arg.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    args = arg.parse_args()
    evaluate(args.mode == "dev", args.workers)

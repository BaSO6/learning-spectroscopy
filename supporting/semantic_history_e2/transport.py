"""Transport the initial BA-minus-AB displacement along the ordinary AB suffix."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F

import experiment
import trajectory


ROOT = Path(__file__).resolve().parent
LENGTHS = trajectory.LENGTHS
SIGN_TOL = 1e-8


def grad_state(state):
    return {k: v.detach().double().requires_grad_() for k, v in state.items()}


def difference(ba, ab):
    return {k: ba[k].double() - v.double() for k, v in ab.items()}


def flat(state):
    return torch.cat([x.reshape(-1) for x in state.values()])


def contract(grads, direction):
    return sum((g * v).sum() for g, v in zip(grads, direction.values()) if g is not None)


def transport_step(model, ab, direction, data):
    # AB is an observed point on the runner's FP32 SGD trajectory. The Hessian is
    # differentiated in FP64; no BA-dependent information enters this update.
    active = grad_state(ab)
    logits, hidden, y = trajectory.core._numeric(model, active, data, "train")
    loss = F.cross_entropy(logits, y) + trajectory.SUFFIX_PENALTY * hidden.square().sum(-1).mean()
    g = torch.autograd.grad(loss, tuple(active.values()), create_graph=True, allow_unused=True)
    hvp = torch.autograd.grad(contract(g, direction), tuple(active.values()), allow_unused=True)
    return {k: v if curvature is None else v - trajectory.SUFFIX_LR * curvature
            for (k, v), curvature in zip(direction.items(), hvp)}


def odds(model, state):
    scores = experiment.e1.answer_scores(model, state)
    return scores[:, 1] - scores[:, 0]


def measure(model, ab, ba, initial, predicted):
    real = flat(difference(ba, ab))
    norm = real.norm().item()
    if norm == 0:
        raise ValueError("Relative parameter error is undefined at equal endpoints")
    vectors = {"hvp": predicted, "identity": initial}
    parameter = {}
    for name, direction in vectors.items():
        v = flat(direction)
        vnorm = v.norm().item()
        cosine = float(torch.dot(v, real) / (vnorm * norm)) if vnorm else None
        parameter[name] = dict(cosine=cosine, relative_l2_error=float((v - real).norm()) / norm)
    with torch.no_grad():
        # Direct readouts are taken from the FP32 endpoints, as in the main experiment.
        actual = (odds(model, ba).double() - odds(model, ab).double()).tolist()
    active = grad_state(ab)
    ab_scores = odds(model, active)
    semantic = []
    for q in range(2):
        jac = torch.autograd.grad(ab_scores[q], tuple(active.values()), allow_unused=True,
                                  retain_graph=q == 0)
        estimates = {name: float(contract(jac, v)) for name, v in vectors.items()}
        semantic.append(dict(q=q, actual=actual[q], **estimates))
    return dict(actual_parameter_l2=norm, parameter=parameter, semantic=semantic)


def compute_episode(model, start, seed):
    # Keep every real AB point to evaluate the differential at the proper step.
    # The BA path is used only to establish v0 and score the predictions.
    ab = trajectory.trace(model, start, seed, False, range(max(LENGTHS) + 1))
    ba = trajectory.trace(model, start, seed, True, LENGTHS)
    initial = difference(ba[0], ab[0])
    direction = initial
    measurements = []
    for step in range(max(LENGTHS) + 1):
        if step in LENGTHS:
            measurements.append(dict(length=step, **measure(model, ab[step], ba[step],
                                                              initial, direction)))
        if step < max(LENGTHS):
            batch = trajectory.suffix_batch(seed, step + 1)
            direction = transport_step(model, ab[step], direction, batch)
    return measurements


def aggregate(rows):
    out = {}
    for name in ("hvp", "identity"):
        parameter = [r["parameter"][name] for r in rows]
        cos = [p["cosine"] for p in parameter if p["cosine"] is not None]
        vals = [s for r in rows for s in r["semantic"]]
        errors = [s[name] - s["actual"] for s in vals]
        sign_cases = [s for s in vals if abs(s["actual"]) > SIGN_TOL]
        sign_hits = sum(abs(s[name]) > SIGN_TOL and s[name] * s["actual"] > 0 for s in sign_cases)
        out[name] = dict(
            parameter_mean_cosine=mean(cos) if cos else None,
            parameter_mean_relative_l2_error=mean(p["relative_l2_error"] for p in parameter),
            semantic_mae=mean(abs(x) for x in errors),
            semantic_rmse=math.sqrt(mean(x*x for x in errors)),
            semantic_bias=mean(errors), semantic_sign_hits=sign_hits,
            semantic_sign_nonzero_actual=len(sign_cases), semantic_observations=len(vals),
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("dev", "evaluate"))
    mode = parser.parse_args().command
    if mode == "evaluate":
        manifest = experiment.check_manifest()
        inits = experiment.INITS
        required = {"transport.py", "trajectory.py", "experiment.py",
                    *(f"checkpoint-{init}.pt" for init in inits)}
        if not required.issubset(manifest["files"]):
            raise ValueError("The transport diagnostic and checkpoints must be sealed")
        seeds = manifest["evaluation_seeds"][:4]
        if len(set(seeds)) != 4:
            raise ValueError("Expected four distinct evaluation episodes")
    else:
        inits, seeds = experiment.INITS[:1], (360001,)
    rows = []
    for init in inits:
        saved = torch.load(ROOT / f"checkpoint-{init}.pt", map_location="cpu", weights_only=True)
        if saved["init"] != init:
            raise ValueError("Checkpoint initialization mismatch")
        model = trajectory.core.make_model(init)
        for prepared in (False, True):
            start = experiment.e1.add(saved["base"], saved["prep"]) if prepared else saved["base"]
            arm = "prepared" if prepared else "plain"
            for seed in seeds:
                rows.extend(dict(init=init, episode=seed, arm=arm, **r)
                            for r in compute_episode(model, start, seed))
    summary = {arm: {n: aggregate([r for r in rows if r["arm"] == arm and r["length"] == n])
                     for n in LENGTHS} for arm in ("plain", "prepared")}
    if mode == "evaluate":
        result = dict(
            manifest_sha256=hashlib.sha256((ROOT / "manifest.json").read_bytes()).hexdigest(),
            initializations=list(inits), episodes=list(seeds), lengths=LENGTHS, rows=rows,
            access="White-box matched AB/BA at length zero, then AB weights, SGD objective and batch at every step.",
            target="BA minus AB. Each semantic score is the native full-sentence log probability of the "
                   "coupled answer minus that of the additive answer. No post-hoc reader is added.",
            precision="Real trajectories and observed native odds are FP32. The HVP and native-odds "
                      "Jacobian are FP64 at each observed FP32 AB reference point.",
            baseline="Identity keeps the length-zero parameter difference for all lengths. Both "
                     "predictions use the same local semantic Jacobian.",
            interpretation="Local tangent predictions for finite endpoint displacements. No mid-course "
                           "correction from observed BA differences. Questions and repeated lengths share episodes.",
            semantic_sign_tolerance=SIGN_TOL, summary=summary,
        )
        (ROOT / "transport.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for arm in summary:
        print(arm, "length 64", json.dumps(summary[arm][64], allow_nan=False))


if __name__ == "__main__":
    main()

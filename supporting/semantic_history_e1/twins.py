"""One-step counterexample: an online pair loss and a separable frozen-target loss."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F

import core
import run


ROOT = Path(__file__).resolve().parent
INITS = (401, 409, 419, 431, 443)
TOL = 1e-10


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_manifest():
    path = ROOT / "manifest.json"
    manifest = json.loads(path.read_text())
    checkpoints = [f"checkpoint-{i}.pt" for i in INITS]
    if manifest["checkpoints"] != checkpoints or manifest["evaluation_seeds"] != list(range(811000, 811032)):
        raise ValueError("Unexpected E1 confirmation grid")
    required = {"core.py", "run.py", "protocol.md", *checkpoints}
    if not required.issubset(manifest["files"]):
        raise ValueError("Manifest omits an E1 input")
    for name, expected in manifest["files"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Frozen E1 input changed: {name}")
    return manifest, digest(path)


def fixed_targets(model, start, data):
    # Offline construction is allowed to see the original pairing and theta_0.
    # Keep a constant per sample, so matching raw loss values by subtraction
    # preserves separability as well as gradients.
    with torch.no_grad():
        _, h, _ = core._numeric(model, start, data, "train")
        i, j = data["pair"].T
        targets = torch.empty_like(h)
        targets[i], targets[j] = h[j], h[i]
        constants = 0.4 * (h - targets).square().sum(-1)
    return targets, constants


def one_step(model, start, data, pairs, targets, constants, frozen):
    logits, h, y = core._numeric(model, start, data, "train")
    ce = F.cross_entropy(logits, y)
    if frozen:
        # No runtime pair indices are consulted on this branch.
        per_row = 0.8 * (h - targets).square().sum(-1)
        raw = ce + per_row.mean()
        aligned = ce + (per_row - constants).mean()
    else:
        i, j = pairs.T
        raw = ce + 0.4 * (h[i] - h[j]).square().sum(-1).mean()
        aligned = raw
    grads = torch.autograd.grad(aligned, tuple(start.values()), allow_unused=True)
    norm = torch.stack([g.square().sum() for g in grads if g is not None]).sum().sqrt()
    if not torch.isfinite(norm) or norm.item() == 0:
        raise ValueError("Nonfinite or zero update norm")
    end = {k: (v if g is None else v - (core.STEP_NORM / norm) * g).detach()
           for (k, v), g in zip(start.items(), grads)}
    gradient = torch.cat([(torch.zeros_like(v) if g is None else g).reshape(-1)
                          for v, g in zip(start.values(), grads)])
    return end, gradient, float(raw.detach()), float(aligned.detach())


def check_episode(init, seed, model, start):
    data = core.episode(seed)
    targets, constants = fixed_targets(model, start, data)
    def step(frozen, alternate=False):
        pairs = data["alternate_pair" if alternate else "pair"]
        return one_step(model, start, data, pairs, targets, constants, frozen)

    pair, g_pair, l_pair, _ = step(False)
    twin, g_twin, l_twin, l_aligned = step(True)
    pair_alt, _, _, _ = step(False, True)
    twin_alt, _, _, _ = step(True, True)
    native = core.adapt(model, start, data, coupled=True, differentiable=False)
    with torch.no_grad():
        generated = [[run.greedy(model, state, q) for q in (0, 1)] for state in (pair, twin)]
        contexts = set()
        for q in (0, 1):
            for seq in (*core.ANSWERS[q], generated[0][q], generated[1][q]):
                contexts.update((q, tuple(seq[:n])) for n in range(len(seq)))
        queries, prefixes = zip(*sorted(contexts))
        logits = [core.report_batch(model, state, queries, prefixes) for state in (pair, twin)]
        score = [run.answer_scores(model, state) for state in (pair, twin)]
    numbers = dict(
        raw_pair_loss=l_pair, raw_twin_loss=l_twin, raw_loss_gap=l_twin - l_pair,
        offset=float(constants.mean()), aligned_loss_abs_gap=abs(l_aligned - l_pair),
        gradient_l2_gap=float((g_pair - g_twin).norm()),
        gradient_max_abs_gap=float((g_pair - g_twin).abs().max()),
        endpoint_l2_gap=run.distance(pair, twin), native_update_l2_gap=run.distance(pair, native),
        pair_update_norm=run.distance(pair, start), twin_update_norm=run.distance(twin, start),
        pair_rematch_l2=run.distance(pair, pair_alt), twin_rematch_l2=run.distance(twin, twin_alt),
        vocab_logit_max_abs_gap=float((logits[0] - logits[1]).abs().max()),
        sentence_logprob_max_abs_gap=float((score[0] - score[1]).abs().max()),
    )
    same = [a == b for a, b in zip(*generated)]
    for key in ("aligned_loss_abs_gap", "gradient_l2_gap", "endpoint_l2_gap", "native_update_l2_gap",
                "twin_rematch_l2", "vocab_logit_max_abs_gap", "sentence_logprob_max_abs_gap"):
        if not 0 <= numbers[key] <= TOL:
            raise AssertionError(f"init={init} seed={seed} {key}={numbers[key]}")
    if (not all(same) or numbers["pair_rematch_l2"] <= TOL
            or abs(numbers["raw_loss_gap"] - numbers["offset"]) > TOL
            or any(abs(numbers[k] - core.STEP_NORM) > TOL for k in ("pair_update_norm", "twin_update_norm"))):
        raise AssertionError(f"Counterfactual or update check failed for init={init} seed={seed}")
    return dict(init=init, episode=seed, metrics=numbers, greedy_match=same,
                pair_greedy=[run.in_words(s) for s in generated[0]],
                twin_greedy=[run.in_words(s) for s in generated[1]],
                online_label_hits=sum(generated[0][q] == core.ANSWERS[q][1] for q in (0, 1)),
                frozen_label_hits=sum(generated[1][q] == core.ANSWERS[q][0] for q in (0, 1)))


def execute(dev):
    if dev:
        inits, seeds, manifest_hash = [401], [230101, 230102], None
    else:
        manifest, manifest_hash = checked_manifest()
        inits, seeds = INITS, manifest["evaluation_seeds"]
    cases = []
    for init in inits:
        saved = torch.load(ROOT / f"checkpoint-{init}.pt", weights_only=True, map_location="cpu")
        if saved["init"] != init:
            raise ValueError("Checkpoint initialization mismatch")
        model = core.make_model(init).double()
        # Promote the deployed pre-update parameters, including its FP32 addition.
        state = run.add(saved["base"], saved["offsets"]["prospective"])
        start = {k: v.detach().double().requires_grad_() for k, v in state.items()}
        cases.extend(check_episode(init, seed, model, start) for seed in seeds)
    stats = {}
    for key in cases[0]["metrics"]:
        values = [c["metrics"][key] for c in cases]
        stats[key] = dict(min=min(values), mean=mean(values), max=max(values))
    summary = dict(cells=len(cases), questions_per_path=2 * len(cases),
                   identical_greedy=sum(sum(c["greedy_match"]) for c in cases),
                   online_label_hits=sum(c["online_label_hits"] for c in cases),
                   frozen_label_hits=sum(c["frozen_label_hits"] for c in cases), metrics=stats)
    if not dev:
        result = dict(
            source_manifest_sha256=manifest_hash, twins_script_sha256=digest(Path(__file__)),
            scope="One norm-matched step at a common FP64 starting point in the prospective arm.",
            targets="Constructed offline from original partner IDs and common starting representations. "
                    "Runtime separability holds conditional on the frozen per-sample targets.",
            constants="Subtract the frozen per-sample constant to align loss values. The raw twin "
                      "and its shifted form have identical gradients at every parameter point.",
            limit="Gradient equivalence is local at the construction point. Multi-step trajectories "
                  "and preparing the targets without original partners are outside this result.",
            summary=summary, cases=cases,
        )
        path = ROOT / "twins.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        tmp.replace(path)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("dev", "evaluate"))
    execute(parser.parse_args().command == "dev")

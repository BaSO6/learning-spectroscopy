"""Transfer the frozen E2 reporting models to four new suffix objectives."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
E2 = ROOT.parents[1] / "semantic_history_e2"
sys.path.insert(0, str(E2))
import experiment as e2
import trajectory

NAMES = ("familiar", "smooth_l1", "soft_labels", "contrastive", "covariance")
RULES = ("sgd", "equal_path")
SEEDS = tuple(range(853000, 853024))
T = (0, 16, 64)


def loss_for(name, logits, hidden, labels, pairs):
    if name == "soft_labels":
        return F.cross_entropy(logits, labels, label_smoothing=0.15)
    ce = F.cross_entropy(logits, labels)
    if name == "familiar":
        return ce + 0.1 * hidden.square().sum(-1).mean()
    if name == "smooth_l1":
        return ce + 0.1 * ((hidden.square() + 0.01**2).sqrt() - 0.01).sum(-1).mean()
    if name == "contrastive":
        normed = F.normalize(hidden, dim=1)
        similarity = normed @ normed.T / 0.25
        diagonal = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
        partner = torch.empty_like(labels)
        i, j = pairs.T
        partner[i], partner[j] = j, i
        return ce + 0.4 * F.cross_entropy(similarity.masked_fill(diagonal, -torch.inf), partner)
    if name == "covariance":
        centered = hidden - hidden.mean(0)
        covariance = centered.T @ centered / (len(labels) - 1)
        target = torch.eye(hidden.shape[1], device=hidden.device, dtype=hidden.dtype) * 0.2
        return ce + 0.4 * (covariance - target).square().sum()
    raise ValueError(name)


def update(model, state, batch, name, rule):
    active = {k: v.detach().requires_grad_() for k, v in state.items()}
    logits, h, labels = e2.core._numeric(model, active, batch, "train")
    grads = torch.autograd.grad(loss_for(name, logits, h, labels, batch["pair"]),
                                tuple(active.values()), allow_unused=True)
    norm = torch.stack([g.square().sum() for g in grads if g is not None]).sum().sqrt().item()
    if not 0 < norm < float("inf"):
        raise ArithmeticError(f"Unexpected gradient norm {norm}")
    eta = 0.08 if rule == "sgd" else 0.03 / norm
    with torch.no_grad():
        end = {k: v.detach() if g is None else v - eta*g
               for (k, v), g in zip(active.items(), grads)}
    return end, eta * norm


def decode(model, state):
    # The same native prefix decoder for both questions, with no answer mask.
    prefixes = [(), ()]
    active = [0, 1]
    max_length = max(len(s) for options in e2.core.ANSWERS for s in options) + 2
    for _ in range(max_length):
        ids = e2.core.report_batch(model, state, active, [prefixes[q] for q in active]).argmax(-1)
        next_active = []
        for q, token in zip(active, ids.tolist()):
            prefixes[q] += (token,)
            if token != e2.core.EOS_ID:
                next_active.append(q)
        active = next_active
        if not active:
            break
    return prefixes


def record(file, model, end, saved, prepared, data, key, length, travel, seed, first, second):
    prep = saved["prep"] if prepared else None
    reader = saved["reader_prep" if prepared else "reader_base"]
    with torch.no_grad():
        for adapted in (False, True):
            state = e2.add_reader(end, reader, prep) if adapted else end
            arm = ("CD" if prepared else "AB")[int(adapted)]
            scores = e2.e1.answer_scores(model, state)
            words = decode(model, state)
            row = dict(init=saved["init"], seed=seed, arm=arm, key=key, t=length,
                       first=first, second=second, path_length=travel, tokens=words,
                       nll=(-scores.log_softmax(-1)[:,first]).tolist(),
                       task_acc=float(e2.core.normal_accuracy(model, state, data)))
            file.write(json.dumps(row, separators=(",", ":"), allow_nan=False)+"\n")


def validate_implementation():
    m = e2.core.make_model(499)
    start = dict(m.named_parameters())
    batch = trajectory.suffix_batch(438000, 1)
    one, _ = update(m, start, batch, "familiar", "sgd")
    reference = trajectory.suffix_step(m, start, batch)
    if not all(torch.equal(v, reference[k]) for k, v in one.items()):
        raise ValueError("Familiar SGD differs from E2")
    norms = {}
    for name in NAMES:
        end, _ = update(m, start, batch, name, "equal_path")
        actual = e2.e1.distance(end, start)
        if abs(actual-0.03) > 1e-6:
            raise ValueError(f"Unexpected path length: {actual}")
        if decode(m, end) != [e2.e1.greedy(m, end, q) for q in (0,1)]:
            raise ValueError("Batch and scalar decoding disagree")
        norms[name] = actual
    return norms


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal():
    e2.check_manifest()
    checks = validate_implementation()
    dependencies = {f"../../semantic_history_e2/{p}": d for p,d in
                    json.loads((E2/"manifest.json").read_text())["files"].items()}
    deps = ["protocol.md", "run.py", "score.py", "../../semantic_history_e2/manifest.json"]
    dependencies.update({p: digest(ROOT / p) for p in deps})
    manifest = dict(files=dependencies, inits=e2.INITS, episodes=SEEDS, lengths=T,
                    objectives=NAMES, rules=RULES, smoke_step_norms=checks)
    with (ROOT/"manifest.json").open("x") as stream:
        json.dump(manifest, stream, indent=2)


def check_seal():
    manifest = json.loads((ROOT/"manifest.json").read_text())
    if any(digest(ROOT / p) != expected for p,expected in manifest["files"].items()):
        raise ValueError("Frozen file changed")
    return manifest


def evaluate(init):
    manifest = check_seal()
    saved = torch.load(E2 / f"checkpoint-{init}.pt", weights_only=True)
    model = e2.core.make_model(init)
    dest = ROOT / f"raw-{init}.jsonl.gz"
    tmp = dest.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as out:
        for seed in manifest["episodes"]:
            data = e2.core.episode(seed)
            batches = [trajectory.suffix_batch(seed, n) for n in range(1,65)]
            for prepared in (False, True):
                base = e2.e1.add(saved["base"], saved["prep"]) if prepared else saved["base"]
                for first in (0,1):
                    for second in (0,1):
                        z = trajectory.trace(model, base, seed, bool(first), [0],
                                             second_coupled=bool(second))[0]
                        args = (seed, first, second)
                        record(out, model, z, saved, prepared, data, "common", 0, 0, *args)
                        for name in NAMES:
                            for rule in RULES:
                                end, travel = z, 0.0
                                for step,batch in enumerate(batches, start=1):
                                    end, delta = update(model, end, batch, name, rule)
                                    travel += delta
                                    if step in T:
                                        record(out, model, end, saved, prepared, data,
                                               f"{name}/{rule}", step, travel, *args)
    tmp.replace(dest)
    print(dest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("seal","evaluate"))
    parser.add_argument("init", nargs="?", type=int, choices=e2.INITS)
    args = parser.parse_args()
    if args.mode == "seal":
        seal()
    else:
        evaluate(args.init)

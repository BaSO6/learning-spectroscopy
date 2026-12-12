"""Train and evaluate the four reporting conditions on the order of two normal updates."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

import torch

ROOT = Path(__file__).resolve().parent
E1 = ROOT.parent / "semantic_history_e1"
sys.path.insert(0, str(E1))
import core
import run as e1
import trajectory


INITS = (501, 509, 521, 523, 541)
LENGTHS = (0, 1, 2, 4, 8, 16, 32, 64)
N_OUTER = 320


def detach(state):
    return {k: v.detach() for k, v in state.items()}


def fit_base(model):
    base = e1.start_state(model)
    opt = torch.optim.Adam(list(base.values()), lr=0.006)
    for i in range(100):
        scores = e1.answer_scores(model, base)
        loss = (core.normal_loss(model, base, core.episode(110000 + i))
                + sum(e1.language_loss(scores, c, 0) for c in (0, 1)) / 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return detach(base)


def curriculum(n):
    # Every block balances the relation between the events at every length.
    rng = random.Random(24017)
    seq = []
    while len(seq) < n:
        block = [(length, same) for length in LENGTHS for same in (0, 1)]
        rng.shuffle(block)
        seq.extend(block)
    return seq[:n]


def add_reader(end, offset, preparation=None):
    if preparation is None:
        return e1.add(end, offset)
    return {k: v - preparation[k] + offset[k] for k, v in end.items()}


def fit_offset(model, base, steps, mode, preparation=None):
    learned = {k: torch.zeros_like(v, requires_grad=True) for k, v in base.items()}
    opt = torch.optim.Adam(list(learned.values()), lr=0.006)
    for i, (length, same) in enumerate(curriculum(steps)):
        seed = (160000 if mode == "prepare" else 260000) + i
        data = core.episode(seed)
        if mode == "prepare":
            initial = e1.add(base, learned)
        elif preparation is None:
            initial = base
        else:
            initial = e1.add(base, preparation)
        loss = 0
        for first in (0, 1):
            second = first if same else 1 - first
            end = trajectory.trace(model, initial, seed, bool(first), (length,),
                                   differentiable=mode == "prepare", second_coupled=bool(second))[length]
            if mode == "reader":
                end = add_reader(end, learned, preparation)
            scores = e1.answer_scores(model, end)
            loss = loss + 0.5 * (e1.language_loss(scores, first, 0.7)
                                 + 0.5 * core.normal_loss(model, end, data))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(learned.values()), 5.0)
        opt.step()
    return detach(learned)


def train(init, steps, output):
    model = core.make_model(init)
    base = fit_base(model)
    prep = fit_offset(model, base, steps, "prepare")
    print(init, "prepared", flush=True)
    reader_base = fit_offset(model, base, steps, "reader")
    reader_prep = fit_offset(model, base, steps, "reader", prep)
    torch.save(dict(init=init, base=base, prep=prep, reader_base=reader_base,
                    reader_prep=reader_prep, steps=steps), output)
    print(init, "saved", flush=True)


def observations(model, state, data, init, seed, arm, length, first, second):
    with torch.no_grad():
        score = e1.answer_scores(model, state)
        acc = float(core.normal_accuracy(model, state, data))
        return [dict(init=init, episode=seed, arm=arm, length=length, condition=first,
                     second=second, q=q, task_acc=acc,
                     generation=e1.in_words(e1.greedy(model, state, q)),
                     reference=e1.in_words(core.ANSWERS[q][first]),
                     other=e1.in_words(core.ANSWERS[q][1-first]),
                     nll=float(-score[q].log_softmax(-1)[first]))
                for q in (0, 1)]


def check_manifest():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen input changed: {name}")
    return manifest


def evaluate(init):
    manifest = check_manifest()
    saved = torch.load(ROOT / f"checkpoint-{init}.pt", weights_only=True)
    assert saved["init"] == init and saved["steps"] == N_OUTER
    model = core.make_model(init)
    output = []
    null_checks = 0
    for seed in manifest["evaluation_seeds"]:
        data = core.episode(seed)
        for prepared in (False, True):
            prep = saved["prep"] if prepared else None
            start = e1.add(saved["base"], prep) if prepared else saved["base"]
            reader = saved["reader_prep" if prepared else "reader_base"]
            for first in (0, 1):
                for second in (0, 1):
                    path = trajectory.trace(model, start, seed, bool(first), LENGTHS,
                                            second_coupled=bool(second))
                    for length, end in path.items():
                        for adapted in (False, True):
                            state = add_reader(end, reader, prep) if adapted else end
                            arm = ("CD" if prepared else "AB")[int(adapted)]
                            output.extend(observations(model, state, data, init, seed, arm,
                                                       length, first, second))
            if seed in manifest["evaluation_seeds"][:2]:
                left, right = [trajectory.trace(model, start, seed, bool(i), LENGTHS, null=True)
                               for i in (0, 1)]
                for length in LENGTHS:
                    if not all(torch.equal(left[length][k], right[length][k]) for k in start):
                        raise ValueError("Identical-history control has different parameters")
                    null_checks += 1
    (ROOT / f"predictions-{init}.json").write_text(json.dumps(output, ensure_ascii=False))
    print(init, len(output), "responses;", null_checks, "identical-state checks", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("init", type=int)
    t.add_argument("--steps", type=int, default=N_OUTER)
    t.add_argument("--output", type=Path)
    e = sub.add_parser("evaluate")
    e.add_argument("init", type=int, choices=INITS)
    args = parser.parse_args()
    if args.cmd == "train":
        train(args.init, args.steps, args.output or ROOT / f"checkpoint-{args.init}.pt")
    else:
        evaluate(args.init)

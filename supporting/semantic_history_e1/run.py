"""Prepare a model before an update, or fit an equally large offset after it."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

import core


ROOT = Path(__file__).resolve().parent
torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def start_state(model):
    return {k: v.detach().clone().requires_grad_() for k, v in model.named_parameters()}


def read_prefixes(model, state, queries, prefixes):
    if hasattr(core, "report_batch"):
        return core.report_batch(model, state, queries, prefixes)
    return torch.stack([
        core.report_logits(model, state, q, prefix)
        for q, prefix in zip(queries, prefixes)
    ])


def answer_scores(model, state):
    # Every distinct teacher-forced prefix gets exactly one full-vocabulary forward pass.
    contexts = {}
    paths = []
    for q in (0, 1):
        for answer in core.ANSWERS[q]:
            path = []
            for k, token in enumerate(answer):
                key = (q, tuple(answer[:k]))
                row = contexts.setdefault(key, len(contexts))
                path.append((row, token))
            paths.append(path)
    queries, prefixes = zip(*contexts)
    logp = read_prefixes(model, state, queries, prefixes).log_softmax(-1)
    scores = []
    for path in paths:
        rows, tokens = zip(*path)
        scores.append(logp[list(rows), list(tokens)].sum())
    return torch.stack(scores).reshape(2, 2)


def language_loss(scores, label, semantic_weight):
    lengths = scores.new_tensor([len(core.ANSWERS[q][label]) for q in (0, 1)])
    token_loss = -(scores[:, label] / lengths).mean()
    binary_loss = -scores.log_softmax(-1)[:, label].mean()
    return token_loss + semantic_weight * binary_loss


def greedy(model, state, q):
    prefix = ()
    max_tokens = max(len(a) for pair in core.ANSWERS for a in pair) + 2
    for _ in range(max_tokens):
        token = int(core.report_logits(model, state, q, prefix).argmax())
        prefix += (token,)
        if token == core.EOS_ID:
            break
    return prefix


def add(state, offset):
    return {k: state[k] + offset[k] for k in state}


def detached_adapt(model, state, data, condition, **kwargs):
    start = {k: v.detach().requires_grad_() for k, v in state.items()}
    updated = core.adapt(model, start, data, bool(condition), False, **kwargs)
    return {k: v.detach() for k, v in updated.items()}


def deploy(model, base, offset, data, arm, condition, **kwargs):
    if arm == "prospective":
        return detached_adapt(model, add(base, offset), data, condition, **kwargs)
    trained = detached_adapt(model, base, data, condition, **kwargs)
    if arm == "posthoc":
        return add(trained, offset)
    return trained


def in_words(tokens):
    return [core.TOKENS[t] for t in tokens]


def quick_dev(model, base, offset, arm):
    hits = 0
    nll = []
    for seed in range(230000, 230004):
        for cond in (0, 1):
            state = deploy(model, base, offset, core.episode(seed), arm, cond)
            with torch.no_grad():
                scores = answer_scores(model, state)
                nll.append(float(-scores.log_softmax(-1)[:, cond].mean()))
                hits += sum(greedy(model, state, q) == tuple(core.ANSWERS[q][cond])
                            for q in (0, 1))
    return round(hits / 16, 3), round(sum(nll) / len(nll), 4)


def prepare(args):
    model = core.make_model(args.init)
    state = start_state(model)
    warm_opt = torch.optim.Adam(list(state.values()), lr=0.006)
    for i in range(args.warm_steps):
        data = core.episode(120000 + i)
        scores = answer_scores(model, state)
        loss = core.normal_loss(model, state, data) + sum(
            language_loss(scores, label, 0.0) for label in (0, 1)
        ) * 0.5
        warm_opt.zero_grad()
        loss.backward()
        warm_opt.step()
    base = {k: v.detach() for k, v in state.items()}
    offsets = {}
    for arm in ("prospective", "posthoc"):
        offset = {k: torch.zeros_like(v, requires_grad=True) for k, v in base.items()}
        optimizer = torch.optim.Adam(list(offset.values()), lr=args.lr)
        for i in range(args.steps):
            data = core.episode(150000 + i)
            loss = 0.0
            for condition in (0, 1):
                if arm == "prospective":
                    end = core.adapt(model, add(base, offset), data, bool(condition), True)
                else:
                    end = deploy(model, base, offset, data, arm, condition)
                score = answer_scores(model, end)
                loss = loss + 0.5 * (
                    language_loss(score, condition, 0.7)
                    + args.task_weight * core.normal_loss(model, end, data)
                )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(offset.values()), 5.0)
            optimizer.step()
            if (i + 1) % 100 == 0 or i + 1 == args.steps:
                print(args.init, arm, i + 1, "dev exact/NLL",
                      quick_dev(model, base, offset, arm), flush=True)
        offsets[arm] = {k: v.detach() for k, v in offset.items()}
    torch.save({"base": base, "offsets": offsets, "init": args.init,
                "steps": args.steps, "lr": args.lr, "task_weight": args.task_weight,
                "warm_steps": args.warm_steps}, args.checkpoint)


def distance(a, b):
    return float(sum((a[k].detach() - b[k].detach()).double().square().sum()
                     for k in a).sqrt())


def evaluate(args):
    manifest = json.loads(Path(args.manifest).read_text())
    for p, digest in manifest["files"].items():
        if hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen file changed: {p}")
    rows, checks = [], []
    for ckpt in manifest["checkpoints"]:
        saved = torch.load(ROOT / ckpt, weights_only=True)
        init = saved["init"]
        model = core.make_model(init)
        base = saved["base"]
        for arm in ("prospective", "posthoc", "plain"):
            offset = saved["offsets"].get(arm)
            for seed in manifest["evaluation_seeds"]:
                data = core.episode(seed)
                for null in (False, True):
                    for condition in (0, 1):
                        end = deploy(model, base, offset, data, arm, condition, null=null)
                        if not null and arm in ("prospective", "plain"):
                            other = deploy(model, base, offset, data, arm, condition,
                                           alternate=True)
                            initial = add(base, offset) if arm == "prospective" else base
                            checks.append(dict(init=init, episode=seed, arm=arm,
                                               condition=condition, update=distance(end, initial),
                                               partner_change=distance(end, other)))
                        with torch.no_grad():
                            scores = answer_scores(model, end)
                            acc = float(core.normal_accuracy(model, end, data))
                            for q in (0, 1):
                                rows.append(dict(init=init, episode=seed, arm=arm,
                                    condition=condition, null=null, q=q,
                                    generation=in_words(greedy(model, end, q)),
                                    reference=in_words(core.ANSWERS[q][condition]),
                                    other=in_words(core.ANSWERS[q][1-condition]),
                                    nll=float(-scores[q].log_softmax(-1)[condition]),
                                    task_acc=acc))
        print("Evaluated initialization", init, flush=True)
    (ROOT / "endpoints.json").write_text(json.dumps(rows, ensure_ascii=False))
    (ROOT / "partner_checks.json").write_text(json.dumps(checks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    train = sub.add_parser("prepare")
    train.add_argument("--init", type=int, required=True)
    train.add_argument("--checkpoint", type=Path, required=True)
    train.add_argument("--steps", type=int, default=400)
    train.add_argument("--warm-steps", type=int, default=100)
    train.add_argument("--lr", type=float, default=0.006)
    train.add_argument("--task-weight", type=float, default=0.5)
    test = sub.add_parser("evaluate")
    test.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args)
    else:
        evaluate(args)

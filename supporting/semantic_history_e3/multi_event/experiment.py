"""Train frozen prospective and post-hoc report parameters, then evaluate 3-bit histories."""
import argparse
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import random
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
FISH = ROOT.parents[1]
sys.path.insert(0, str(FISH / "semantic_history_e1"))
import core
import run as e1
sys.path.insert(0, str(FISH / "semantic_history_e2"))
import trajectory

INITS = (601, 607, 613, 617, 619)
TEST = tuple(range(3600000, 3600016))
HIST = tuple(itertools.product((0, 1), repeat=3))
LENGTHS = (0, 16, 64)
PAIR = core.ANSWERS[0]
ARMS = ("plain", "posthoc", "prospective")


def model_for(i):
    model = core.make_model(i)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(i + 12000)
        q = torch.nn.Embedding(3, 32)
        with torch.no_grad():
            q.weight[:2].copy_(model.question.weight)
        model.question = q
    assert sum(p.numel() for p in model.parameters()) == 3508
    return model


CONTEXT = {}
PATHS = []
for question in range(3):
    for sentence in PAIR:
        path = []
        for pos, token in enumerate(sentence):
            idx = CONTEXT.setdefault((question, tuple(sentence[:pos])), len(CONTEXT))
            path.append((idx, token))
        PATHS.append(path)
QUERIES, PREFIXES = zip(*CONTEXT)
STAGES = torch.arange(3)
SENTENCE_LENGTHS = torch.tensor([len(s) for s in PAIR])


def answer_logp(model, state):
    lp = core.report_batch(model, state, QUERIES, PREFIXES).log_softmax(-1)
    return torch.stack([lp[tuple(zip(*path))].sum() for path in PATHS]).reshape(3, 2)


def language(logp, bits, strength):
    labels = torch.tensor(bits)
    token = -(logp[STAGES, labels] / SENTENCE_LENGTHS[labels]).mean()
    return token + strength * F.cross_entropy(logp, labels)


def detach(state):
    return {k: v.detach() for k, v in state.items()}


def events(model, state, data, word, differentiable=False, null=False):
    for bit in ((0, 0, 0) if null else word):
        state = core.adapt(model, state, data, bool(bit), differentiable)
    return state


def schedule():
    rng = random.Random(7127)
    for _ in range(80):
        representatives = list(HIST[:4])
        rng.shuffle(representatives)
        yield from representatives


def train(init):
    model = model_for(init)
    warm = e1.start_state(model)
    opt = torch.optim.Adam(list(warm.values()), lr=.006)
    for i in range(100):
        data = core.episode(3400000 + i)
        lp = answer_logp(model, warm)
        loss = core.normal_loss(model, warm, data) + (
            language(lp, (0, 0, 0), 0) + language(lp, (1, 1, 1), 0)) / 2
        opt.zero_grad()
        loss.backward()
        opt.step()
    base = detach(warm)
    ck = dict(init=init, base=base)
    for arm in ("prospective", "posthoc"):
        offset = {k: torch.zeros_like(v, requires_grad=True) for k, v in base.items()}
        opt = torch.optim.Adam(list(offset.values()), lr=.006)
        for i, bits in enumerate(schedule()):
            data = core.episode(3500000 + i)
            loss = 0.
            for word in (bits, tuple(1 - b for b in bits)):
                start = e1.add(base, offset) if arm == "prospective" else base
                end = events(model, start, data, word, differentiable=arm == "prospective")
                read = e1.add(end, offset) if arm == "posthoc" else end
                loss = loss + .5 * (language(answer_logp(model, read), word, .7)
                                    + .5 * core.normal_loss(model, read, data))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(offset.values()), 5.)
            opt.step()
        ck[arm] = detach(offset)
    torch.save(ck, ROOT / f"checkpoint-{init}.pt")
    print("Prepared", init, flush=True)


@torch.no_grad()
def read(model, state, data):
    prefixes = [(), (), ()]
    for _ in range(max(map(len, PAIR)) + 2):
        toks = core.report_batch(model, state, (0, 1, 2), tuple(prefixes)).argmax(-1).tolist()
        for i, tok in enumerate(toks):
            if not prefixes[i] or prefixes[i][-1] != core.EOS_ID:
                prefixes[i] += (tok,)
        if all(prefix[-1] == core.EOS_ID for prefix in prefixes):
            break
    logp = answer_logp(model, state).log_softmax(-1).tolist()
    return dict(generated=[list(p) for p in prefixes], candidate_logp=logp,
                task_acc=float(core.normal_accuracy(model, state, data)))


def output(model, ck, seed, bits, prepared, null=False):
    data = core.episode(seed)
    start = e1.add(ck["base"], ck["prospective"]) if prepared else ck["base"]
    state = events(model, start, data, bits, null=null)
    for length in range(65):
        if length in LENGTHS:
            for arm in (("prospective",) if prepared else ("plain", "posthoc")):
                dec = e1.add(state, ck["posthoc"]) if arm == "posthoc" else state
                yield dict(init=ck["init"], seed=seed, bits=list(bits), null=null, arm=arm,
                           length=length, **read(model, dec, data))
        if length < 64:
            state = trajectory.suffix_step(model, state, trajectory.suffix_batch(seed, length + 1))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dependencies():
    return ["experiment.py", "score.py", "protocol.md", "../../semantic_history_e1/core.py",
            "../../semantic_history_e1/run.py", "../../semantic_history_e2/trajectory.py",
            *(f"checkpoint-{i}.pt" for i in INITS)]


def seal():
    obj = dict(files={k: digest(ROOT / k) for k in dependencies()}, seeds=TEST, inits=INITS,
               vocabulary=core.TOKENS, answers=PAIR, histories=HIST,
               questions=[f"第{i}步的训练样本怎样计分？" for i in "一二三"])
    with (ROOT / "manifest.json").open("x") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def verify_seal():
    man = json.loads((ROOT / "manifest.json").read_text())
    if man["files"] != {k: digest(ROOT / k) for k in dependencies()}:
        raise ValueError("Frozen file mismatch")
    if man["seeds"] != list(TEST) or man["inits"] != list(INITS):
        raise ValueError("Unexpected sealed grid")
    return man


def evaluate(init):
    verify_seal()
    ck = torch.load(ROOT / f"checkpoint-{init}.pt", weights_only=True)
    model = model_for(init)
    with gzip.open(ROOT / f"rows-{init}.jsonl.gz", "wt") as f:
        for seed in TEST:
            for prepared in (False, True):
                for word in HIST:
                    for row in output(model, ck, seed, word, prepared):
                        f.write(json.dumps(row) + "\n")
                # Identical-path null. Execute all eight nominal inputs once per initialization;
                # use the same deterministic physical endpoint for all nominal labels thereafter.
                nulls = list(output(model, ck, seed, HIST[0], prepared, null=True))
                for word in HIST:
                    if seed == TEST[0] and word != HIST[0]:
                        repeated = list(output(model, ck, seed, word, prepared, null=True))
                        for a, b in zip(nulls, repeated):
                            assert all(a[k] == b[k] for k in ("generated", "candidate_logp", "task_acc"))
                    for row in nulls:
                        f.write(json.dumps(dict(row, bits=list(word))) + "\n")
    print("Evaluated", init, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "seal", "evaluate"))
    p.add_argument("init", nargs="?", type=int, choices=INITS)
    args = p.parse_args()
    if args.mode == "seal":
        seal()
    elif args.init is None:
        p.error("Missing initialization")
    else:
        (train if args.mode == "train" else evaluate)(args.init)

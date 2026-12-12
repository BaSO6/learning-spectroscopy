"""Crossed history-length and reporting-delay experiment on the E3 native model."""
import argparse
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import random
import sys

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
FISH = ROOT.parents[1]
sys.path.insert(0, str(FISH / "semantic_history_e1"))
import core
import run as e1
sys.path.insert(0, str(FISH / "semantic_history_e2"))
import trajectory

INITS = (701, 709, 719, 727, 733)
SEEDS = tuple(range(4700000, 4700016))
DELAYS = (0, 16, 64)
PAIR = core.ANSWERS[0]
ARMS = ("plain", "posthoc", "immediate", "durable")


def model_for(init):
    m = core.make_model(init)
    with torch.random.fork_rng(devices=[]):
        torch.random.manual_seed(init + 11000)
        question = torch.nn.Embedding(4, 32)
        with torch.no_grad():
            question.weight[:2].copy_(m.question.weight)
        m.question = question
    assert sum(p.numel() for p in m.parameters()) == 3540
    return m


CONTEXTS = {}
PATHS = []
for q in range(4):
    for answer in PAIR:
        path = [(CONTEXTS.setdefault((q, tuple(answer[:i])), len(CONTEXTS)), token)
                for i, token in enumerate(answer)]
        PATHS.append(path)
QUERIES, PREFIXES = zip(*CONTEXTS)
LENGTHS = torch.tensor([len(a) for a in PAIR])


def sentence_scores(model, state):
    token = core.report_batch(model, state, QUERIES, PREFIXES).log_softmax(-1)
    return torch.stack([token[tuple(zip(*path))].sum() for path in PATHS]).reshape(4,2)


def report_loss(scores, bits, strength):
    chosen = torch.tensor(bits)
    scores = scores[:len(bits)]
    return -(scores[torch.arange(len(bits)), chosen]/LENGTHS[chosen]).mean() + strength*F.cross_entropy(scores, chosen)


@torch.no_grad()
def read(model, state, data, n):
    queries = list(range(n))
    prefixes = [() for _ in queries]
    for _ in range(max(map(len, PAIR))+2):
        tokens = core.report_batch(model, state, queries, prefixes).argmax(-1).tolist()
        for q,tok in enumerate(tokens):
            if not prefixes[q] or prefixes[q][-1] != core.EOS_ID:
                prefixes[q] += (tok,)
        if all(p[-1] == core.EOS_ID for p in prefixes):
            break
    return dict(words=prefixes, logp=sentence_scores(model,state)[:n].log_softmax(-1).tolist(),
                task=float(core.normal_accuracy(model,state,data)))


def warmup(model):
    state = e1.start_state(model)
    optimizer = torch.optim.Adam(list(state.values()),lr=.006)
    for i in range(100):
        data = core.episode(4500000 + i)
        scores = sentence_scores(model,state)
        loss = core.normal_loss(model,state,data) + sum(report_loss(scores,(b,)*4,0) for b in (0,1))/2
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return {k:v.detach() for k,v in state.items()}


def curriculum():
    rng = random.Random(81521)
    for _ in range(5):
        block = []
        for n, t, j in itertools.product(range(1,5),DELAYS,range(8)):
            word = tuple((j>>i)&1 for i in range(n-1)) + (0,)
            block.append((word,t))
        rng.shuffle(block)
        yield from block


def prepare(init):
    model = model_for(init)
    base = warmup(model)
    saved = {"init":init, "base":base}
    for arm in ("immediate","durable","posthoc"):
        offset = {k:torch.zeros_like(v,requires_grad=True) for k,v in base.items()}
        optimizer = torch.optim.Adam(list(offset.values()),lr=.006)
        for i,(word,delay) in enumerate(curriculum()):
            seed = 4600000 + i
            data = core.episode(seed)
            batches = [trajectory.suffix_batch(seed,j) for j in range(1,delay+1)] if arm!="immediate" else []
            loss = 0
            for bits in (word, tuple(1-b for b in word)):
                state = base if arm=="posthoc" else e1.add(base,offset)
                for bit in bits:
                    state = core.adapt(model,state,data,bool(bit),arm!="posthoc")
                for batch in batches:
                    state = trajectory.suffix_step(model,state,batch,arm!="posthoc")
                if arm=="posthoc":
                    state = e1.add(state,offset)
                loss = loss + .5*(report_loss(sentence_scores(model,state),bits,.7)
                                  +.5*core.normal_loss(model,state,data))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(offset.values()),5.)
            optimizer.step()
        saved[arm] = {k:v.detach() for k,v in offset.items()}
        print(init,arm,flush=True)
    torch.save(saved,ROOT/f"model-{init}.pt")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal():
    paths = ["capacity.py","score.py","protocol.md","../../semantic_history_e1/core.py","../../semantic_history_e1/run.py",
             "../../semantic_history_e2/trajectory.py",*(f"model-{i}.pt" for i in INITS)]
    with (ROOT/"manifest.json").open("x") as f:
        json.dump(dict(files={p:digest(ROOT/p) for p in paths}, seeds=SEEDS, inits=INITS),f,indent=2)


def check_seal():
    man=json.loads((ROOT/"manifest.json").read_text())
    if any(digest(ROOT/p)!=d for p,d in man["files"].items()):
        raise ValueError("Frozen model or protocol changed")


def evaluate(init):
    check_seal()
    saved = torch.load(ROOT/f"model-{init}.pt",weights_only=True)
    model = model_for(init)
    with gzip.open(ROOT/f"rows-{init}.jsonl.gz","wt") as f:
        for seed in SEEDS:
            data=core.episode(seed)
            batches = [trajectory.suffix_batch(seed,j) for j in range(1,65)]
            for arm in ("plain","immediate","durable"):
                base = saved["base"] if arm=="plain" else e1.add(saved["base"],saved[arm])
                tree = {():base}
                for n in range(1,5):
                    for bits in itertools.product((0,1),repeat=n):
                        state = core.adapt(model,tree[bits[:-1]],data,bool(bits[-1]),False)
                        tree[bits] = state
                        for t in range(65):
                            if t in DELAYS:
                                for group in (("plain","posthoc") if arm=="plain" else (arm,)):
                                    endpoint = e1.add(state,saved["posthoc"]) if group=="posthoc" else state
                                    r = dict(init=init,seed=seed,arm=group,bits=bits,t=t,
                                             **read(model,endpoint,data,n))
                                    f.write(json.dumps(r, separators=(",",":"),allow_nan=False)+"\n")
                            if t<64:
                                state=trajectory.suffix_step(model,state,batches[t])
    print(init,"scored",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("train","seal","evaluate"))
    p.add_argument("init",type=int,nargs="?",choices=INITS)
    args=p.parse_args()
    if args.mode=="seal":
        seal()
    else:
        (prepare if args.mode=="train" else evaluate)(args.init)

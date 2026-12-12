"""Replay a prespecified subset after reveal, using double-precision autograd on scalar losses."""
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
import core
from teacher.data import preparation


def rows(path):
    with gzip.open(path, "rt") as f:
        for line in f:
            yield json.loads(line)


def forward(state, x):
    h = (x @ state[:, :24].reshape(-1, 4, 6).transpose(1, 2) + state[:, None, 24:28]).tanh()
    return (h * state[:, None, 28:]).sum(-1), h


def replay(start, xs, beta, arm, schedule, assets, pairs):
    state = start + (assets["delta"] if arm == "E" else 0)
    px, py = pairs
    def prep(s):
        margin, _ = forward(s, px)
        return F.binary_cross_entropy_with_logits(margin, py.expand_as(margin), reduction="none").mean(1)
    if schedule == "pre":
        for _ in range(4):
            state = state.detach().requires_grad_()
            state = state - .28 * torch.autograd.grad(prep(state).sum(), state)[0]
    output = {}
    for t, x in enumerate(xs):
        state = state.detach().requires_grad_()
        margin, h = forward(state, x)
        y = ((torch.arange(x.shape[-2]) // 2) % 2).to(state).expand_as(margin)
        ce = F.binary_cross_entropy_with_logits(margin, y, reduction="none")
        if t < 4:
            weighted = ce * (1 + 1.6 * (beta[:, 2, None] - .5) * (2*y - 1))
            dist = (h[:, ::2] - h[:, 1::2]).square().sum(-1).mean(1)
            energy = h.square().sum(-1).mean(1)
            loss = .35 * (weighted.mean(1) + .5*beta[:, 0]*dist + .5*beta[:, 1]*energy)
            if schedule == "mixed":
                loss = loss + .28 * prep(state)
        else:
            loss = .08 * (ce.mean(1) + .1 * h.square().sum(-1).mean(1))
        state = state - torch.autograd.grad(loss.sum(), state)[0]
        if t in (3,67):
            output[t-3] = state.detach()
    return output


def main():
    torch.set_num_threads(1)
    folder = BASE / "evaluation"
    assert (folder / "prediction-seal.json").is_file() and (folder / "results.json").is_file()
    key = json.loads((folder/"private/identities.json").read_text())
    pairs = set(zip(sorted(key["inits"]), sorted(key["episodes"])[::2]))
    truth = {r["id"]:r for r in rows(folder/"private/truth.jsonl.gz") if (r["init"],r["episode"]) in pairs}
    predictions = {r["id"]:r for r in rows(folder/"predictions.jsonl.gz") if r["id"] in truth}
    blocks = defaultdict(dict)
    for r in rows(folder/"inputs.jsonl.gz"):
        if r["id"] not in truth:
            continue
        v = truth[r["id"]]
        blocks[r["arm"],r["regime"],r["t"]][v["init"],v["episode"],v["variant"]] = (r, v, predictions[r["id"]])
    asset = {k:v.double() for k,v in torch.load(BASE/"design.pt",weights_only=True).items()}
    sequence = sorted(next(iter(blocks.values())).keys())
    starts, episodes, _ = zip(*sequence)
    init = torch.stack([core.initial(i,e) for i,e,_ in sequence]).double()
    xs = core.bank(episodes).double()
    probes = core.old.probes().double()
    beta = torch.tensor([next(iter(blocks.values()))[k][1]["beta"] for k in sequence],dtype=torch.float64)
    maxima = defaultdict(float)
    counts = defaultdict(int)
    def check(name, calc, records):
        ref = torch.as_tensor(records,dtype=calc.dtype)
        maxima[name] = max(maxima[name], float((calc-ref).abs().max()))
    arms = sorted({k[0] for k in blocks})
    for arm in arms:
        reader = torch.load(folder/f"ridge-{arm}.pt",weights_only=True)
        if arm.startswith("D_"):
            q = tuple(z.double() for z in preparation(arm,starts,episodes,split="test"))
        elif arm in ("A","E"):
            q = asset["normal_x"],asset["normal_y"]
        else:
            repeats = asset["qweight"].long() if arm=="C" else torch.ones(96,dtype=torch.long)
            q = tuple(asset[k].repeat_interleave(repeats,dim=0) for k in ("qa_x","qa_y"))
        for regime in ("pre","mixed"):
            for time, endpoint in replay(init,xs,beta,arm,regime,asset,q).items():
                rr = [blocks[arm,regime,time][k] for k in sequence]
                check("endpoint",endpoint,[r[0]["theta"] for r in rr])
                x = forward(endpoint,probes)[0]
                m = reader[f"{regime}/{time}"]
                cont = ((x-m["mu"])/m["sd"]) @ m["weights"]+m["ym"]
                check("continuous",cont,[r[2]["pred"] for r in rr])
                raw = (x-asset["reference"]) @ asset["semantic_matrix"]
                idx = torch.arange(3)[None,:]
                w = asset["language"]
                prev = torch.ones_like(raw,dtype=torch.long)
                tokens = []
                for t in range(5):
                    logits = w[t,0] + w[t,1+idx] + raw[:,:,None]*w[t,4]+w[t,5+prev]
                    if t==2:
                        odds=logits[:,:,7]-logits[:,:,6]
                        check("high_logodds",odds,[r[2]["high_logodds"] for r in rr])
                        check("high_probability",odds.sigmoid(),[r[2]["prob_high"] for r in rr])
                    prev = logits.argmax(-1)
                    tokens.append(prev)
                counts["endpoints"] += len(rr)
                counts["different_words"] += int((torch.stack(tokens,dim=-1)!=torch.tensor([r[2]["words"] for r in rr])).sum())
                for label,name in [(0,"low_sentence_nll"),(1,"high_sentence_nll")]:
                    prev = torch.ones_like(raw,dtype=torch.long)
                    nll = torch.zeros_like(raw)
                    for t in range(5):
                        logits = w[t,0]+w[t,1+idx]+raw[:,:,None]*w[t,4]+w[t,5+prev]
                        target = [idx+2,torch.full_like(idx,5),torch.full_like(idx,6+label),torch.full_like(idx,8),torch.zeros_like(idx)][t].expand_as(prev)
                        nll -= logits.log_softmax(-1).gather(-1,target[:,:,None]).squeeze(-1)
                        prev = target
                    check(name,nll,[r[2][name] for r in rr])
    assert counts["endpoints"]==1792 and counts["different_words"]==0, counts
    assert maxima["endpoint"]<1e-5 and maxima["continuous"]<.002 and maxima["high_probability"]<.0002, dict(maxima)
    output=dict(n_centers=8,n_episodes=8,arms=arms,counts=dict(counts),max_absolute_errors=dict(maxima),method="Independent scalar-loss double-precision autograd, exact integer example repetition, decoded word by word, stratified post-reveal subset.")
    (HERE/"replay.json").write_text(json.dumps(output,indent=2))
    print(json.dumps(output))


if __name__=="__main__":
    main()

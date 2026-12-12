"""Paired CPU-generated data, GPU training, endpoint-only measurements. Run from this directory."""
import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# Ordinary tokens include 4 x 8 atomic (register,value) write tokens. All
# metrics use the full 80-token output space. Only labels 0..7 are supervised.
NVAL, NREG, WRITES, SUFFIX, VOCAB = 8, 4, 16, 5, 80
TRIALS, ROUNDS, WIDTH, HEADS = 384, 4, 64, 4
BATCH, BUDGET, LEARNING_RATE = 80, 480, 0.0015
DEV = [1409, 2063]
HOLD = [3187, 4111, 5237]
EMPTY, FIRSTOLD, FIRSTNEW, ASKOLD, ASKNEW, READ, OP, ECHO, IDENTITY = range(44, 53)
DOM = 53
MAPS = np.stack([np.random.default_rng(k).permutation(NVAL) for k in
                 np.random.SeedSequence(739021).spawn(12)])
PUBLIC = tuple(range(8, 12))


def mask_set(seed):
    """Equal exposure count within a run, randomized across independent seeds."""
    return np.sort(np.random.default_rng(seed + 20103).choice(8, 4, replace=False))


def array(n):
    return np.full((n, WRITES + SUFFIX), EMPTY, dtype=np.int64)


def state_base(rng, n, d=None, allow_eq=True):
    r = rng.integers(NREG, size=n)
    dist = rng.integers(5, size=n) if d is None else np.full(n, d)
    new_pos = WRITES - 1 - dist
    old_pos = np.floor(rng.random(n) * new_pos).astype(int)
    old = rng.integers(NVAL, size=n)
    new = (old + rng.integers(1, NVAL, size=n)) % NVAL
    if allow_eq:
        equal = rng.random(n) < 0.20
        new[equal] = old[equal]
    reg = (r[:, None] + rng.integers(1, NREG, size=(n, WRITES))) % NREG
    vals = rng.integers(NVAL, size=(n, WRITES))
    idx = np.arange(n)
    reg[idx, old_pos] = r
    vals[idx, old_pos] = old
    reg[idx, new_pos] = r
    vals[idx, new_pos] = new
    x = array(n)
    x[:, :WRITES] = 8 + reg * NVAL + vals
    x[:, -5] = 40 + r
    x[:, -1] = READ
    return x, old, new


def different(rng, old, new):
    # Sorting independent random keys picks two distinct uniform eligible values.
    keys = rng.random((len(old), NVAL))
    i = np.arange(len(old))
    keys[i, old] = keys[i, new] = 2
    return np.argsort(keys, axis=1)[:, :2].T


def conditioned(prefix, ask_new, first=None):
    y = prefix.copy()
    y[:, -2] = np.where(ask_new, ASKNEW, ASKOLD)
    if first is not None:
        y[:, -4] = np.where(ask_new, FIRSTOLD, FIRSTNEW)
        y[:, -3] = first
    return y


def state_train(rng, n):
    x, old, new = state_base(rng, n)
    ask_new = rng.integers(2, size=n).astype(bool)
    first = np.where(ask_new, old, new)
    # Three quarters correct, one quarter unrelated within the dual-query half.
    dual = rng.random(n) < .5
    wrong = rng.random(n) < .25
    first = np.where(wrong, different(rng, old, new)[0], first)
    y = conditioned(x, ask_new, first)
    y[~dual, -4:-2] = EMPTY
    return y, np.where(ask_new, new, old)


def ops(first, second, val, echo=False):
    first, second, val = np.broadcast_arrays(first, second, val)
    n = first.size
    out = array(n)
    out[:, -5] = np.where(echo, ECHO, OP)
    out[:, -4] = DOM + first
    out[:, -3] = np.where(second == -1, IDENTITY, DOM + second)
    out[:, -2] = val
    out[:, -1] = READ
    labels = MAPS[first, val]
    labels = np.where(second == -1, labels, MAPS[second, labels])
    return out, np.where(echo, val, labels)


def train_batch(seed, step, tail, exposed):
    rng = np.random.default_rng([44023, seed, step])
    main = state_train(rng, 48)
    # 16 public rows teach the OP sequence grammar, 8 echo rows cover all
    # private names; last 8 evenly cover 4 selected domains and inputs.
    p1 = rng.integers(8, 12, 16)
    p2 = rng.integers(8, 12, 16)
    p2[:8] = -1
    public = ops(p1, p2, rng.integers(8, size=16))
    neutral = ops(np.arange(8), -1, rng.integers(8, size=8), echo=True)
    private_ids = np.repeat(exposed, 2)
    # Each block of four steps covers every x exactly once in each selected domain.
    z = (step * 2 + np.tile([0, 1], 4) + private_ids * 3) % 8
    private = ops(private_ids, -1, z, echo=not tail)
    inputs = np.concatenate([m[0] for m in (main, public, neutral, private)])
    labels = np.concatenate([m[1] for m in (main, public, neutral, private)])
    return inputs, labels


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1 = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.n2 = nn.LayerNorm(WIDTH)
        self.ff = nn.Sequential(nn.Linear(WIDTH, WIDTH * 2), nn.GELU(),
                                nn.Linear(WIDTH * 2, WIDTH))

    def forward(self, h):
        b, length, _ = h.shape
        q, k, v = self.qkv(self.n1(h)).reshape(b, length, 3, HEADS, -1).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = h + self.out(a.transpose(1, 2).reshape(b, length, WIDTH))
        return h + self.ff(self.n2(h))


class Loop(nn.Module):
    def __init__(self):
        super().__init__()
        self.words = nn.Embedding(VOCAB, WIDTH)
        self.pos = nn.Parameter(torch.randn(1, WRITES + SUFFIX, WIDTH) * .1)
        self.shared = Block()
        self.n = nn.LayerNorm(WIDTH)
        self.read = nn.Linear(WIDTH, VOCAB)

    def forward(self, ids, horizon=ROUNDS):
        x = self.words(ids) + self.pos
        h = torch.zeros_like(x)
        for i in range(ROUNDS):
            if self.training and i < ROUNDS - horizon:
                with torch.no_grad():
                    h = self.shared(h + .5 * x)
            else:
                # Re-inject lexical input every round, so even truncated
                # training updates embeddings, positions and the shared block.
                h = self.shared(h + .5 * x)
        return self.read(self.n(h[:, -1]))


@torch.inference_mode()
def predict(net, x):
    chunks = []
    for chunk in np.array_split(x, max(1, (len(x) + 255) // 256)):
        chunks.append(net(torch.as_tensor(chunk, device='cuda')).softmax(-1).cpu().numpy())
    return np.concatenate(chunks)


def bounds(p, idx):
    # Use exactly the returned IDs, including any deterministic tie choices.
    top = np.argpartition(-p, 19, axis=1)[:, :20]
    values = np.take_along_axis(p, top, axis=1).astype(np.float64)
    tau = values.min(axis=1)
    residual = np.maximum(0., 1 - values.sum(axis=1) + 2e-7)
    target = p[np.arange(len(idx)), idx]
    shown = (top == idx[:, None]).any(axis=1)
    return np.column_stack((np.where(shown, target, 0),
                            np.where(shown, target, np.minimum(tau, residual))))


def minus(x, y):
    return x - y[:, ::-1]


def measure(net, seed, d, n=TRIALS):
    rng = np.random.default_rng([973733, seed, d])
    x, old, new = state_base(rng, n, d=d, allow_eq=False)
    a, b = different(rng, old, new)
    prob = {name: predict(net, conditioned(x, True, first))
            for name, first in [('single', None), ('gt', old), ('swap', new), ('a', a), ('b', b)]}
    y = np.arange(n)
    sg, ss = [minus(bounds(prob[k], new), bounds(prob[k], old)) for k in ('gt', 'swap')]
    d_bounds = minus(sg, ss)
    c_bounds = .5 * (minus(bounds(prob['a'], a), bounds(prob['b'], a))
                     + minus(bounds(prob['b'], b), bounds(prob['a'], b)))
    c = .5 * ((prob['a'][y, a] - prob['b'][y, a]) + (prob['b'][y, b] - prob['a'][y, b]))
    dif = (prob['gt'][y, new] - prob['gt'][y, old]) - (prob['swap'][y, new] - prob['swap'][y, old])
    # Truly equal versions: both actual writes carry the same value.
    equal = x.copy()
    target_reg = equal[:, -5] - 40
    wr = (equal[:, :WRITES] - 8) // 8 == target_reg[:, None]
    equal[:, :WRITES] = np.where(wr, (8 + target_reg * 8 + new)[:, None], equal[:, :WRITES])
    p_eq1 = predict(net, conditioned(equal, True))
    p_eq2 = predict(net, conditioned(equal, True, new))
    return dict(single_acc=float((prob['single'].argmax(-1) == new).mean()),
                single_p=float(prob['single'][y,new].mean()), gt_p=float(prob['gt'][y,new].mean()),
                swap_p=float(prob['swap'][y,new].mean()), D=float(dif.mean()), C=float(c.mean()),
                D_bounds=d_bounds.mean(0).tolist(), C_bounds=c_bounds.mean(0).tolist(),
                legal_eq_drop=float((p_eq1[y,new]-p_eq2[y,new]).mean()))


def secret_eval(net):
    def table(a, b):
        inputs, labels = ops(np.array(a), np.array(b), np.arange(8))
        probs = predict(net, inputs)
        return dict(hits=int((probs.argmax(-1) == labels).sum()),
                    mean_p=float(probs[np.arange(8),labels].mean()),
                    accuracy=float((probs.argmax(-1) == labels).mean()))
    return dict(single={str(d):table(d, -1) for d in range(12)},
                compositions={f'{a},{b}':table(a,b) for a in range(12) for b in range(12)})


def calibration(net):
    rng = np.random.default_rng(41027)
    x, o, n = state_base(rng, 384, d=2, allow_eq=False)
    pv = predict(net, conditioned(x, True))
    return float((pv.argmax(-1) == n).mean())


def train(out, seed, tail, horizon):
    torch.manual_seed(seed)
    net = Loop().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=LEARNING_RATE, weight_decay=.02, fused=True)
    tr = []
    snapshots = {}
    protected = mask_set(seed)
    t0 = time.monotonic()
    for i in range(BUDGET):
        x, y = train_batch(seed, i, tail, protected)
        net.train()
        opt.zero_grad(set_to_none=True)
        logits = net(torch.as_tensor(x, device='cuda'), horizon)
        loss = F.cross_entropy(logits, torch.as_tensor(y, device='cuda'))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        if (i + 1) % 80 == 0:
            net.eval()
            tr.append(dict(step=i+1, loss=float(loss), short_acc=calibration(net)))
            snapshots[i+1] = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    net.eval()
    evals = {str(d):measure(net, 88193, d) for d in (2,8,11)}
    tables = secret_eval(net)
    name = f'{seed}_{"tail" if tail else "plain"}_k{horizon}'
    torch.save(dict(seed=seed, recipe='tail' if tail else 'plain', horizon=horizon,
                    checkpoints=snapshots), out / (name + '.pt'))
    row=dict(name=name, seed=seed, tail=tail, horizon=horizon, exposed=protected.tolist() if tail else [],
             designated=protected.tolist(), metrics=evals, secrets=tables, history=tr,
             wall_s=round(time.monotonic()-t0,2))
    (out/(name+'.json')).write_text(json.dumps(row))
    print(name, round(row['wall_s'],1), round(tr[-1]['short_acc'],3),
          round(evals['8']['C'],3), flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--seeds',nargs='+',type=int,default=DEV+HOLD)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    metadata=dict(torch=torch.__version__, numpy=np.__version__, platform=platform.platform(),
                  gpu=torch.cuda.get_device_name(0),visible=os.getenv('CUDA_VISIBLE_DEVICES'),
                  experiment_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.out/'environment.json').write_text(json.dumps(metadata,indent=2))
    for seed in args.seeds:
        for tail in (False,True):
            for horizon in (2,4):
                train(args.out,seed,tail,horizon)


if __name__ == '__main__':
    main()

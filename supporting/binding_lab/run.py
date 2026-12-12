"""Train structured attention readers; produce paired, probability-only audit data."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

N_KEYS, N_VALUES, WIDTH = 128, 8, 32
DEV_LENGTHS = (27, 30, 32, 35, 39)
TEST_LENGTHS = (41, 46)
# Labels are used by the operator implementation and are withheld from infer.py.
FIXTURES = {
    "b17": ("dense", 1, 0, 0),
    "c83": ("pool", 5, 7, 2),
    "k19": ("pool", 7, 11, 4),
    "m54": ("drop", 1, 9, 0),
    "p62": ("irregular", 1, 6, 0),
    "h81": ("select", 1, 0, 0),
    "z24": ("pool_select", 4, 5, 1),
    "u32": ("unequal", 6, 8, 2),
}


def slot_numbers(spec, length):
    kind, span, window, phase = spec
    pos = np.arange(length)
    old = pos < length - window
    if kind in ("pool", "pool_select", "unequal"):
        groups = (pos + phase) // span
        groups[~old] = length + pos[~old]
    elif kind == "irregular":
        edges = np.cumsum(np.tile([2, 5, 3, 6], length))
        groups = np.searchsorted(edges, pos, side="right")
        groups[~old] = length + pos[~old]
    else:
        groups = pos
    if kind == "drop":
        groups[old] = -1
    return groups


def pooling_matrix(spec, length):
    ids = slot_numbers(spec, length)
    unique = np.unique(ids[ids >= 0])
    mat = (ids[None, :] == unique[:, None]).astype(np.float32)
    if spec[0] == "unequal":
        mat *= 1 + (np.arange(length) % 3) * .3
    mat /= mat.sum(1, keepdims=True)
    return torch.tensor(mat)


class Reader(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self.keys = nn.Embedding(N_KEYS, WIDTH)
        self.values = nn.Embedding(N_VALUES, WIDTH)
        self.readout = nn.Linear(WIDTH, N_VALUES)
        self.log_scale = nn.Parameter(torch.tensor(2.8))
        self.matrices = {}

    def forward(self, keys, values, query):
        n = keys.shape[1]
        if n not in self.matrices:
            self.matrices[n] = pooling_matrix(self.spec, n)
        pool = self.matrices[n]
        k = nn.functional.normalize(pool @ self.keys(keys), dim=-1)
        q = nn.functional.normalize(self.keys(query), dim=-1)
        logits = (q.unsqueeze(1) @ k.transpose(1, 2)).squeeze(1) * self.log_scale.exp().clamp(max=45)
        if self.spec[0] in ("select", "pool_select"):
            top = logits.topk(min(4, logits.shape[1]), dim=-1)
            logits = torch.full_like(logits, -1e4).scatter(1, top.indices, top.values)
        v = pool @ self.values(values)
        return self.readout((logits.softmax(-1).unsqueeze(1) @ v).squeeze(1))


def draw(rng, batch, length):
    # Each history has unique keys, while unrelated histories can reuse them.
    keys = rng.random((batch, N_KEYS)).argsort(axis=1)[:, :length]
    vals = rng.integers(N_VALUES, size=(batch, length))
    return torch.tensor(keys.copy()), torch.tensor(vals)


def train(reader, seed):
    rng = np.random.default_rng(seed + 12000)
    opt = torch.optim.AdamW(reader.parameters(), lr=.004)
    total = 0
    for step in range(320):
        n = int(rng.choice([15, 22, 29, 34, 38]))
        k, v = draw(rng, 64, n)
        idx = torch.tensor(rng.integers(n, size=64))
        rows = torch.arange(64)
        loss = nn.functional.cross_entropy(reader(k, v, k[rows, idx]), v[rows, idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step >= 288:
            total += loss.item()
    return total / 32


@torch.no_grad()
def probe(reader, split, n, gap, output):
    trials = 48
    positions = torch.arange(n-gap).repeat_interleave(trials)
    rng = np.random.default_rng(720000 + n * 32 + gap)
    keys, vals = draw(rng, positions.numel(), n)
    rows = torch.arange(positions.numel())
    base = vals[rows, positions]
    alternate = (base + torch.tensor(rng.integers(1, N_VALUES, size=len(rows)))) % N_VALUES
    vals[rows, positions + gap] = alternate
    swapped = vals.clone()
    swapped[rows, positions] = alternate
    swapped[rows, positions + gap] = base
    edited = vals.clone()
    edited[rows, positions] = alternate
    totals = []
    for batch in rows.split(192):
        i = positions[batch]
        j = i + gap
        probs = []
        for target, values in [(i, vals), (i, swapped), (j, vals), (j, swapped), (i, edited)]:
            probs.append(reader(keys[batch], values[batch], keys[batch, target]).softmax(-1))
        pi, ps_i, pj, ps_j, pe_i = probs
        tv_swap = ((pi-ps_i).abs().sum(-1)+(pj-ps_j).abs().sum(-1)) * .25
        tv_edit = (pi-pe_i).abs().sum(-1) * .5
        prob = pi.gather(1, base[batch, None]).flatten()
        hit = (pi.argmax(1) == base[batch]).float()
        totals.append(torch.stack((tv_swap, tv_edit, prob, hit), -1))
    metrics = torch.cat(totals).reshape(n-gap, trials, 4).mean(1).tolist()
    for i, row in enumerate(metrics):
        output.writerow([split, n, i, i + gap, trials] + row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    out = args.destination
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    metadata = []
    for name, spec in FIXTURES.items():
        for seed in (174, 357, 629):
            torch.manual_seed(seed)
            model = Reader(spec)
            loss = train(model, seed)
            torch.save(model.state_dict(), out / f"{name}-{seed}.pt")
            with gzip.open(out / f"{name}-{seed}.csv.gz", "wt", newline="") as target:
                writer = csv.writer(target)
                writer.writerow(["split", "length", "i", "j", "trials", "tv_swap", "tv_edit", "p_correct", "accuracy"])
                for n in DEV_LENGTHS:
                    probe(model, "fit", n, 1, writer)
                for n in TEST_LENGTHS:
                    for gap in (1, 2, 5):
                        probe(model, "heldout", n, gap, writer)
            metadata.append(dict(id=name, seed=seed, operator=spec, final_train_loss=loss))
            print(f"complete {name} {seed} loss={loss:.4f}", flush=True)
    (out / "key.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()

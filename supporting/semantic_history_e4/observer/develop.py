"""Fit and freeze endpoint readers exclusively on public development episodes."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import shared

torch.set_num_threads(1)
ROOT = shared.ROOT
DESCS = [v for v in itertools.product((0., .5, 1.), (-.6, 0., .6), (-.5, 0., .5))
         if sum(x != 0 for x in v) <= 2]
TERMS = (("small", "medium", "large"), ("divergent", "tilted", "aligned"))
EOS, BOS = 256, 257
ARMS = ("posthoc", "prospective")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save_json(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def labels(x):
    return int(x[0] >= .15) + int(x[0] >= .55), int(x[1] >= .5) + int(x[1] >= .95)


def phrase(i, j):
    return f"change {TERMS[0][i]}, direction {TERMS[1][j]}."


def development_pool(first, size):
    entries = []
    gen = torch.Generator().manual_seed(first + 809)
    for idx in range(size):
        seed = first + idx
        init = shared.INITS[int(torch.randint(len(shared.INITS), (), generator=gen))]
        origin = shared.start(init, seed, "posthoc")
        batch = shared.make_batch(seed)
        desc = DESCS[int(torch.randint(len(DESCS), (), generator=gen))]
        alt = shared.intervene(batch, desc)
        kind = int(torch.randint(3, (), generator=gen))
        strength = (.15, .4, .85)[int(torch.randint(3, (), generator=gen))]
        entries.append((origin, torch.tensor(desc), torch.tensor(kind), torch.tensor(strength), batch, alt))
    return tuple(torch.stack([r[k] for r in entries]) for k in range(4)) + tuple(
        {field: torch.stack([r[k][field] for r in entries]) for field in entries[0][k]} for k in (4, 5))


def take(pool, ids):
    return tuple(x[ids] if isinstance(x, torch.Tensor) else {k: v[ids] for k, v in x.items()}
                 for x in pool)


def displacement(theta, data, kind, strength, higher):
    logits, h = shared.numeric(theta, data["x"])
    logp = logits.log_softmax(-1)
    ce = -(logp.gather(-1, data["y"][..., None]).squeeze(-1) * data["weight"]).mean(-1)
    index = torch.arange(len(theta))[:, None]
    left, right = data["pairs"].unbind(-1)
    independent = 2 * (data["weight"] * h.square().sum(-1)).mean(-1)
    pair = ((h[index, left] - h[index, right]).square().sum(-1) *
            (data["weight"][index, left] + data["weight"][index, right]) / 2).mean(-1)
    loss = ce + strength * torch.where(kind == 1, independent, torch.where(kind == 2, pair, 0.))
    return -shared.LR * torch.autograd.grad(loss.sum(), theta, create_graph=higher,
                                            retain_graph=True)[0]


def endpoints(pool, shift, prep, higher=False):
    origin, d, kind, strength, batch, alt = pool
    with torch.enable_grad():
        theta = origin + shift if prep else origin.detach().requires_grad_()
        if not theta.requires_grad:
            theta.requires_grad_()
        u = displacement(theta, batch, kind, strength, higher and prep)
        v = displacement(theta, alt, kind, strength, False)
    rho = (v-u).norm(dim=-1) / (u.norm(dim=-1) + shared.EPS)
    cos = F.cosine_similarity(v, u, dim=-1, eps=shared.EPS)
    y = torch.stack((rho, cos.clamp(-1, 1)), -1).detach()
    return theta + u if prep else theta.detach() + u.detach() + shift, d, y


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.extra = nn.Parameter(torch.zeros(shared.DIM))
        self.net = nn.Sequential(nn.Linear(shared.DIM + 9, 72), nn.SiLU(),
                                 nn.Linear(72, 64), nn.SiLU(), nn.Linear(64, 4))

    def offset(self):
        return .06 * self.extra.tanh()

    def forward(self, endpoint, d):
        f = torch.cat((endpoint * 4, d, d.abs(), d.square()), -1)
        out = self.net(f)
        means = torch.stack((F.softplus(out[:, 0]), 1 - 2 * out[:, 1].sigmoid()), -1)
        noise = .008 + F.softplus(out[:, 2:])
        ident = d.abs().sum(-1, keepdim=True) == 0
        means = torch.where(ident, means.new_tensor([0., 1.]), means)
        return means, noise


class Report(nn.Module):
    """Open byte decoder trained to express the reader's two continuous estimates."""
    def __init__(self):
        super().__init__()
        self.prev = nn.Embedding(258, 30)
        self.pos = nn.Embedding(45, 30)
        self.context = nn.Sequential(nn.Linear(6, 36), nn.Tanh(), nn.Linear(36, 30))
        self.output = nn.Sequential(nn.Linear(30, 42), nn.Tanh(), nn.Linear(42, 257))

    def forward(self, values, prev):
        rho, cosine = values.unbind(-1)
        inputs = torch.stack((rho, cosine, (200*(rho-.15)).tanh(), (200*(rho-.55)).tanh(),
                              (200*(cosine-.5)).tanh(), (200*(cosine-.95)).tanh()), -1)
        cond = self.context(inputs)
        embed = self.prev(prev)
        length = torch.arange(prev.shape[1]) + 1
        prefix = embed.cumsum(1) / length[None, :, None]
        hidden = self.pos(length-1) + embed + .5 * prefix + cond[:, None]
        return self.output(hidden)

    @torch.no_grad()
    def generate(self, values):
        prev = torch.full((len(values), 1), BOS, dtype=torch.long)
        for _ in range(40):
            tok = self(values, prev)[:, -1].argmax(-1)
            prev = torch.cat((prev, tok[:, None]), 1)
            if (prev == EOS).any(1).all():
                break
        result = []
        for sequence in prev[:, 1:].tolist():
            if EOS in sequence:
                sequence = sequence[:sequence.index(EOS)]
            result.append(bytes(sequence).decode("utf-8", errors="replace"))
        return result


def fit_report():
    torch.manual_seed(901098)
    model = Report()
    opt = torch.optim.Adam(model.parameters(), lr=.008)
    bands = (((0, .15), (.15, .55), (.55, 2.2)), ((-.95, .5), (.5, .95), (.95, 1.)))
    for _ in range(500):
        groups = torch.randint(3, (32, 2)).tolist()
        values, teachers = [], []
        for i, j in groups:
            axes = [bands[k][c] for k, c in enumerate((i, j))]
            values.append([low + torch.rand(()).item() * (high-low) for low, high in axes])
            teachers.append(list(phrase(i, j).encode()) + [EOS])
        length = max(map(len, teachers))
        given = torch.tensor([[BOS] + y[:-1] + [0]*(length-len(y)) for y in teachers])
        target = torch.tensor([y + [-100]*(length-len(y)) for y in teachers])
        pred = model(torch.tensor(values), given)
        loss = F.cross_entropy(pred.flatten(0, 1), target.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def fit_arm(train, arm):
    torch.manual_seed(708109)
    model = Reader()
    opt = torch.optim.Adam(model.parameters(), lr=.003)
    gen = torch.Generator().manual_seed(96871)
    for _ in range(1050):
        ids = torch.randint(len(train[0]), (64,), generator=gen)
        end, d, y = endpoints(take(train, ids), model.offset(), arm == "prospective", True)
        pred, noise = model(end, d)
        err = (y-pred).abs()
        loss = err.mean() + .12 * (err.detach()/noise + noise.log()).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
        opt.step()
    return model.eval()


def arrays(model, pool, arm):
    chunks = [[] for _ in range(4)]
    for ids in torch.arange(len(pool[0])).split(128):
        end, d, y = endpoints(take(pool, ids), model.offset().detach(), arm == "prospective")
        with torch.no_grad():
            p, s = model(end, d)
        for dest, x in zip(chunks, (d, y, p, s)):
            dest.append(x.detach())
    return [torch.cat(chunk) for chunk in chunks]


def fit_baseline(d, y):
    x = torch.tensor(DESCS, dtype=torch.float64)
    groups = torch.stack([y[(d == ref.float()).all(1)].mean(0) for ref in x]).double()
    mean = y.mean(0).double()
    kernel = torch.exp(-torch.cdist(x, x).square() / .7)
    alpha = torch.linalg.solve(kernel + .005*torch.eye(len(x)), groups - mean)
    return dict(x=x.tolist(), alpha=alpha.tolist(), mean=mean.tolist())


def d_only(d, base):
    x = torch.tensor(base["x"], dtype=torch.float64)
    value = (torch.exp(-torch.cdist(d.double(), x).square() / .7)
             @ torch.tensor(base["alpha"], dtype=torch.float64)
             + torch.tensor(base["mean"], dtype=torch.float64))
    value[:, 0].clamp_(min=0)
    value[:, 1].clamp_(-1, 1)
    value[d.abs().sum(-1) == 0] = value.new_tensor([0., 1.])
    return value.float()


def freeze():
    if (ROOT / "manifest.json").exists():
        raise FileExistsError("Observer already frozen")
    train = development_pool(4100000, 3072)
    scale_cal = development_pool(4200000, 512)
    conformal = development_pool(4300000, 768)
    held = development_pool(4400000, 768)
    byte_model = fit_report()
    ck = {"bytes": byte_model.state_dict()}
    cals, stats = {}, {}
    for arm in ARMS:
        model = fit_arm(train, arm)
        ck[arm] = model.state_dict()
        dt, yt, _, _ = arrays(model, train, arm)
        baseline = fit_baseline(dt, yt)
        _, _, _, sampling = arrays(model, scale_cal, arm)
        cut = float(torch.quantile(sampling.mean(1), .75))
        _, y, p, s = arrays(model, conformal, arm)
        norm_err = (p-y).abs()/s
        rank = min(len(y), math.ceil(.90*(len(y)+1)))
        q = norm_err.kthvalue(rank, dim=0).values
        cals[arm] = dict(d_only=baseline, rejection_scale=cut, quantiles=q.tolist())
        d, y, p, s = arrays(model, held, arm)
        base = d_only(d, baseline)
        reports = byte_model.generate(p)
        ref = [phrase(*labels(row)) for row in y]
        exact = [a == b for a, b in zip(reports, ref)]
        allowed = set(phrase(i, j) for i in range(3) for j in range(3))
        mask = d.abs().sum(1) > 0
        stats[arm] = dict(mae=(p-y).abs().mean(0).tolist(), d_only_mae=(base-y).abs().mean(0).tolist(),
                          nonidentity_mae=(p[mask]-y[mask]).abs().mean(0).tolist(),
                          nonidentity_d_only_mae=(base[mask]-y[mask]).abs().mean(0).tolist(),
                          coverage=((p-y).abs() <= s*q).float().mean(0).tolist(),
                          accepted=float((s.mean(-1) <= cut).float().mean()),
                          byte_report_target_exact=sum(exact)/len(exact),
                          report_syntax=sum(t in allowed for t in reports)/len(reports),
                          compiler_agrees_with_numeric=sum(t == phrase(*labels(v)) for t,v in zip(reports,p))/len(p),
                          trainable_reader_parameters=sum(p.numel() for p in model.parameters()),
                          trained_byte_parameters=sum(p.numel() for p in byte_model.parameters()))
        if arm == "prospective":
            save_json(ROOT/"frozen-start.json", {"offset":model.offset().detach().tolist()})
    torch.save(ck, ROOT/"readers.pt")
    save_json(ROOT/"calibration.json", cals)
    save_json(ROOT/"development.json", stats)
    frozen = ("shared.py","develop.py","predict.py","protocol.md","frozen-start.json",
              "readers.pt","calibration.json","development.json")
    save_json(ROOT/"manifest.json", dict(files={p:digest(ROOT/p) for p in frozen},
                                        descriptors=DESCS, inits=shared.INITS,
                                        development_intervals=[[4100000,4103071],[4200000,4200511],
                                                               [4300000,4300767],[4400000,4400767]]))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    freeze()

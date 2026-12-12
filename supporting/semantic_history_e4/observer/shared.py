"""Public E4 numeric interface, training operator, input domain and response definitions."""
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
INITS = (701, 709, 719, 727, 733)
DIM = 32
LR = 0.35
EPS = 1e-8


def numeric(theta, x):
    """Single or batched packed two-class MLP. Returns two logits and four hidden coordinates."""
    weights = theta[..., :24].reshape(*theta.shape[:-1], 4, 6)
    h = (x @ weights.transpose(-1, -2) + theta[..., None, 24:28]).tanh()
    margin = (h * theta[..., None, 28:32]).sum(-1)
    return torch.stack((-margin / 2, margin / 2), -1), h


def make_batch(seed):
    g = torch.Generator().manual_seed(int(seed))
    y = torch.arange(16) % 2
    centers = torch.randn(16, 6, generator=g) * .7
    centers[:, 0] += (y * 2 - 1) * 1.5
    centers[:, 1] = .15 * centers[:, 1]
    x = centers[:, None, :] + .25 * torch.randn(16, 2, 6, generator=g)
    x[:, :, 1] += torch.tensor([-1.4, 1.4])
    return dict(x=x.flatten(0, 1), y=y.repeat_interleave(2),
                pairs=torch.arange(32).reshape(16, 2), weight=torch.ones(32))


def intervene(batch, descriptor):
    """Partner rewiring by matched same-class pair blocks, reweighting and nuisance rescaling."""
    swap, weight, scale = map(float, descriptor)
    if not (0 <= swap <= 1 and -.8 <= weight <= .8 and -.75 <= scale <= .75):
        raise ValueError("Descriptor out of public domain")
    pairs = batch["pairs"].clone()
    # Within each block swap partners only between pairs of the same class.
    for a, b in ((0, 2), (1, 3), (4, 6), (5, 7), (8, 10), (9, 11), (12, 14), (13, 15))[:round(swap * 8)]:
        pairs[[a, b], 1] = pairs[[b, a], 1]
    x = batch["x"].clone()
    x[:, 1] *= 1 + scale
    return dict(x=x, y=batch["y"], pairs=pairs, weight=batch["weight"] * (1 + weight * (2 * batch["y"] - 1)))


def center(init):
    if int(init) not in INITS:
        raise ValueError("Unknown model initialization")
    theta = .28 * torch.randn(DIM, generator=torch.Generator().manual_seed(809))
    theta += .08 * torch.randn(DIM, generator=torch.Generator().manual_seed(int(init)))
    theta[:24].reshape(4, 6)[:, 0] += torch.tensor([.95, -.75, .45, -.55])
    theta[28:32] += torch.tensor([1., -.9, .7, -.75])
    return theta


def start(init, episode, arm, calibration=None):
    """Evaluator-only initial state. The report reader does not receive init, episode or start."""
    if arm not in ("prospective", "posthoc"):
        raise ValueError(arm)
    g = torch.Generator().manual_seed((int(episode) * 131 + int(init) * 8191) % (2**63 - 1))
    theta = center(init) + .04 * torch.randn(DIM, generator=g)
    if arm == "prospective":
        if calibration is None:
            calibration = json.loads((ROOT / "frozen-start.json").read_text())
        theta = theta + torch.as_tensor(calibration["offset"], dtype=theta.dtype)
    return theta


def step(theta, batch, loss_fn):
    """Factual or intervened displacement, using the same loss_fn(theta, batch) in both."""
    with torch.enable_grad():
        state = theta.detach().requires_grad_()
        gradient, = torch.autograd.grad(loss_fn(state, batch), state)
    return -LR * gradient.detach()


def effects(u, alt_u):
    denom = u.norm().clamp_min(EPS)
    rho = (alt_u-u).norm() / (u.norm() + EPS)
    cosine = torch.dot(u, alt_u) / (denom * alt_u.norm().clamp_min(EPS))
    return [rho.item(), cosine.clamp(-1, 1).item()]

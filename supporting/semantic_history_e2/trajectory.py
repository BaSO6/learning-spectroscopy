"""Numeric AB/BA training trajectories with a common fixed-learning-rate SGD suffix."""
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from semantic_history_e1 import core


LENGTHS = (0, 1, 2, 4, 8, 16, 32, 64)
SUFFIX_LR = 0.08
SUFFIX_PENALTY = 0.1


def suffix_batch(seed, step):
    """Fresh ordinary numeric batch, indexed by episode and one-based suffix step."""
    if not 1 <= step <= max(LENGTHS):
        raise ValueError("Suffix step must be between 1 and 64")
    return core.episode(1_000_000_000 + 128 * int(seed) + step)


def suffix_step(model, params, data, differentiable=False):
    """Fixed-LR SGD on CE plus a separable squared hidden-norm penalty, without momentum."""
    with torch.enable_grad():
        active = {k: v if v.requires_grad else v.detach().requires_grad_()
                  for k, v in params.items()}
        logits, h, y = core._numeric(model, active, data, "train")
        loss = F.cross_entropy(logits, y) + SUFFIX_PENALTY * h.square().sum(-1).mean()
        grads = torch.autograd.grad(loss, tuple(active.values()), create_graph=differentiable,
                                    allow_unused=True)
        updated = {k: v if g is None else v - SUFFIX_LR * g
                   for (k, v), g in zip(active.items(), grads)}
        return updated if differentiable else {k: v.detach() for k, v in updated.items()}


def trace(model, start, seed, first_coupled, lengths, differentiable=False, null=False,
          second_coupled=None):
    """By default, False selects AB and True BA. An explicit second flag allows all four pairs.

    A and B both operate on the exact same input/label tensors and use E1's
    norm-matched parameter update. Every later step uses its own batch and an
    unnormalized gradient. Requested suffix lengths are prefixes of one trajectory.
    Length zero follows both events. Null always selects the same AB trajectory.
    """
    requested = set(lengths)
    if not requested or any(type(n) is not int or not 0 <= n <= max(LENGTHS) for n in requested):
        raise ValueError("Expected one or more integer suffix lengths from 0 through 64")
    data = core.episode(seed)
    first = bool(first_coupled)
    second = not first if second_coupled is None else bool(second_coupled)
    if null:
        first, second = False, True
    state = core.adapt(model, start, data, first, differentiable)
    state = core.adapt(model, state, data, second, differentiable)
    states = {0: state} if 0 in requested else {}
    for step in range(1, max(requested) + 1):
        state = suffix_step(model, state, suffix_batch(seed, step), differentiable)
        if step in requested:
            states[step] = state
    return states

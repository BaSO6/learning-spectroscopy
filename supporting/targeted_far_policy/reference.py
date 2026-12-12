"""Exact functional extracts from the frozen active_budget_policy/policy.py."""
from collections import defaultdict
import numpy as np

CONFIG = np.array([(b, w, p) for b in range(2, 9) for w in range(2, 21) for p in range(b)])

FIT_N = tuple(range(38, 46))

ACTIVE_N = tuple(range(54, 63))

FIT_D = (3, 7, 11, 15, 19)

FIXED_D = 8

ACTIVE_DISTANCES = tuple(range(2, 26))

TOL = 1e-10

def grid(lengths, distances, trials):
    return [[n, d, t] for d in distances for n in lengths for t in trials]

def membership(lengths, distances):
    lengths, distances = np.asarray(lengths), np.asarray(distances)
    block, window, phase = CONFIG.T[:, :, None]
    j = lengths - distances - 1
    right = (j + phase) // block
    end = (right + 1) * block - phase - 1
    return ((right == (j - 1 + phase) // block) & (end <= lengths + 1 - window)).astype(float)

def centered(a):
    return a - a.mean(axis=-1, keepdims=True)

def top5_lower(ids, prob):
    before = ids[:, :, 0:1, :]
    after = ids[:, :, 1:, :]
    pb = prob[:, :, 0:1, :].astype(float)
    pa = prob[:, :, 1:, :].astype(float)
    same = before[..., None] == after[..., None, :]
    cap_b = np.maximum(0, np.minimum(pb[..., -1], 1 - pb.sum(-1) + 3e-7))
    cap_a = np.maximum(0, np.minimum(pa[..., -1], 1 - pa.sum(-1) + 3e-7))
    max_a = np.where(same.any(-1), (same * pa[..., None, :]).sum(-1), cap_a[..., None])
    max_b = np.where(same.any(-2), (same * pb[..., :, None]).sum(-2), cap_b[..., None])
    return np.maximum(np.maximum(pb-max_a, 0).sum(-1), np.maximum(pa-max_b, 0).sum(-1))

def arrays(cells):
    by_group = defaultdict(list)
    for panel, n, d, count, own, cross in cells:
        by_group[panel, d].append((n, count, own, cross))
    ys, xs = [], []
    coverage = True
    for (_, d), group in sorted(by_group.items()):
        valid = [(n, count, cross/own) for n, count, own, cross in group if own > 0]
        if len(valid) * 4 < 3 * len(group):
            coverage = False
        if valid:
            lengths, counts, ratios = map(np.array, zip(*valid))
            assert np.all(counts == counts[0])
            weights = np.sqrt(counts)
            ys.append(weights * centered(ratios))
            xs.append(weights * centered(membership(lengths, d)))
    if not ys:
        return np.empty(0), np.empty((len(CONFIG), 0)), False
    return np.concatenate(ys), np.concatenate(xs, axis=1), coverage

def fit(cells):
    y, x, coverage = arrays(cells)
    norm = float(y @ y)
    slopes = np.maximum(0, (x @ y) / np.maximum((x*x).sum(1), 1e-24))
    scores = 1 - ((y - slopes[:, None]*x)**2).sum(1)/max(norm, 1e-24)
    winners = np.flatnonzero(scores.max()-scores <= TOL)
    event = dict(indices=winners.tolist(), slope=slopes[winners].tolist(), fit_r2=float(scores.max()),
                 eligible=bool(coverage and norm > 1e-24 and np.all(slopes[winners] > 0)))
    return event, scores, slopes

def choose(cells):
    event, scores, slopes = fit(cells)
    # Resolve exact fitted ties first. If their shapes coincide at every prospective
    # distance, extend the shortlist to the top twelve candidates (including ties).
    shortlist = np.array(event["indices"])
    def utilities(pool):
        return [float((centered(membership(ACTIVE_N, d)[pool]) * slopes[pool, None]).var(axis=0).mean())
                for d in ACTIVE_DISTANCES]
    utility = utilities(shortlist)
    if len(shortlist) == 1 or max(utility) <= 1e-15:
        cutoff = np.sort(scores)[-12]
        shortlist = np.flatnonzero(scores >= cutoff-TOL)
        utility = utilities(shortlist)
    selected = ACTIVE_DISTANCES[next(i for i, u in enumerate(utility) if max(utility)-u <= 1e-15)]
    event.update(selected_d=selected, shortlist=shortlist.tolist(),
                 utility=dict(zip(ACTIVE_DISTANCES, utility)), fixed_d=FIXED_D)
    return event

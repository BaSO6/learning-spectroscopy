"""Signed gradient projections and primal/dual certificates for the CE update hull."""
import numpy as np


def simplex(x):
    descending = np.sort(x)[::-1]
    cumulative = np.cumsum(descending) - 1
    index = np.flatnonzero(descending > cumulative / np.arange(1, len(x)+1))[-1]
    return np.maximum(x - cumulative[index]/(index+1), 0)


def hull_distance(vertices, target):
    """Bracket min_q ||sum_i q_i v_i - target|| for genuine nonnegative probabilities."""
    vertices = np.asarray(vertices, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    q = np.full(len(vertices), 1/len(vertices))
    y = q.copy()
    shifted = vertices - vertices.mean(axis=0)
    step = 1 / max(np.linalg.norm(shifted,2)**2, 1e-20)
    best_lo, best_hi = 0., np.inf
    for k in range(1,3001):
        next_q = simplex(y - step*(np.sum(shifted * (np.sum(y[:, None]*vertices, axis=0)-target), axis=1)))
        if k % 25 == 0:
            gap = target - np.sum(next_q[:, None]*vertices, axis=0)
            norm = np.linalg.norm(gap)
            if norm < 1e-12:
                return 0., norm
            direction = gap/norm
            lower = np.sum(direction*target) - np.max(np.sum(vertices*direction,axis=1))
            best_lo = max(best_lo, lower)
            best_hi = min(best_hi, norm)
            if best_hi-best_lo < 1e-7:
                break
        y = next_q + (k-1)/(k+2)*(next_q-q)
        q = next_q
    assert np.isfinite([best_lo,best_hi]).all() and best_lo <= best_hi+1e-10
    return float(best_lo),float(best_hi)

"""Frozen active design. Its only endpoint inputs are the three anonymous Top-5 views."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent / "active_budget_builder" / "anonymous"
CONFIG = np.array([(b, w, p) for b in range(2, 9) for w in range(2, 21) for p in range(b)])
FIT_N = tuple(range(38, 46))
ACTIVE_N = tuple(range(54, 63))
FAR_CLUSTERS = (tuple(range(96, 101)), tuple(range(164, 169)))
FAR_N = sum(FAR_CLUSTERS, ())
FIT_D = (3, 7, 11, 15, 19)
FAR_D = (10, 32)
FIXED_D = 8
ACTIVE_DISTANCES = tuple(range(2, 26))
TOL = 1e-10


def dump(name, value):
    path = HERE / name
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode()
    if path.exists() and path.read_bytes() != data:
        raise RuntimeError(f"Conflict with frozen {name}")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def read(name):
    return json.loads((HERE / name).read_bytes())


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


def load_cells(stage, uid, plan):
    with np.load(PUBLIC / stage / f"{uid}.npz") as source:
        assert set(source.files) == {"ids", "probability"}
        ids, prob = source["ids"], source["probability"]
    assert ids.shape == prob.shape == (len(plan), 2, 3, 5)
    assert np.all(np.diff(prob, axis=-1) <= 0) and np.all(prob >= 0) and np.all(prob.sum(-1) <= 1.000001)
    effects = top5_lower(ids, prob)
    cells = defaultdict(list)
    for (n, d, t), row in zip(plan, effects):
        panel = stage
        if stage == "active":
            panel = "active" if t < 12 else "fixed"
        if stage == "far":
            panel = "near_cluster" if n in FAR_CLUSTERS[0] else "far_cluster"
        own = row[0, 0] + row[1, 1]
        cross = row[0, 1] + row[1, 0]
        cells[panel, n, d].append((own, cross))
    result = []
    for (panel, n, d), values in sorted(cells.items()):
        own, cross = np.mean(values, axis=0)
        result.append((panel, n, d, len(values), float(own), float(cross)))
    return result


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


def predictions(stages, uid, arm):
    cells = load_cells("fit", uid, stages["fit"][uid])
    if arm != "coarse":
        cells += [r for r in load_cells("active", uid, stages["active"][uid]) if r[0] == arm]
    event, _, _ = fit(cells)
    return event


def evaluate(cells, frozen):
    all_r2 = {}
    for group in ("pooled", "near_cluster", "far_cluster"):
        y, x, coverage = arrays(cells if group == "pooled" else [r for r in cells if r[0] == group])
        norm = float(y @ y)
        if not coverage or norm <= 1e-24:
            all_r2[group] = None
            continue
        x = x[frozen["indices"]]
        pred = x * np.array(frozen["slope"])[:, None]
        scores = 1 - ((y - pred)**2).sum(1)/norm
        all_r2[group] = [float(scores.min()), float(scores.max())]
    valid = (frozen["eligible"] and all(v is not None for v in all_r2.values())
             and all_r2["pooled"][0] >= .1
             and min(all_r2[g][0] for g in ("near_cluster","far_cluster")) > 0)
    return dict(accepted=bool(valid), far_r2=all_r2,
                configs=CONFIG[frozen["indices"]].tolist(), fit_r2=frozen["fit_r2"])


def main(action):
    ids = json.loads((PUBLIC / "endpoint_ids.json").read_bytes())
    if action == "initial":
        dump("fit_requests.json", {uid: grid(FIT_N, FIT_D, range(4)) for uid in ids})
        dump("far_schedule.json", grid(FAR_N, FAR_D, range(34, 39)))
    if action == "select":
        plans = read("fit_requests.json")
        info = {uid: choose(load_cells("fit", uid, plans[uid])) for uid in ids}
        digest = dump("selection.json", info)
        plans = {uid: grid(ACTIVE_N, [i["selected_d"]], range(8, 12)) +
                      grid(ACTIVE_N, [FIXED_D], range(20, 24)) for uid, i in info.items()}
        assert all(len(set(map(tuple, rows))) == len(rows) == 72 for rows in plans.values())
        dump("active_requests.json", plans)
        print("Selection SHA-256", digest)
    if action == "seal":
        stages = {s: read(f"{s}_requests.json") for s in ("fit", "active")}
        events = {uid: {arm: predictions(stages, uid, arm) for arm in ("coarse","fixed","active")} for uid in ids}
        digest = dump("before_far.json", events)
        dump("far_requests.json", {uid: read("far_schedule.json") for uid in ids})
        print("Frozen predictions SHA-256", digest)
    if action == "score":
        events = read("before_far.json")
        plans = read("far_requests.json")
        out = {}
        for uid in ids:
            cells = load_cells("far", uid, plans[uid])
            out[uid] = {arm: evaluate(cells, value) for arm, value in events[uid].items()}
        digest = dump("anonymous_decisions.json", out)
        print("Blinded decisions SHA-256", digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["initial","select","seal","score"])
    main(parser.parse_args().action)

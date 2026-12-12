"""Post-reveal comparison. Reads sealed predictions and receipts, never queries models."""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import policy


HERE = Path(__file__).resolve().parent
BUILDER = HERE.parent / "active_budget_builder"


def load(path):
    return json.loads(path.read_bytes())


def signal_classes(groups):
    """Partition candidate masks by identical centered far predictions up to positive scale."""
    columns = []
    for lengths, distance in groups:
        hits = policy.membership(lengths, distance).astype(np.int64)
        columns.append(len(lengths) * hits - hits.sum(axis=1, keepdims=True))
    masks = np.concatenate(columns, axis=1)
    divisors = np.maximum(1, np.gcd.reduce(np.abs(masks), axis=1))
    classes = defaultdict(list)
    for config, mask in zip(policy.CONFIG, masks // divisors[:, None]):
        classes[tuple(mask)].append(config.tolist())
    return list(classes.values())


def compare():
    stages = ("fit", "active", "far")
    public = BUILDER / "anonymous"
    names = load(public / "endpoint_ids.json")
    requests = {s: load(HERE / f"{s}_requests.json") for s in stages}
    decisions = load(HERE / "anonymous_decisions.json")
    choices = load(HERE / "selection.json")
    truth = {row["endpoint"]: row for row in load(BUILDER / "sealed_manifest.json")["truth"]}
    assert set(names) == set(truth) == set(decisions) == set(choices)
    calls = Counter()
    for stage in stages:
        receipt = load(public / stage / "receipt.json")
        assert requests[stage] == load(public / stage / "requests.json")
        for name in names:
            plan = requests[stage][name]
            assert len(plan) == len(set(map(tuple, plan)))
            assert 6 * len(plan) == receipt["calls_per_endpoint"]
            calls[name] += 6 * len(plan)
    assert set(calls.values()) == {1992}
    far_grid = sorted({(n,d) for n,d,_ in load(HERE / "far_schedule.json")})
    groups = [(tuple(n for n, d in far_grid if d == dist and n in ns), dist)
              for ns in policy.FAR_CLUSTERS for dist in policy.FAR_D]
    assert all(len(ns) == 5 for ns, _ in groups)
    far_masks = signal_classes(groups)
    # The revealed wrong-window case tests whether the two far distances could
    # distinguish the claimed operation even with noiseless observations.
    actual_index = policy.CONFIG.tolist().index([4, 14, 2])
    predicted_index = policy.CONFIG.tolist().index([4, 18, 2])
    disagrees = {}
    for distance in (10, 32, 14):
        masks = policy.membership(policy.FAR_N, distance)[[actual_index, predicted_index]]
        disagrees[distance] = [n for n, differs in zip(policy.FAR_N, masks[0] != masks[1]) if differs]
    modes = ("coarse", "fixed", "active")
    results = {arm: Counter() for arm in modes}
    paired_exact = Counter()
    distances = Counter()
    phase_components = {}
    for name in names:
        choice = choices[name]
        utilities = {int(k): v for k, v in choice["utility"].items()}
        selected = min(d for d,v in utilities.items() if max(utilities.values()) - v <= 1e-15)
        assert selected == choice["selected_d"]
        assert {d for _,d,t in requests["active"][name] if t < 12} == {selected}
        distances[selected] += 1
        spec = truth[name]
        if spec["mode"] in ("full", "irregular"):
            for arm in modes:
                results[arm]["control_false_accepts"] += int(decisions[name][arm]["accepted"])
            continue
        actual = [spec["spans"][0], spec["window"], spec["phase"]]
        if actual == [3, 7, 2] and selected == 5:
            # Describe the raw numerator and denominator at the peaks of the
            # revealed example. This does not enter any fit or acceptance rule.
            index = policy.CONFIG.tolist().index(actual)
            bins = defaultdict(list)
            for arm, n, d, _, own, cross in policy.load_cells("active", name, requests["active"][name]):
                if arm == "active":
                    flag = bool(policy.membership([n], d)[index, 0])
                    bins[flag].append([own, cross])
            phase_components[name] = {
                "summary_columns": ["mean_own_effect", "mean_cross_effect"],
                "predicted_peak": np.mean(bins[True], axis=0).tolist(),
                "other_lengths": np.mean(bins[False], axis=0).tolist(),
            }
        accepted_exact = {}
        for arm in modes:
            outcome = decisions[name][arm]
            exact = outcome["configs"] == [actual]
            contains = actual in outcome["configs"]
            accepted = outcome["accepted"]
            results[arm]["prefar_unique_correct"] += int(exact)
            results[arm]["prefar_contains_truth"] += int(contains)
            results[arm]["far_accepted_unique_correct"] += int(accepted and exact)
            results[arm]["far_accepted_set_contains_truth"] += int(accepted and contains and not exact)
            results[arm]["far_accepted_wrong"] += int(accepted and not contains)
            results[arm]["far_rejected_positive"] += int(not accepted)
            accepted_exact[arm] = accepted and exact
        paired_exact[str((accepted_exact["active"], accepted_exact["fixed"]))] += 1
    return dict(queries_per_new_endpoint=set(calls.values()).pop(), endpoints=len(names),
                active_distance_counts=distances, arms=results,
                paired_accepted_exact_on_regular_active_fixed=paired_exact,
                candidate_triples=len(policy.CONFIG), distinct_noiseless_far_shapes=len(far_masks),
                largest_far_equivalence_class=max(map(len, far_masks)),
                observed_phase_components=phase_components,
                lengths_disagreeing_for_B4_phase2_W14_vs_W18=disagrees,
                far_equivalence_example=next(group for group in far_masks if [3,7,1] in group))


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))

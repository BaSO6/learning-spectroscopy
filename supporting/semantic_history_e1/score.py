"""Score paired semantic-history runs with a crossed initialization/episode bootstrap."""

import argparse
from array import array
from collections import defaultdict
from functools import lru_cache
import json
import math
from operator import mul
from pathlib import Path
import random
from statistics import mean


ARMS = ("prospective", "posthoc", "plain")
METRICS = ("exact", "invalid", "avg_nll", "task_acc", "pair_exact")
REPLICATES = 2000
BOOTSTRAP_SEED = 41061


def read_cells(records):
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a nonempty JSON list of endpoint answers")
    cells = defaultdict(lambda: defaultdict(dict))
    for index, row in enumerate(records):
        arm, null = row["arm"], row["null"]
        condition, query = row["condition"], row["q"]
        if (arm not in ARMS or type(null) is not bool
                or type(condition) is not int or condition not in (0, 1)
                or type(query) is not int or query not in (0, 1)
                or type(row["init"]) is not int or type(row["episode"]) is not int):
            raise ValueError(f"Invalid experimental identifiers at record {index}")
        generated, reference, other = (row[k] for k in ("generation", "reference", "other"))
        for tokens in (generated, reference, other):
            if not isinstance(tokens, list) or not all(isinstance(x, str) for x in tokens):
                raise ValueError(f"Expected a list of string tokens at record {index}")
        if not reference or not other or reference == other:
            raise ValueError(f"Expected two distinct nonempty answer templates at record {index}")
        nll, accuracy = row["nll"], row["task_acc"]
        if not math.isfinite(nll) or nll < 0 or not 0 <= accuracy <= 1:
            raise ValueError(f"Invalid NLL or task accuracy at record {index}")
        block = cells[arm, null][row["init"], row["episode"]]
        key = (condition, query)
        if key in block:
            raise ValueError(f"Duplicate condition/query at record {index}")
        block[key] = (float(generated == reference), float(generated not in (reference, other)),
                      float(nll), float(accuracy))
    return cells


def block_means(block, query=None):
    if len(block) != 4:
        raise ValueError("Each initialization/episode needs both conditions and both queries")
    rows = [row for (_, q), row in block.items() if query is None or q == query]
    return tuple(map(mean, zip(*rows))) + (float(all(row[0] for row in rows)),)


@lru_cache(maxsize=8)
def crossed_weights(n_init, n_episode):
    """Draw the two factors independently; paired arms use the same multiplicities."""
    rng = random.Random(BOOTSTRAP_SEED)
    draws = []
    for _ in range(REPLICATES):
        init_counts, episode_counts = [0] * n_init, [0] * n_episode
        for i in rng.choices(range(n_init), k=n_init):
            init_counts[i] += 1
        for j in rng.choices(range(n_episode), k=n_episode):
            episode_counts[j] += 1
        draws.append(array("I", (i * j for i in init_counts for j in episode_counts)))
    return draws


def percentile(values, fraction):
    pos = (len(values) - 1) * fraction
    lower = int(pos)
    return values[lower] + (pos - lower) * (values[math.ceil(pos)] - values[lower])


def describe(matrix, n_init, n_episode, names, intervals=True):
    columns = list(zip(*matrix))
    assert len(matrix) == n_init * n_episode
    result = {"means": dict(zip(names, map(mean, columns)))}
    if intervals and n_init * n_episode > 1:
        weights = crossed_weights(n_init, n_episode)
        ci = {}
        for name, col in zip(names, columns):
            if min(col) == max(col):
                ci[name] = [col[0], col[0]]
                continue
            estimates = sorted(sum(map(mul, col, w)) / len(col) for w in weights)
            ci[name] = [percentile(estimates, 0.025), percentile(estimates, 0.975)]
        result["bootstrap_ci95"] = ci
    return result


def summarize(blocks, control=None):
    if control is not None and blocks.keys() != control.keys():
        raise ValueError("Paired arms have different initialization/episode cells")
    inits = sorted({i for i, _ in blocks})
    episodes = sorted({e for _, e in blocks})
    if len(blocks) != len(inits) * len(episodes):
        raise ValueError("Crossed bootstrap requires a complete initialization × episode grid")
    names = METRICS
    if control is not None:
        names = ("exact_gain", "invalid_reduction", "nll_improvement", "task_acc_gain",
                 "pair_exact_gain")
    result = {"n_initializations": len(inits), "n_episode_ids": len(episodes),
              "n_init_episode_pairs": len(blocks), "n_endpoints": 2 * len(blocks),
              "n_answers": 4 * len(blocks), "by_query": {}, "by_init": {}}
    for q in (None, 0, 1):
        matrix = []
        for init in inits:
            for episode in episodes:
                key = (init, episode)
                row = block_means(blocks[key], q)
                if control is not None:
                    baseline = block_means(control[key], q)
                    row = tuple((a - b) * sign for a, b, sign in
                                zip(row, baseline, (1, -1, -1, 1, 1)))
                matrix.append(row)
        stats = describe(matrix, len(inits), len(episodes), names)
        if q is None:
            result["overall"] = stats
            for idx, init in enumerate(inits):
                start = idx * len(episodes)
                within = matrix[start:start + len(episodes)]
                result["by_init"][str(init)] = describe(within, 1, len(episodes), names)
        else:
            result["by_query"][str(q)] = stats
    return result


def score(records):
    cells = read_cells(records)
    result = {
        "method": {
            "replicates": REPLICATES, "bootstrap_seed": BOOTSTRAP_SEED,
            "ci": "Pointwise percentile intervals resampling initialization and episode IDs "
                  "independently with replacement. Within an initialization only episodes "
                  "are resampled. All arms, conditions and questions stay paired.",
            "unit": "One base initialization crossed with one episode. Two counterfactual "
                    "endpoints and their two questions are repeated measurements.",
            "pair_exact": "Overall: all four sentences exactly correct. By question: both "
                          "counterfactual endpoints exactly correct on that question.",
            "comparisons": "Prospective minus control for exact, pair_exact and task_acc; "
                           "control minus prospective for invalid and NLL.",
        },
        "arms": {}, "prospective_vs": {},
    }
    for (arm, null), blocks in cells.items():
        label = "null" if null else "real"
        result["arms"].setdefault(arm, {})[label] = summarize(blocks)
        if arm != "prospective" and ("prospective", null) in cells:
            paired = summarize(cells["prospective", null], control=blocks)
            result["prospective_vs"].setdefault(arm, {})[label] = paired
    return result


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="?", type=Path, default=directory / "records.json")
    parser.add_argument("summary", nargs="?", type=Path, default=directory / "summary.json")
    args = parser.parse_args()
    if args.records.resolve() == args.summary.resolve():
        parser.error("Records and summary must use different paths")
    with args.records.open(encoding="utf-8") as stream:
        result = score(json.load(stream))
    output = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    args.summary.write_text(output, encoding="utf-8")
    print(args.summary)


if __name__ == "__main__":
    main()

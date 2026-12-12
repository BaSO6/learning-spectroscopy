"""Score sealed reports across subsequent training lengths with paired two-factor intervals."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


ARMS = ("A", "B", "C", "D")
LENGTHS = (0, 1, 2, 4, 8, 16, 32, 64)
TAIL = (16, 32, 64)
PAIRS = (("D", "B"), ("C", "B"), ("C", "A"), ("D", "C"), ("D", "A"), ("B", "A"))
METRICS = ("exact", "four_exact", "nll", "task_acc")
GAINS = ("exact_gain", "four_exact_gain", "nll_improvement", "task_acc_gain")
SIGNS = np.array([1, 1, -1, 1])
BOOT_SEED = 41061
N_BOOT = 2000


def read_grid(records):
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a nonempty list of sealed endpoint answer records")
    cells = {}
    templates = {}
    for i, row in enumerate(records):
        if row.get("null", False):
            raise ValueError("Score the real training records separately from null controls")
        init, ep, arm, length, cond, q = (row[k] for k in
                                           ("init", "episode", "arm", "length", "condition", "q"))
        if (any(type(v) is not int for v in (init, ep, length, cond, q))
                or arm not in ARMS or length not in LENGTHS or cond not in (0, 1) or q not in (0, 1)):
            raise ValueError(f"Invalid identifiers at row {i}")
        gen, ref, other = (row[k] for k in ("generation", "reference", "other"))
        if (any(not isinstance(t, list) or not all(isinstance(w, str) for w in t)
                for t in (gen, ref, other)) or not ref or not other or ref == other):
            raise ValueError(f"Invalid report or answer alternatives at row {i}")
        for label, expected in ((cond, ref), (1 - cond, other)):
            if templates.setdefault((q, label), expected) != expected:
                raise ValueError(f"Inconsistent reference mapping for question {q}, condition {label}")
        nll, task = row["nll"], row["task_acc"]
        if (type(nll) not in (float, int) or not math.isfinite(nll) or nll < 0 or
                type(task) not in (float, int) or not 0 <= task <= 1):
            raise ValueError(f"Invalid numeric score at row {i}")
        key = (init, ep, arm, length, cond, q)
        if key in cells:
            raise ValueError(f"Duplicate record {key}")
        cells[key] = (gen == ref, nll, task)

    inits = sorted({k[0] for k in cells})
    episodes = sorted({k[1] for k in cells})
    grid = np.empty((len(inits), len(episodes), len(ARMS), len(LENGTHS), len(METRICS)))
    for i, init in enumerate(inits):
        for j, ep in enumerate(episodes):
            for a, arm in enumerate(ARMS):
                for l, length in enumerate(LENGTHS):
                    base = init, ep, arm, length
                    try:
                        pairs = [[cells[(*base, c, q)] for q in (0, 1)] for c in (0, 1)]
                    except KeyError as exc:
                        raise ValueError(f"Missing row {exc.args[0]}") from exc
                    if any(first[2] != second[2] for first, second in pairs):
                        raise ValueError(f"Questions disagree on the same endpoint's task accuracy: {base}")
                    x = np.asarray(pairs, dtype=float)
                    grid[i, j, a, l] = (x[:, :, 0].mean(), x[:, :, 0].all(),
                                         x[:, :, 1].mean(), x[:, 0, 2].mean())
    return inits, episodes, grid


def bootstrap_weights(n_init, n_ep):
    rng = np.random.default_rng(BOOT_SEED)
    counts_i = rng.multinomial(n_init, np.full(n_init, 1 / n_init), size=N_BOOT)
    counts_e = rng.multinomial(n_ep, np.full(n_ep, 1 / n_ep), size=N_BOOT)
    return (counts_i[:, :, None] * counts_e[:, None, :]).reshape(N_BOOT, -1) / (n_init * n_ep)


def analyze(records):
    inits, episodes, grid = read_grid(records)
    weights = bootstrap_weights(len(inits), len(episodes))

    def describe(values, names):
        means = values.mean(axis=(0, 1))
        draws = np.einsum("bi,im->bm", weights, values.reshape(-1, len(names)))
        intervals = np.quantile(draws, (0.025, 0.975), axis=0).T
        return {
            "means": dict(zip(names, means.tolist())),
            "ci95": dict(zip(names, intervals.tolist())),
            "by_init": {str(init): dict(zip(names, row.tolist()))
                        for init, row in zip(inits, values.mean(axis=1))},
        }

    by_length = {}
    for l, length in enumerate(LENGTHS):
        arms = {arm: describe(grid[:, :, a, l], METRICS) for a, arm in enumerate(ARMS)}
        for a, arm in enumerate(ARMS):
            arms[arm]["n_exact_sentences"] = int(round(4 * grid[:, :, a, l, 0].sum()))
            arms[arm]["n_four_exact_blocks"] = int(grid[:, :, a, l, 1].sum())
        contrasts = {}
        for first, second in PAIRS:
            difference = grid[:, :, ARMS.index(first), l] - grid[:, :, ARMS.index(second), l]
            contrasts[f"{first}_minus_{second}"] = describe(difference * SIGNS, GAINS)
        by_length[str(length)] = {"arms": arms, "contrasts": contrasts}

    # Compute contrasts per matched cell before resampling. Every length receives
    # the same weight and every draw keeps both conditions and all lengths paired.
    db = (grid[:, :, ARMS.index("D")] - grid[:, :, ARMS.index("B")]) * SIGNS
    tail = db[:, :, [LENGTHS.index(t) for t in TAIL], :].mean(axis=2)
    baseline = db[:, :, LENGTHS.index(0)]
    n_blocks = len(inits) * len(episodes)
    return {
        "method": {
            "bootstrap": "Pointwise percentile intervals; independently resample initialization "
                         "and episode IDs, preserving paired arms, lengths, histories and questions.",
            "bootstrap_seed": BOOT_SEED, "bootstrap_replicates": N_BOOT,
            "four_exact": "Both questions correct for both histories in the same init-episode pair.",
            "contrasts": "First arm minus second, except NLL improvement = second NLL minus first.",
            "tail_lengths": TAIL, "tail_weighting": "Equal weight across the three lengths.",
        },
        "initializations": inits, "episodes": episodes, "n_records": len(records),
        "per_arm_length": {"blocks": n_blocks, "endpoints": 2 * n_blocks, "sentences": 4 * n_blocks},
        "by_length": by_length,
        "primary": {"tail_D_minus_B": describe(tail, GAINS),
                    "tail_minus_zero_D_minus_B": describe(tail - baseline, GAINS)},
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="?", type=Path, default=root / "records.json")
    parser.add_argument("summary", nargs="?", type=Path, default=root / "summary.json")
    args = parser.parse_args()
    if args.records.resolve() == args.summary.resolve():
        parser.error("Records and summary paths must differ")
    raw = args.records.read_bytes()
    result = analyze(json.loads(raw))
    result["records_sha256"] = hashlib.sha256(raw).hexdigest()
    args.summary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(args.summary)

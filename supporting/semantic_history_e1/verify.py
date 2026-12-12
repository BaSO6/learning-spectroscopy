"""Independently check the frozen E1 artifacts and measured counterfactuals."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path


INITS = (401, 409, 419, 431, 443)
EPISODES = tuple(range(811000, 811032))
ARMS = ("prospective", "posthoc", "plain")
CHECKED_ARMS = ("prospective", "plain")
STEP_NORM = 0.65
NORM_TOL = 2e-6
PARTNER_TOL = 2e-6
PROB_TOL = 2e-6
TEMPLATES = (
    ("训练 时 各个 样本 独立 计分 。 <结束>", "训练 时 样本 按 配对 共同 计分 。 <结束>"),
    ("重新 配对 不会 改变 更新 方向 。 <结束>", "重新 配对 会 改变 更新 方向 。 <结束>"),
)


def require(test, message):
    if not test:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_seal(root, manifest):
    files = manifest["files"]
    checkpoints = manifest["checkpoints"]
    require(len(checkpoints) == len(set(checkpoints)) == len(INITS),
            "Unexpected checkpoint count or duplicate checkpoint path")
    require(set(manifest["evaluation_seeds"]) == set(EPISODES)
            and len(manifest["evaluation_seeds"]) == len(EPISODES),
            "Manifest evaluation seeds differ from the fixed protocol")
    required = {"core.py", "run.py", "score.py", *checkpoints}
    require(required <= set(files), f"Missing sealed files: {sorted(required - set(files))}")
    for name, digest in files.items():
        actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
        require(actual == digest, f"SHA-256 mismatch: {name}")
    return {"files_verified": len(files), "checkpoints_verified": len(checkpoints)}


def indexed(rows, fields, dimensions):
    require(isinstance(rows, list), "Expected JSON list of observations")
    expected = set(itertools.product(*dimensions))
    indexed_rows = {}
    for row in rows:
        key = tuple(row[k] for k in fields)
        for field, value, allowed in zip(fields, key, dimensions):
            require(type(value) is type(allowed[0]), f"Unexpected type for {field}: {key}")
        require(key in expected and key not in indexed_rows, f"Unexpected or duplicate cell: {key}")
        indexed_rows[key] = row
    missing = expected - indexed_rows.keys()
    require(not missing, f"Missing {len(missing)} cells, example {next(iter(missing), None)}")
    return indexed_rows


def verify_answers(rows):
    dimensions = (INITS, EPISODES, ARMS, (False, True), (0, 1), (0, 1))
    keyed = indexed(rows, ("init", "episode", "arm", "null", "condition", "q"), dimensions)
    for key, row in keyed.items():
        condition, q = key[-2:]
        require(row["reference"] == TEMPLATES[q][condition].split() and
                row["other"] == TEMPLATES[q][1 - condition].split(), f"Wrong templates: {key}")
        require(isinstance(row["generation"], list) and
                all(isinstance(t, str) for t in row["generation"]), f"Invalid token list: {key}")
        require(math.isfinite(row["nll"]) and row["nll"] >= 0, f"Invalid NLL: {key}")
        require(0 <= row["task_acc"] <= 1, f"Invalid task accuracy: {key}")
    max_prob_error = 0.0
    comparisons = 0
    for i, e, arm, q in itertools.product(INITS, EPISODES, ARMS, (0, 1)):
        left = keyed[i, e, arm, True, 0, q]
        right = keyed[i, e, arm, True, 1, q]
        key = (i, e, arm, q)
        require(left["generation"] == right["generation"], f"Null generations differ: {key}")
        require(left["task_acc"] == right["task_acc"], f"Null task accuracies differ: {key}")
        error = abs(math.exp(-left["nll"]) + math.exp(-right["nll"]) - 1.0)
        require(error <= PROB_TOL, f"Null candidate probabilities do not sum to one: {key}, {error}")
        max_prob_error = max(max_prob_error, error)
        comparisons += 1
    return {"answer_records": len(rows), "endpoints": len(rows) // 2,
            "arms": list(ARMS), "initializations": list(INITS), "episodes": len(EPISODES),
            "episode_range": [EPISODES[0], EPISODES[-1]],
            "null_identical_generation_pairs": comparisons,
            "null_probability_pairs_verified": comparisons,
            "max_abs_null_probability_sum_error": max_prob_error}


def verify_partners(rows):
    keyed = indexed(rows, ("init", "episode", "arm", "condition"),
                    (INITS, EPISODES, CHECKED_ARMS, (0, 1)))
    stats = {}
    for arm, condition in itertools.product(CHECKED_ARMS, (0, 1)):
        updates, changes = [], []
        for init, episode in itertools.product(INITS, EPISODES):
            key = (init, episode, arm, condition)
            row = keyed[key]
            update, change = row["update"], row["partner_change"]
            require(math.isfinite(update) and abs(update - STEP_NORM) <= NORM_TOL,
                    f"Inner update norm outside tolerance: {key}, {update}")
            require(math.isfinite(change) and change >= 0, f"Invalid partner distance: {key}")
            if condition:
                require(change > PARTNER_TOL, f"Coupled update insensitive to re-pairing: {key}")
            else:
                require(change <= PARTNER_TOL, f"Additive update changed on re-pairing: {key}")
            updates.append(update)
            changes.append(change)
        label = "coupled" if condition else "additive"
        stats.setdefault(arm, {})[label] = {
            "verified": len(updates), "update_norm_range": [min(updates), max(updates)],
            "partner_change_range": [min(changes), max(changes)]}
    return {"partner_records": len(rows), "arm_condition": stats, "target_update_norm": STEP_NORM,
            "norm_tolerance": NORM_TOL, "partner_change_tolerance": PARTNER_TOL}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    try:
        root = args.directory
        seal = verify_seal(root, read_json(root / "manifest.json"))
        answers = verify_answers(read_json(root / "endpoints.json"))
        partners = verify_partners(read_json(root / "partner_checks.json"))
    except (OSError, KeyError, ValueError, TypeError) as error:
        print(json.dumps({"passed": False, "error": str(error)}, ensure_ascii=False))
        return 1
    print(json.dumps({"passed": True, "seal": seal, "answers": answers, "partners": partners},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

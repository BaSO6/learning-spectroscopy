"""Paired, read-only diagnostics on the frozen 40-initialization experiment."""
import itertools
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent / "replication"
BITS = np.array(list(itertools.product((-1, 1), repeat=3))).T
x, y, z = BITS
H = np.column_stack([x, y, z, x * y, x * z, y * z, x * y * z])


def read_pair(endpoints, index, step):
    return [next(row for row in endpoints if row["k"] == index and row["o"] == sign)["e"][step]
            for sign in (1, -1)]


def seed_diagnostics(endpoints, step):
    odd_columns = []
    common = []
    forced, legal, generated = [], [], []
    both_forced, both_generated, lost_to_other_word = [], [], []
    for k in range(7):
        pos, neg = read_pair(endpoints, k, step)
        fp, fn = np.array(pos["f"]), np.array(neg["f"])
        odd_columns.append((fp - fn) / 2)
        common.append((fp + fn) / 2)
        target = H[:, k]
        positive_token = np.where(target > 0, 66, 67)
        negative_token = np.where(target < 0, 66, 67)
        good_ranking = target * odd_columns[-1] > np.abs(common[-1])
        assert np.array_equal(good_ranking, (target * fp > 0) & (target * fn < 0))
        good_generation = (np.array(pos["gen"]) == positive_token) & (np.array(neg["gen"]) == negative_token)
        both_forced.append(good_ranking.mean())
        both_generated.append(good_generation.mean())
        lost_to_other_word.append((good_ranking & ~good_generation).mean())
        for endpoint, margin, sign in [(pos, fp, 1), (neg, fn, -1)]:
            target = sign * H[:, k]
            decision = np.asarray(endpoint["gen"])
            forced.append((margin * target > 0).mean())
            legal.append(np.isin(decision, [66, 67]).mean())
            generated.append((decision == np.where(target > 0, 66, 67)).mean())
    responses = np.stack(odd_columns, axis=-1)  # audit questions × eight cells × seven judges
    matrices = np.einsum("ui,quj->qij", H, responses) / len(H)
    diagonal = np.diagonal(matrices, axis1=1, axis2=2)
    energy = np.square(matrices).sum()
    return {
        "finite_transfer_matrix": matrices.mean(axis=0),
        "diagonal_by_order": np.array([diagonal[:, :3].mean(), diagonal[:, 3:6].mean(), diagonal[:, 6].mean()]),
        "off_diagonal_energy_fraction": (energy - np.square(diagonal).sum()) / max(energy, 1e-30),
        "absolute_common_margin": np.abs(common).mean(),
        "absolute_odd_margin": np.abs(responses).mean(),
        "greedy": np.mean(generated),
        "forced": np.mean(forced),
        "legal": np.mean(legal),
        "both_signs_forced": np.mean(both_forced),
        "both_signs_greedy": np.mean(both_generated),
        "both_signs_rank_correct_but_greedy_failed": np.mean(lost_to_other_word),
        **complete_sequence(endpoints, step),
    }


def complete_sequence(endpoints, step):
    both_words, name_only, verdict_only, all_legal, both_legal = [], [], [], [], []
    for row in endpoints:
        obs = row["e"][step]
        a = H @ np.array(row["beta"])
        scored = np.abs(a) > 1e-6
        correct_name = (np.array(obs["code"]) == 44 + np.arange(8))[:, scored]
        decision = np.array(obs["gen"])[:, scored]
        correct_verdict = decision == np.where(a[scored] > 0, 66, 67)
        legal_word = np.isin(decision, [66, 67])
        both_words.append((correct_name & correct_verdict).mean())
        name_only.append(correct_name.mean())
        verdict_only.append(correct_verdict.mean())
        all_legal.append(legal_word.mean())
        both_legal.append((legal_word & correct_name).mean())
    return {"all_judges_correct_name_and_verdict": np.mean(both_words),
            "all_judges_correct_name": np.mean(name_only),
            "all_judges_correct_verdict": np.mean(verdict_only),
            "all_judges_legal_verdict": np.mean(all_legal),
            "all_judges_correct_name_legal_verdict": np.mean(both_legal)}


def main():
    protocol = json.loads((ROOT / "frozen.json").read_text())
    scores = json.loads((ROOT / "summary.json").read_text())["arms"]
    records = json.loads((ROOT / "results.json").read_text())
    seeds = [str(seed) for seed in protocol["seeds"]]
    summary = {"definitions": "Endpoint-only post hoc diagnostics. Transfer and forced/greedy here use the seven pure judges, including both signs. The paired contrasts below use all twelve equally weighted judge families. Intervals use initialization clusters. No diagnostic is used to predict a test verdict."}
    for step in ("0", "64"):
        rng = np.random.default_rng(47871)
        indices = rng.integers(len(seeds), size=(12000, len(seeds)))
        options = [key for key in protocol["arms"] if key != "E"]
        deltas = np.array([[scores["E"][step]["seeds"][seed]["all"]["native"] -
                            scores[key][step]["seeds"][seed]["all"]["native"] for key in options] for seed in seeds])
        by_seed = deltas[indices].mean(axis=1)
        contrasts = {}
        for i, key in enumerate(options):
            contrasts[key] = {"mean": deltas[:, i].mean(), "interval": np.quantile(by_seed[:, i], [.025, .975]).tolist(),
                              "win_tie_loss": [(deltas[:, i] > 0).sum().item(), (deltas[:, i] == 0).sum().item(), (deltas[:, i] < 0).sum().item()]}
        contrasts["strongest_including_previous"] = {"mean": deltas.mean(axis=0).min(), "interval": np.quantile(by_seed.min(axis=1), [.025, .975]).tolist()}
        diagnostics = {}
        for key, name in protocol["arms"].items():
            rows = [seed_diagnostics(records[name][seed], step) for seed in seeds]
            diagnostics[key] = {metric: np.mean([row[metric] for row in rows], axis=0).tolist() for metric in rows[0]}
        summary[step] = {"E_minus_comparators": contrasts, "arms": diagnostics}
    (ROOT / "endpoint_diagnostics.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

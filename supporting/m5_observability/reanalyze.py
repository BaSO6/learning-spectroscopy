"""Check saved M5 decoder predictions and recompute matched-control contrasts."""

import json
from pathlib import Path

import numpy as np


EVIDENCE = Path(__file__).resolve().parent / "evidence"


def seed_interval(differences):
    values = np.asarray(differences, dtype=float)
    draws = np.random.default_rng(42).choice(values, size=(2000, len(values)))
    lower, upper = np.percentile(draws.mean(axis=1), [2.5, 97.5])
    return np.array([values.mean(), lower, upper])


def verify_decoder(cell, n_seeds):
    probabilities = np.zeros((n_seeds, 3, 3))
    seen = set()
    for endpoint in cell["endpoint_probs"]:
        index = (endpoint["seed_idx"], endpoint["true_cls"])
        assert index not in seen
        seen.add(index)
        probabilities[index] = endpoint["probs"]
    assert len(seen) == n_seeds * 3
    assert np.isfinite(probabilities).all() and np.all(probabilities >= 0)
    np.testing.assert_allclose(probabilities.sum(axis=2), 1, atol=1e-12, rtol=0)
    correct_class_probs = probabilities.diagonal(axis1=1, axis2=2)
    joint_nll = -np.log(correct_class_probs.clip(min=1e-12)).mean(axis=1)
    normal_nll = np.asarray(cell["per_seed_nll_norm"])
    gain = normal_nll - joint_nll
    accuracy = (probabilities.argmax(axis=2) == np.arange(3)).mean()
    np.testing.assert_allclose(joint_nll, cell["per_seed_nll_comb"], atol=1e-12, rtol=0)
    np.testing.assert_allclose([joint_nll.mean(), normal_nll.mean(), accuracy],
                               [cell["nll_comb"], cell["nll_norm"], cell["acc_comb"]])
    np.testing.assert_allclose(seed_interval(gain),
                               [cell["nll_gain_mean"], *cell["nll_gain_ci95"]], atol=1e-12)
    return normal_nll, joint_nll, gain


def main():
    for arch in ("loop", "untied"):
        result = json.loads((EVIDENCE / f"m5_matched_{arch}.json").read_text())
        for task, cells in result["tasks"].items():
            decoded = {
                arm: verify_decoder(cell, result["n_seeds"])
                for arm, cell in cells.items() if "endpoint_probs" in cell
            }
            sub_normal, sub_joint, sub_gain = decoded["sublearning"]
            ref_normal, ref_joint, ref_gain = decoded["matched_neutral"]
            print(arch, task)
            for name, difference in (
                ("sub advantage with normal", ref_normal - sub_normal),
                ("sub advantage with joint", ref_joint - sub_joint),
                ("extra audit gain for sub", sub_gain - ref_gain),
            ):
                print(" ", name, np.round(seed_interval(difference), 5))
            for reg, saved in cells["H_exp_vs_sub"].items():
                def change(arm):
                    return cells[arm]["H_means"][reg]

                ref_h = change("matched_neutral")
                h_sub = change("sublearning") - ref_h
                h_exp = change("explicit_matched") - ref_h
                np.testing.assert_allclose(h_exp - h_sub, saved["H_exp_minus_H_sub"])
                print(" ", reg, "drift-adjusted sub, exp, difference",
                      np.round([h_sub, h_exp, h_exp - h_sub], 5))

    swaps = json.loads((EVIDENCE / "m3_swap_causal.json").read_text())
    for regime, row in swaps["summary"].items():
        total = row["H_total"]
        summed = sum(row[m] for m in ("QK", "VO", "MLP", "emb_pos", "head"))
        print(regime, "total, sum, residual", np.round([total, summed, total - summed], 5))


if __name__ == "__main__":
    main()

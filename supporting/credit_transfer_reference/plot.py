"""Plot magnitudes across Fish seeds, keeping the common shift separate from Walsh leakage."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
results = json.loads((root / "results.json").read_text())
matrices = np.array([s["C_coupled_neutral_prep"]["semantic_transfer"] for s in results["seeds"].values()])
responses = matrices[:, 1:, :]
diagonal = np.diagonal(responses, axis1=1, axis2=2)
off_target = responses - diagonal[:, None, :] * np.eye(7)[None, :, :]
series = [
    ("Matched Walsh coefficient", np.abs(diagonal), "#156b77"),
    ("Other Walsh coefficients (L2)", np.linalg.norm(off_target, axis=1), "#b66822"),
    ("Common verdict shift", np.abs(matrices[:, 0, :]), "#675181"),
]
fig, ax = plt.subplots(figsize=(7, 4.3), layout="constrained")
for i, (label, values, color) in enumerate(series):
    x = np.arange(3) + (i - 1) * 0.22
    by_order = np.column_stack([values[:, s].mean(axis=1) for s in (slice(3), slice(3, 6), slice(6, 7))])
    for row in by_order:
        ax.scatter(x, row, marker="o", s=16, alpha=0.4, color=color, linewidths=0)
    ax.scatter(x, by_order.mean(axis=0), marker="_", s=210, linewidths=2.7, color=color, label=label)
ax.set_yscale("log")
ax.set_xlim(-0.58, 2.58)
ax.set_xticks(range(3), ["First order", "Second order", "Third order"])
ax.set_ylabel("Absolute response per unit SGD step")
ax.set_title("Where a credit perturbation changes Fish verdicts", loc="left")
ax.grid(axis="y", which="major", alpha=0.25)
ax.legend(loc="lower left", frameon=True, fontsize=9)
fig.text(0.02, -0.04, "4-loop Fish, gradient-aligned preparation. Dots: 8 seeds. Bars: seed means.", fontsize=9)
fig.savefig(root / "walsh_response.png", dpi=175, bbox_inches="tight")

"""Plot archived Top-5 readouts from the 78-call follow-up, with no model access."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
old = json.loads((HERE.parent / "window_followup/results.json").read_text())
cells = old["cells"]
n = np.array([cell["n"] for cell in cells])
ratio = np.array([cell["ratio"] for cell in cells])
j = n - 5 - 1
end = ((j + 1) // 3 + 1) * 3 - 2
same_block = (j + 1) // 3 == j // 3

plt.rcParams.update({
    "font.sans-serif": ["Hiragino Sans GB", "Noto Sans CJK SC", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})
fig, (upper, lower) = plt.subplots(2, 1, figsize=(7.8, 6.3), sharex=True,
                                  layout="constrained")
fig.suptitle("固定距离 d=5 时，八个新长度上的窗口预测", fontsize=15)
upper.plot(n, ratio - ratio.mean(), "o-", color="#202936", label="实测比值", linewidth=2.3)
for window, color, style in [(6, "#a95127", "--"), (7, "#16766d", "-"), (8, "#757e8a", ":")]:
    mask = (same_block & (end <= n + 1 - window)).astype(float)
    prediction = old["prior_slopes"][str(window)] * (mask - mask.mean())
    upper.plot(n, prediction, linestyle=style, color=color, label=f"W={window} 预测", linewidth=1.8)
upper.set_ylabel("跨键 / 自身影响\n减去八个长度的均值")
upper.legend(ncol=4, loc="upper center", frameon=False, bbox_to_anchor=(.5, 1.22))
lower.plot(n, [row["own"] for row in cells], "s-", color="#435d99", label="改变被查询键")
lower.plot(n, [row["cross"] for row in cells], "o-", color="#a95127", label="改变相邻键")
lower.set_ylabel("两个查询键的影响之和\nTop-5 总变差下界")
lower.set_xlabel("前缀长度（结构化写入位置）")
lower.legend(loc="upper left", ncol=2, frameon=False)
lower.set_xticks(n)
for ax in (upper, lower):
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
fig.savefig(HERE / "window_readout.png", dpi=170, facecolor="white")

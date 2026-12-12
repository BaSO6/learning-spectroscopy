"""Plot the preselected anchor's paired-mean intervention after the independent reveal."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parent
anchor = json.loads((ROOT / "public/info.json").read_text())["anchor_id"]
pred = json.loads((ROOT / "decoder/card-V.json").read_text())["anchor"]
rows = [json.loads(line) for line in (ROOT / "custodian/truth.jsonl").read_text().splitlines()]
actual = {r["query"]:r for r in rows if r["id"] == anchor}
plt.rcParams.update({"font.family":"Noto Sans CJK SC","axes.unicode_minus":False,
                     "axes.spines.top":False,"axes.spines.right":False,"font.size":11})
fig, axes = plt.subplots(1, 2, figsize=(9.6,3.6), layout="constrained")
pct = [0,25,50,75,100]
for ax, (key, title) in zip(axes, [("rho","更新差的相对幅度"),("cosine","与原更新的方向余弦")]):
    for data, label, color, style in [(pred,"事前封存预测","#9a511a","--"),(actual,"独立重训实测","#0b6762","-")]:
        ax.plot(pct,[data[f"Q{i}"][key] for i in range(5)],linestyle=style,marker="o",
                color=color,linewidth=2,label=label)
    ax.set_title(title,loc="left")
    ax.set_xticks(pct)
    ax.set_xlabel("向样本对均值移动的比例（%）")
    ax.grid(axis="y",alpha=.2)
    ax.set_ylim(-.035,1.09)
axes[0].legend(loc="upper left",frameon=False)
fig.savefig(ROOT / "anchor-response.png",dpi=170)

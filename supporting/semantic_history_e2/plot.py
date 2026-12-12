"""Plot E2 native sentence accuracy and candidate-answer NLL from the sealed summary."""

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ft2font
from matplotlib.ticker import MaxNLocator, PercentFormatter


LENGTHS = (0, 1, 2, 4, 8, 16, 32, 64)
STYLES = {
    "A": ("#515e69", "o", ":", -0.15),
    "B": ("#17739c", "s", "--", -0.05),
    "C": ("#b15d15", "^", "-.", 0.05),
    "D": ("#7b4289", "D", "-", 0.15),
}
ZH = dict(
    title="共同训练后，模型还能报告先前的事件顺序吗？",
    accuracy="原生生成的整句命中率", nll="候选答案负对数似然（nat，越低越好）",
    steps="两个事件结束后的共同训练步数", uniform="两候选等概率",
    arms=["A  普通模型", "B  普通模型 + 事后适配器", "C  事前准备模型", "D  事前准备模型 + 事后适配器"],
    note="误差线为 B、D 两组按初始化和情节交叉重采样的逐时点 95% 区间。各组横向略微错开以显示重叠。",
)
EN = dict(
    title="Can models report event order after further training?",
    accuracy="Exact match of generated sentences", nll="Candidate-answer NLL (nats, lower is better)",
    steps="Shared training steps after the two events", uniform="Equal candidate probabilities",
    arms=["A  Plain", "B  Plain + post-hoc adapter", "C  Prepared", "D  Prepared + post-hoc adapter"],
    note="Error bars for B and D show pointwise 95% intervals from a crossed initialization/episode bootstrap. "
         "Markers are offset horizontally to show overlaps.",
)


def language_and_font():
    labels = [text for text in ZH.values() if isinstance(text, str)] + ZH["arms"]
    needed = {ord(c) for c in "".join(labels) if ord(c) > 127}
    for family in ("Noto Sans CJK SC", "Hiragino Sans GB", "Source Han Sans SC", "Arial Unicode MS"):
        try:
            path = font_manager.findfont(family, fallback_to_default=False)
        except ValueError:
            continue
        if needed <= ft2font.FT2Font(path).get_charmap().keys():
            return ZH, family
    return EN, "DejaVu Sans"


def plot(summary, output):
    labels, family = language_and_font()
    style = {"font.family": family, "font.size": 10, "axes.unicode_minus": False,
             "axes.spines.top": False, "axes.spines.right": False,
             "axes.edgecolor": "#929aa1", "axes.labelcolor": "#27333a",
             "xtick.color": "#46545d", "ytick.color": "#46545d"}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(11.9, 4.8))
        fig.subplots_adjust(left=0.065, right=0.985, top=0.70, bottom=0.21, wspace=0.21)
        fig.text(0.065, 0.94, labels["title"], fontsize=17, va="top", color="#1f2e36")
        for panel, metric, title in zip(axes, ("exact", "nll"), ("accuracy", "nll")):
            panel.set_title(labels[title], loc="left", fontsize=12, pad=10, color="#27333a")
            for idx, (arm, (color, marker, linestyle, offset)) in enumerate(STYLES.items()):
                x = [i + offset for i in range(len(LENGTHS))]
                groups = [summary["by_length"][str(n)]["arms"][arm] for n in LENGTHS]
                means = [g["means"][metric] for g in groups]
                if arm in ("B", "D"):
                    low, high = zip(*(g["ci95"][metric] for g in groups))
                    panel.vlines(x, low, high, lw=1.15, color=color, alpha=0.65, zorder=2)
                    for ends in (low, high):
                        panel.plot(x, ends, linestyle="none", marker="_", ms=5, color=color, alpha=0.7)
                panel.plot(x, means, color=color, marker=marker, linestyle=linestyle,
                           lw=1.6, ms=4.8, label=labels["arms"][idx], zorder=4)
            panel.set_xticks(range(len(LENGTHS)), labels=[str(n) for n in LENGTHS])
            panel.set_xlim(-0.43, len(LENGTHS) - 0.57)
            panel.set_xlabel(labels["steps"], labelpad=7)
            panel.grid(axis="y", color="#dfe4e7", lw=0.65)
            panel.set_axisbelow(True)
        axes[0].set_ylim(-0.025, 1.025)
        axes[0].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        axes[1].axhline(math.log(2), color="#78828a", lw=1, ls=(0, (2, 3)), zorder=1)
        axes[1].annotate(labels["uniform"], (0.98, math.log(2)), xycoords=("axes fraction", "data"),
                         xytext=(0, 5), textcoords="offset points", ha="right", fontsize=8,
                         color="#515b62", bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.8))
        _, ymax = axes[1].get_ylim()
        axes[1].set_ylim(0, ymax * 1.055)
        axes[1].yaxis.set_major_locator(MaxNLocator(nbins=5))
        handles, arm_labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, arm_labels, loc="upper left", bbox_to_anchor=(0.06, 0.875),
                   ncol=4, frameon=False, columnspacing=1.6, handlelength=2.5)
        fig.text(0.065, 0.055, labels["note"], fontsize=8.6, color="#47545d")
        fig.savefig(output, format="png", dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.15)
        plt.close(fig)


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", nargs="?", type=Path, default=directory / "summary.json")
    parser.add_argument("output", nargs="?", type=Path, default=directory / "retention.png")
    args = parser.parse_args()
    if args.summary.resolve() == args.output.resolve():
        parser.error("Summary and PNG paths must differ")
    plot(json.loads(args.summary.read_text()), args.output)
    print(args.output)

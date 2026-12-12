"""Plot the sealed transfer and multi-event experiments."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parent
font_manager.findfont("Noto Sans CJK SC", fallback_to_default=False)
plt.rcParams.update({"font.family": "Noto Sans CJK SC", "font.size": 10,
                     "axes.spines.right": False, "axes.spines.top": False,
                     "axes.edgecolor": "#89939e", "axes.unicode_minus": False})
blue, orange, gray = "#15557c", "#ad5a10", "#737e89"
b = json.loads((ROOT/"unseen/results.json").read_text())["stats"]
c = json.loads((ROOT/"multi_event/summary.json").read_text())["arm"]["real"]
fig, (ax,bx) = plt.subplots(1,2,figsize=(12,4.7),gridspec_kw={"width_ratios":[1.35,1]})
fig.subplots_adjust(left=.115,right=.98,top=.78,bottom=.19,wspace=.38)
ax.set_title("早期事件经过未见损失的 64 步训练",loc="left",size=13,pad=12)
keys = ["smooth_l1","soft_labels","contrastive","covariance"]
for i,key in enumerate(keys):
    for off,tag,color,marker,label in [
        (-.11,"sgd",blue,"o","固定学习率 SGD"),
        (.11,"equal_path",orange,"D","每步参数位移固定")]:
        r = b[f"{key}/{tag}"]["64"]["order"]["C"]["exact"]
        lo,hi=r["ci95"]
        y=3-i+off
        ax.plot([lo,hi],[y,y],color=color,linewidth=1.4)
        ax.plot(r["mean"],y,marker=marker,color=color,ms=6,label=label if i==0 else None)
ax.set_yticks([3,2,1,0],["平滑 L1","软标签","配对对比","协方差约束"])
ax.set_xlim(-.035,1.04); ax.set_ylim(-.65,3.65)
ax.set_xlabel("事前准备模型的原生整句正确率")
ax.xaxis.set_major_formatter(PercentFormatter(1,0))
ax.grid(axis="x",alpha=.17); ax.legend(loc="upper left",bbox_to_anchor=(0,1.35),ncol=2,frameon=False)

bx.set_title("三段训练经历能否全部报告",loc="left",size=13,pad=12)
for arm,label,color,mark in [("prospective","事前准备",blue,"o"),
                              ("posthoc","事后适配器",orange,"D"),
                              ("plain","普通基座",gray,"s")]:
    vals=[c[arm][str(t)]["mean"]["three_exact"] for t in (0,16,64)]
    bx.plot((0,16,64),vals,marker=mark,color=color,label=label,lw=1.8)
bx.axhline(.125,ls=":",color="#6d767b",lw=1)
bx.text(63,.014,"八种等概率历史的机会水平为 12.5%",ha="right",color="#55636d",size=8)
bx.set_xlim(-3,67); bx.set_ylim(-.02,.83); bx.set_xticks([0,16,64])
bx.set_xlabel("三段训练结束后的共同 SGD 步数")
bx.set_ylabel("三句均正确的终点占比")
bx.yaxis.set_major_formatter(PercentFormatter(1,0)); bx.grid(axis="y",alpha=.17)
bx.legend(loc="upper left",bbox_to_anchor=(0,1.35),ncol=3,frameon=False,columnspacing=.8)
fig.text(.115,.035,"左图横线为五个初始化与 24 个情节交叉重采样的逐项 95% 区间。右图每时点、每组 640 个终点。",size=9,color="#52616a")
fig.savefig(ROOT/"transfer-and-recall.png",dpi=180,bbox_inches="tight",facecolor="white")

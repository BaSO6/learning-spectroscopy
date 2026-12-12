"""Draw the full/limited/error audit at one distance on both held-out length panels."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here=Path(__file__).resolve().parent
audit=json.loads((here/"audit.json").read_text())
uid=next(v["uid"] for v in audit["fresh"]["details"] if v["geometry"]==[3,7,1] and not v["rounds"])
rows=[json.loads(line) for line in (here/"phase_cells.jsonl").read_text().splitlines()]
rows=[r for r in rows if r["uid"]==uid and r["d"]==5 and r["stage"] in ("near","far")]
plt.rcParams.update({"font.sans-serif":["Hiragino Sans GB","Noto Sans CJK SC","DejaVu Sans"],
                     "axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False})
fig,axes=plt.subplots(3,2,figsize=(8,6.5),sharey="row",sharex="col",layout="constrained")
fig.suptitle("窗口 7 的同题审计   ·   d = 5",fontsize=15)
for col,group in enumerate(("near","far")):
    points=sorted([r for r in rows if r["stage"]==group],key=lambda r:r["n"])
    ns=[r["n"] for r in points]
    for i,(suffix,diff,name) in enumerate((("S","missing_S","自身影响 S"),("C","missing_C","跨键影响 C"),
                                           ("ratio","ratio_difference","比值 C/S"))):
        ax=axes[i,col]
        for key,color,style,marker,label in ((f"full_{suffix}","#293b55","-","o","完整分布"),
                    (f"top5_{suffix}","#128075","--","x","Top-5 读数"),(diff,"#b35729",":",".","完整减 Top-5")):
            ax.plot(ns,[r[key] for r in points],color=color,linestyle=style,marker=marker,label=label)
        if col==0: ax.set_ylabel(name)
        if i==0: ax.set_title(f"留出长度 {min(ns)}–{max(ns)}",fontsize=11)
        if i==2: ax.set_xlabel("结构化写入长度")
        ax.set_xticks(ns)
        ax.grid(axis="y",alpha=.2)
axes[0,0].legend(frameon=False,fontsize=8,loc="upper left",bbox_to_anchor=(0,1.02))
fig.savefig(here/"sensor_audit.png",dpi=175,facecolor="white")

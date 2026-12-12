"""Draw two fixed-index confirmation trajectories with withheld measured interventions."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import curves as c

fig,axes=plt.subplots(1,2,figsize=(8,3.1),constrained_layout=True,sharex=True)
with np.load(c.HERE/"fresh-interventions.npz") as fr, np.load(c.DATA/"test.npz") as test, np.load(c.HERE/"dictionary.npz") as d:
    diag=json.loads((c.HERE/"results.json").read_text())["arms"]["A"]["structure"]
    seed,ep=min(diag["confirm_seeds"]),min(diag["confirm_episodes"])
    prior=d["A_eig"][:,:3]
    novel=np.column_stack((prior[:,:2],diag["atoms"]["pooled"]))
    for ax,fam,label in zip(axes,(2,3),("Held-out hard selection","Held-out optimizer with memory")):
        idx=(test["seed"]==seed)&(test["episode"]==ep)&(test["arm"]=="A")&(test["task"]==2)&(test["family"]==fam)
        j=(fr["A_seed"]==seed)&(fr["A_episode"]==ep)&(fr["A_family"]==fam)
        seen=test["curve"][idx][:,c.EVEN]
        for b,name,color in ((prior,"Development basis","#8c695c"),(novel,"New residual basis","#16705e")):
            xx=np.linspace(-1,1,121)
            yy=c.interp(c.fit_basis(seen,b,np.arange(5)),xx)[0,:,0]
            ax.plot(xx,yy,color=color,label=name,linewidth=1.7)
        ax.scatter(c.GRID[c.EVEN],seen[0,:,0],s=22,c="#202d37",label="5 queries used",zorder=4)
        ax.scatter(fr["actions"],fr["A_truth"][j][0,:,0],s=23,facecolors="white",edgecolors="#202d37",label="8 unseen queries",zorder=4)
        ax.set_title(label,fontsize=10,fontweight="bold",loc="left")
        ax.set_xlabel("Intervention strength")
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",color="#ddd",linewidth=.6)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("Response of first public logit")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=4,fontsize=8,frameon=False)
    fig.savefig(c.HERE/"curves.svg",metadata={"Date":None})

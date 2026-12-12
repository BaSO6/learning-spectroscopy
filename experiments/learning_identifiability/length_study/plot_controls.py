"""Plot prespecified sensitivity analyses separately from primary results."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from plot_results import ARMS,NAMES,COLORS,TABLES,save,format_axes


def budgets():
    df=pd.read_csv(TABLES/"thresholds.csv").query("prob_bits==0").copy()
    fig,axes=plt.subplots(1,3,figsize=(7.5,2.75),layout="constrained",sharey=True)
    for ax,arm,label in zip(axes,ARMS,NAMES):
        values=df.query("arm==@arm").pivot(index="noise_sd",columns="prompts",values="min_delta")
        vals=values.apply(pd.to_numeric,errors="coerce").to_numpy()
        ax.imshow(vals,vmin=0,vmax=.8,cmap="Blues",aspect="auto")
        ax.set_facecolor("#e9e9e9")
        for i,j in np.ndindex(vals.shape):
            v=vals[i,j]
            text=f"{v:.1f}" if np.isfinite(v) else "n.r."
            ax.text(j,i,text,ha="center",va="center",color="white" if v>.50 else "#15282f")
        ax.set(title=label,xlabel="Number of prompts",xticks=range(3),xticklabels=values.columns,
               yticks=range(3),yticklabels=values.index)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0].set_ylabel("Noise SD in log odds")
    fig.suptitle("Smallest tested length asymmetry reaching 90% accuracy",fontsize=11)
    save(fig,"readout_budget")


def dynamics():
    df=pd.read_csv(TABLES/"optimizer_steps.csv").query("delta>0")
    fig,axes=plt.subplots(1,2,figsize=(7.6,3.15),layout="constrained",sharey=True)
    for ax,kind,label in zip(axes,("sgd","adamw"),("SGD","AdamW")):
        format_axes(ax)
        for j,(arm,name,color) in enumerate(zip(ARMS,NAMES,COLORS)):
            group=df.query("optimizer==@kind and arm==@arm")
            # One median per independent item across both asymmetries and assignments.
            per=group.groupby(["steps","seed"]).relative_error.median().unstack()
            x=np.arange(2)+(j-1)*.15
            ax.plot(x,100*per.median(axis=1),"o-",ms=4,lw=1.1,color=color,label=name)
            for z in per.columns:
                ax.scatter(x,100*per[z],s=7,alpha=.45,color=color)
        ax.set(yscale="log",xticks=[0,1],xticklabels=["1","3"],xlabel="Training steps",title=label,xlim=(-.38,1.38))
    axes[0].set_ylabel("Relative vector error (%)")
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle("Predicting the rule contrast from the initial update",fontsize=11)
    save(fig,"optimizer_steps")


if __name__=="__main__":
    plt.rcParams.update({"font.size":9,"axes.titlesize":10,"pdf.fonttype":42})
    budgets()
    dynamics()

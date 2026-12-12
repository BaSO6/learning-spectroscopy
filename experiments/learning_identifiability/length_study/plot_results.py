"""Publication-sized vector figures from archived measurements."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parent
FIG=ROOT/"figures"
TABLES=ROOT/"tables"
ARMS=("untouched","task_only","structured")
NAMES=("Untouched","Task-only","Structured")
COLORS=("#454b52","#386db3","#008678")


def save(fig,stem):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG/f"{stem}.pdf",bbox_inches="tight")
    fig.savefig(FIG/f"{stem}.png",bbox_inches="tight",dpi=180)
    plt.close(fig)


def format_axes(ax):
    ax.spines[["right","top"]].set_visible(False)
    ax.grid(axis="y",color="#dfe5e7",lw=.6,zorder=0)
    ax.set_axisbelow(True)


def curves():
    raw=pd.read_csv(TABLES/"geometry.csv")
    sensitivity=pd.read_csv(TABLES/"sensitivity.csv")
    main=sensitivity.query("prob_bits==0 and noise_sd==0.005 and prompts==6")
    fig,axes=plt.subplots(1,2,figsize=(8.5,3.35),layout="constrained")
    for ax in axes:
        format_axes(ax)
    a,b=axes
    for arm,name,color in zip(ARMS,NAMES,COLORS):
        table=raw.query("arm==@arm").groupby("delta")[["pred_norm","actual_norm"]].mean()
        a.plot(table.index,table.pred_norm,lw=1.35,color=color)
        a.plot(table.index,table.actual_norm,marker="o",ls="",mfc="white",mec=color,markersize=4)
        trial=main.query("arm==@arm").sort_values("delta")
        b.plot(trial.delta,trial.balanced_accuracy*100,marker="o",markersize=3,color=color,label=name)
        b.fill_between(trial.delta,100*trial.ci_low,100*trial.ci_high,color=color,alpha=.10)
    for ax,title in zip(axes,("Response distance after one SGD step","Identification with fixed readout noise")):
        ax.set(xlabel="Length asymmetry δ",xticks=np.arange(0,.81,.2),title=title)
    a.set(ylabel="L2 distance in diagnostic log odds")
    a.legend(handles=[Line2D([],[],color="#333",lw=1.35,label="Tangent prediction"),
                      Line2D([],[],color="#333",mfc="white",marker="o",ls="",label="Measured")],frameon=False,loc="upper left")
    b.axhline(90,color="#777",lw=1,linestyle="--")
    b.set(ylabel="Balanced accuracy (%)",ylim=(48,102))
    b.legend(frameon=False,loc="lower right")
    save(fig,"length_and_threshold")


def transfer():
    fig,axes=plt.subplots(1,2,figsize=(8.2,3.25),layout="constrained",sharey=True)
    for ax,base,title in zip(axes,[ROOT,ROOT/"answer_first"],["Shared opening words","Answer in the first two tokens"]):
        format_axes(ax)
        df=pd.read_csv(base/"tables"/"transfer_summary.csv")
        for j,(metric,color,label) in enumerate([("norm","#969fa7","Magnitude"),("raw","#4d79aa","Raw vector"),("direction","#008678","Unit direction")]):
            sub=df.query("mode=='opposite' and metric==@metric").set_index("target").loc[["sgd","adamw"]]
            x=np.arange(2)+(j-1)*.22
            vals=sub.accuracy.values*100
            ax.bar(x,vals,width=.2,color=color,label=label)
            ax.errorbar(x,vals,yerr=[np.maximum(0,vals-100*sub.ci_low.values),np.maximum(0,100*sub.ci_high.values-vals)],fmt="none",ecolor="#373b40",lw=.75,capsize=2)
        ax.axhline(50,lw=.8,ls="--",color="#555")
        ax.set(xticks=[0,1],xticklabels=["AdamW → SGD","SGD → AdamW"],title=title,ylim=(0,106))
        ax.set_xlabel("Reference → hidden optimizer")
    axes[0].set_ylabel("Normalization rule accuracy (%)")
    axes[1].legend(frameon=False,ncol=3,loc="lower center",bbox_to_anchor=(0.0,-.42),fontsize=8)
    save(fig,"blind_transfer")


if __name__=="__main__":
    plt.rcParams.update({"font.size":9,"axes.titlesize":10,"pdf.fonttype":42,"ps.fonttype":42})
    curves()
    transfer()

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
from protocol import ROOT,DATA,ARMS,features,load
NAMES=('Untouched','Task-only','Structured')
COLORS=('#365e92','#b05b2d','#0c7a70')
def main():
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    summary=load(ROOT/'summary.json')
    fig,axs=plt.subplots(1,3,figsize=(8.5,2.95),sharex=True,sharey=True)
    for ax,arm,name in zip(axs,ARMS,NAMES):
        grid=load(DATA/'scores'/arm/'0.json')['credit_grid']
        z=np.array(grid['x'])
        for u,c in zip((-.8,0,.8),COLORS):
            sel=np.isclose(z[:,1],u)
            ax.plot(z[sel,0],np.array(grid['true'])[sel],color=c,lw=2,label=f'u = {u:g}')
            ax.plot(z[sel,0],np.array(grid['pred'])[sel],color=c,ls=':',lw=2)
            ax.scatter(z[sel,0][::4],np.array(grid['pred'])[sel][::4],marker='o',s=11,facecolors='white',edgecolors=c,linewidth=.8,zorder=3)
        ax.set_title(name);ax.set_xlabel('Digit agreement, r')
    axs[0].set_ylabel('Terminal credit')
    axs[0].legend(loc='upper left',frameon=False,fontsize=7)
    fig.text(.5,.012,'Solid line: sealed law     Dotted line and open circles: frozen estimate',ha='center')
    fig.tight_layout(rect=(0,.06,1,1))
    fig.savefig(ROOT/'credit_recovery.pdf');plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(7.2,3.3),sharex=True)
    for arm,name,col in zip(ARMS,NAMES,COLORS):
        for j,(ax,stat) in enumerate(zip(axs,('displacement','rel'))):
            for method,ls in [('recovered','-'),('linear','--')]:
                vals=summary['arms'][arm]['methods'][method]['curve']
                ax.plot(range(1,17),[v[stat]*100 for v in vals],color=col,ls=ls,lw=1.7,label=name if method=='recovered' else None)
            ax.set_yscale('log');ax.set_xticks([1,4,8,12,16]);ax.set_xlabel('Online training step')
    for ax in axs:
        ax.set_ylim(1,100)
        ax.set_yticks([1,2,5,10,20,50,100], labels=['1','2','5','10','20','50','100'])
        ax.yaxis.set_minor_formatter(NullFormatter())
    axs[0].set_ylabel('Relative error (%)')
    axs[0].set_title('Active parameter displacement');axs[1].set_title('Held-out diagnostic change')
    axs[0].legend(frameon=False,fontsize=7)
    fig.text(.5,.014,'Solid: recovered credit and momentum     Dashed: linear credit at the same momentum',ha='center')
    fig.tight_layout(rect=(0,.07,1,1))
    fig.savefig(ROOT/'autonomous_trajectory.pdf');plt.close(fig)
if __name__=='__main__':main()

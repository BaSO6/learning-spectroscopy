from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
fig,axes=plt.subplots(1,2,figsize=(11.7,4.4),sharey=True,layout='constrained')
locations=[('.', 'First holdout'),('one_nat','Rescaled target'),('panels','Expanded corpus'),('adaptive','Base-specific'),('replication','40-seed repeat')]
markers=[('E','#006b65','E, joint data selection','o'),('best','#755894','Strongest A–D','s')]
for ax,t,title in zip(axes,['0','64'],['Immediately after the credit update','After 64 ordinary learning steps']):
    for i,(sub,name) in enumerate(locations):
        src=ROOT/sub/'summary.json'
        if not src.exists():continue
        a=json.loads(src.read_text())['arms']
        keys=['E',max(list('ABCD'),key=lambda k:a[k][t]['mean']['all']['native'])]
        for k,(lab,color,legend,mark),dx in zip(keys,markers,[-.11,.11]):
            vals=[rec['all']['native'] for rec in a[k][t]['seeds'].values()]
            ax.scatter(i+dx,100*np.mean(vals),color=color,marker=mark,s=58,label=legend if i==0 else None,zorder=4)
            rng=np.random.default_rng(2027)
            spread=np.quantile(rng.choice(vals,(10000,len(vals))).mean(1),[.025,.975])*100
            ax.vlines(i+dx,*spread,color=color,lw=1.5,zorder=3)
            ax.hlines(spread,i+dx-.035,i+dx+.035,color=color,lw=1.1)
    ax.set_xticks(range(len(locations)),[x[1].replace(' ','\n') for x in locations])
    ax.set_title(title,fontsize=12,fontweight='bold',pad=10)
    ax.axhline(50,color='0.50',ls='--',lw=1)
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
    ax.set_ylim(40,101);ax.set_xlim(-.5,len(locations)-.5)
    plain=ROOT/'plain_controls'/'balanced40'/'summary.json'
    if plain.exists():
        baseline=json.loads(plain.read_text())['arms']['B0'][t]['seeds'].values()
        vals=[row['all']['native'] for row in baseline]
        rng=np.random.default_rng(2027)
        spread=np.quantile(rng.choice(vals,(10000,len(vals))).mean(1),[.025,.975])*100
        x=len(locations)-1+.28
        ax.scatter(x,100*np.mean(vals),marker='^',color='#aa561b',s=55,
                   label='Balanced from scratch' if t=='0' else None,zorder=4)
        ax.vlines(x,*spread,color='#aa561b',lw=1.5,zorder=3)
axes[0].set_ylabel('Full-vocabulary native generation accuracy (%)')
axes[0].legend(loc='lower left',frameon=False,fontsize=9)
fig.savefig(ROOT/'heldout_generation.png',dpi=185)

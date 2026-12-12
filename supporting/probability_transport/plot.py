import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
e=json.loads((P/'e2.json').read_text()); t=json.loads((P/'tracer/scores.json').read_text())
fig,ax=plt.subplots(1,2,figsize=(11,4.1),layout='constrained')
cols=['#284461','#bd6843','#188071']
for j,(i,label) in enumerate(((0,'No intervention forecast'),(1,'Add single K and V effects'),(2,'Three terms + propagation'))):
    scores=[r['tv'][i] for r in e['checkpoints']]
    ax[0].scatter(np.arange(1,11),scores,label=label,marker=['o','s','^'][j],s=32,color=cols[j])
ax[0].set(xlabel='Held-out weight',ylabel='Full-distribution TV error',title='Predicting target restoration',xticks=[1,2,3,4,5,6,7,8,9,10]);ax[0].legend(fontsize=8)
for i,c in enumerate(('#00786c','#ad522f')):
    for j,seed in enumerate(('173','347','619')):
        vals=np.array(t['contrasts'][seed])[1,:,i]
        ax[1].plot(range(1,5),vals,color=c,marker='o' if j==2 else None,linestyle='-' if j==2 else ':',
                   linewidth=2 if j==2 else 1.5,label=(['Direct imitation (T)','Verifier selection (V)'][i] if j==2 else None))
ax[1].axhline(.3,color='#566675',ls='--',lw=1,label='Frozen threshold')
ax[1].axhline(0,color='#aaaaaa',lw=.7)
ax[1].set(xlabel='Inference rounds',ylabel='Paired event log odds (nats)',title='Ouro on held-out wording',xticks=[1,2,3,4]);ax[1].legend(fontsize=8)
for a in ax:
    a.spines[['top','right']].set_visible(False);a.grid(axis='y',alpha=.16);a.set_axisbelow(True)
fig.savefig(P/'probability_transport.png',dpi=170)

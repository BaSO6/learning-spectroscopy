"""Plot the two confirmation seeds; values are centered within each retrieval distance."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root=Path(sys.argv[1])
settings=[('full','full','Full-trained\nFull read'),('local_block','local_block','Block-trained\nBlock read'),('local_block','full','Same block-trained weights\nFull read')]
fig,axes=plt.subplots(1,3,figsize=(8.7,4.4),sharey=True,layout="constrained")
data=[]
for trained,read,title in settings:
    surface={}
    for seed in (2201,2202):
        with (root/f'{seed}-{trained}-{read}.csv').open() as f:
            rows=[r for r in csv.DictReader(f) if r['split']=='test']
        for r in rows:
            n,d=int(r['n']),int(r['d'])
            ratio=(float(r['ij'])+float(r['ji']))/(float(r['ii'])+float(r['jj']))
            surface.setdefault((d,(n-d-2)%4),[]).append(ratio)
    ds=sorted({d for d,p in surface})
    z=np.array([[np.mean(surface[d,phase]) for phase in range(4)] for d in ds])
    data.append(z-z.mean(axis=1,keepdims=True))
for idx,(ax,z,setting) in enumerate(zip(axes,data,settings)):
    img=ax.imshow(z,vmin=-.6,vmax=.6,cmap='RdBu_r',aspect='auto',interpolation='nearest')
    ax.set_xticks(range(4));ax.set_yticks(range(len(ds)),ds)
    ax.set_title(setting[-1],fontsize=11,loc='left',fontweight='semibold',pad=10)
    ax.set_xlabel("First edited position mod 4",fontsize=9)
    ax.tick_params(labelsize=9,length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
axes[0].set_ylabel("Intervening writes",fontsize=10)
cb=fig.colorbar(img,ax=axes,shrink=.85,aspect=26,pad=.025)
cb.set_label('Neighbor influence relative to phase mean',fontsize=9)
fig.savefig(sys.argv[2],dpi=185,bbox_inches='tight',facecolor='white')

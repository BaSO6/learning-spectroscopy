import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

p=Path(__file__).resolve().parent
s=json.loads((p/'summary.json').read_text());t=json.loads((p/'transfer.json').read_text())
plt.rcParams.update({'font.sans-serif':['Hiragino Sans GB','Noto Sans CJK SC','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
fig,(a,b)=plt.subplots(1,2,figsize=(9,3.6),layout='constrained')
labels=['两处都关闭','仅前缀分块','仅查询分块','两处分块']
v=[s['all']['means'][k][0][0] for k in ('round_no_space','prefix_only','query_only','round_space')]
a.barh(labels,v,color=['#52677d','#668399','#197d73','#197d73'])
a.invert_yaxis();a.set_xlim(0,.085);a.set_xlabel('跨轮均值引起的自身影响变化 |ΔS|（Top-5）')
a.set_title('固定权重，改变分块的位置')
for i,x in enumerate(v):a.text(x+.001,i,f'{x:.3f}',va='center')
keys=['11','targetV','targetK','targetKV','shamKV']
x=np.arange(5)
for r in t:b.plot(x,[r['correct'][k] for k in keys],color='#9cabb4',alpha=.5,lw=.8)
means=[np.mean([r['correct'][k] for r in t]) for k in keys]
b.plot(x,means,'o-',color='#146356',lw=2.6)
b.set_xticks(x,['双开','恢复 V','恢复 K','恢复 KV','对照 KV'])
b.set_ylim(0,1);b.set_ylabel('正确答案概率');b.set_title('额外十份权重的局部恢复')
b.grid(axis='y',alpha=.2)
fig.savefig(p/'mechanism_effects.png',dpi=175)

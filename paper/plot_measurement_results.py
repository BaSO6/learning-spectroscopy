"""Regenerate the two main figures from the accompanying source-data tables."""
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root = Path(__file__).resolve().parent
def rows(name):
    with (root / name).open() as source:
        return list(csv.DictReader(source))

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.7,'pdf.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
                     'legend.frameon':False,'legend.fontsize':8.2})
colors = ['#38618c','#007b75','#ad5f2c']
fig, (protocol, points) = plt.subplots(1, 2, figsize=(6.35,2.72), gridspec_kw={'width_ratios':[.86,1.35]})
fig.subplots_adjust(left=.035,right=.965,top=.86,bottom=.19,wspace=.48)
protocol.axis('off')
protocol.set_title('a   Measuring the same update',loc='left',fontsize=9.2,weight='bold')
for i,(heading,detail) in enumerate([
    ('Prepare','Train copies on different sets\\nof arithmetic questions.'),
    ('Apply','Give each copy the same\\nchange in weights.'),
    ('Read','Use each copy’s calibration\\nto estimate that change.')]):
    y=.92-.34*i
    protocol.text(.02,y,heading,weight='bold',va='top',transform=protocol.transAxes)
    protocol.text(.02,y-.10,detail.replace('\\n','\n'),va='top',fontsize=8.1,transform=protocol.transAxes)
points.set_title('b   Error depends on the update source',loc='left',fontsize=9.2,weight='bold')
m=rows('receiver_comparison.csv')
names=['D0_plain','D4_prospective','D5_random_pool']
markers=['o','s','^']
for i,(rec,label) in enumerate(zip(names,['Task only','Structured','Mixed pool'])):
    yy=[100*float(next(r['relative_l2_error'] for r in m if r['receiver']==rec and r['update_source']==s)) for s in names]
    points.plot(range(3),yy,color=colors[i],marker=markers[i],lw=1.3,ms=4,label=label)
points.set_xticks(range(3),['Task only','Structured','Mixed pool'])
points.set_xlim(-.18,2.18); points.set_ylim(0,71); points.set_yticks([0,20,40,60])
points.set_xlabel('Source of the applied update');points.set_ylabel('Relative error (%)')
points.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.015),columnspacing=.65,handlelength=1,fontsize=7)
fig.savefig(root/'receiver_comparison.pdf');plt.close(fig)

grid=rows('credit_function_grid.csv')
trajectory=rows('online_rl_source_data.csv')
fig, axes=plt.subplots(1,3,figsize=(6.8,2.62))
fig.subplots_adjust(left=.084,right=.986,top=.84,bottom=.31,wspace=.57)
ax=axes[0]
for arm,color,label in zip(['untouched','task_only','structured'],colors,['Untouched','Task only','Structured']):
    line=sorted([r for r in grid if r['arm']==arm and abs(float(r['task_context']))<1e-12],key=lambda r:float(r['answer_quality']))
    xx=[float(r['answer_quality']) for r in line]
    ax.plot(xx,[float(r['recovered_credit']) for r in line],color=color,lw=1.4,label=label)
ax.plot(xx,[float(r['sealed_credit']) for r in line],'k--',lw=1.15,label='Sealed')
ax.set_xlabel('Answer quality');ax.set_ylabel('Assigned credit');ax.set_xticks([-1,0,1])
ax.legend(loc='upper left',bbox_to_anchor=(-.03,1.01),fontsize=6.5,handlelength=1.1,labelspacing=.13)
taskcolors=['#236c92','#b95b27','#368475']
for ax,unit,key in zip(axes[1:],['RMS log-odds change (nat)','Weight displacement (L2)'],['diagnostic_rms','weight_displacement_l2']):
    for task,color in zip(['Product','Difference','Complement'],taskcolors):
        series=sorted((r for r in trajectory if r['preparation']=='structured' and r['task']==task and r['comparison']=='recovered'),key=lambda r:int(r['step']))
        for typ in ['true','tested']:
            y=[0]+[float(r[typ+'_'+key]) for r in series]
            ax.plot(range(17),y,color=color,lw=1.3,ls='-' if typ=='true' else ':',marker=None if typ=='true' else 'o',ms=2.8,mfc='white',mew=.7)
    ax.set_xlabel('Training update');ax.set_ylabel(unit);ax.set_xticks([0,8,16]);ax.ticklabel_format(axis='y',style='plain',useOffset=False)
for ax,title in zip(axes,['a   Inferred credit','b   Diagnostic odds','c   Active weights']):
    ax.set_title(title,loc='left',fontsize=9.3,weight='bold')
handles=[Line2D([],[],color=c,lw=2,label=t) for c,t in zip(taskcolors,['Product','Difference','Complement'])]
handles += [Line2D([],[],color='black',label='Sealed trainer'),Line2D([],[],color='black',ls=':',marker='o',mfc='white',ms=3,label='Recovered trainer')]
fig.legend(handles=handles,loc='lower center',ncol=5,columnspacing=1.1,handlelength=1.3,fontsize=7.4,bbox_to_anchor=(.51,.006))
fig.savefig(root/'online_rl_rule_and_trajectories.pdf');plt.close(fig)

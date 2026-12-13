"""Reproduce paired summaries from the archived observations. Requires scipy and numpy."""
from pathlib import Path
import csv, json
import scipy.stats as st
import numpy as np
root=Path(__file__).resolve().parent
rows=[]
def paired(name,a,b):
    a,b=np.array(a),np.array(b)
    d=a-b
    n=len(d)
    t,p=st.ttest_rel(a,b,alternative='two-sided')
    lo,hi=st.t.interval(.95,n-1,loc=d.mean(),scale=st.sem(d))
    row=[name,n,a.mean(),b.mean(),d.mean(),lo,hi,t,n-1,p]
    print(name,*(f'{v:.7g}' for v in row[1:]))
    rows.append(row)
csvrows=list(csv.DictReader((root/'paired/data/Supplementary_Table_20.csv').open()))[:6]
def values(key):return np.array([float(x[key]) for x in csvrows])
paired('Ouro RMSE structured - matched',values('structured_rmse'),values('matched_rmse'))
paired('Ouro pooled (pp) structured - matched',values('structured_full_pct'),values('matched_full_pct'))
data=list(csv.DictReader((root/'paired/final_validation_20261212/online_report/B_task.csv').open()))
def task_means(s):
    return [100*np.mean([float(x['error_l2'])/float(x['true_l2']) for x in data if x['seed']==r['ouro_seed'] and x['step']=='16' and x['receiver']=='untouched' and x['source']==s]) for r in csvrows]
paired('Ouro equal task (pp) structured - matched',task_means('structured_full'),task_means('matched_full'))
paired('Ouro pooled (pp) full - additive',values('structured_full_pct'),values('structured_additive_pct'))
paired('Qwen pooled (pp) structured - matched',values('qwen_structured_pct'),values('qwen_matched_pct'))
print('Qwen sign test',st.binomtest(sum(values('qwen_structured_pct')>values('qwen_matched_pct')),6,.5,alternative='two-sided').pvalue)
data=sum([json.loads(f.read_text())['records'] for f in sorted((root/'confirmation/out').glob('e1b_confirm_b*.json'))],[])
def block(arm,est='ad_chord_gn',metric='pooled_r3'):
    z=sorted([x for x in data if x['arm']==arm and x['estimator']==est],key=lambda x:x['seed'])
    assert len(z)==8 and len(set(x['seed'] for x in z))==8
    for y in z:
        assert len(y['streams'])==3 and abs(y[metric]-np.mean([v[metric] for v in y['streams']]))<1e-8
    return [100*x[metric] for x in z]
paired('Autonomous (pp) structured iterative - matched linear',block('structured'),block('matched','orig_linear'))
paired('Fixed (pp) structured iterative - task-only iterative',block('structured',metric='pooled_r2'),block('task_only',metric='pooled_r2'))
paired('Autonomous (pp) structured iterative - task-only iterative',block('structured'),block('task_only'))
print('Huginn sign test, equal budget, 5 positives per supporting/huginn_evidence/results.md',st.binomtest(5,5,.5,alternative='greater').pvalue)
d=json.loads((root/'base/experiments/revision_audit_20261206/results/rev5_multiseed_table1_all_arms.json').read_text())['raw']
for arm in ['D0_compute_matched','D4_prospective']:
    for metric in ['param_R2','rel_l2_err']:
        a=np.array([[r[metric] for r in x] for x in d[arm].values()])
        assert a.shape==(3,3)
        print(arm,metric,'task-only source, 3-source average: means and SD with divisor n',[(x.mean().item(),x.std(ddof=0).item()) for x in (a[0],a.mean(axis=0))])
with (root/'paired_contrasts.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow('contrast n first_mean second_mean paired_mean lower_95 upper_95 t df two_sided_unadjusted_p'.split());w.writerows(rows)

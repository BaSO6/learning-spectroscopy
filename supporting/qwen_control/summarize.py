"""Verify unrenormalized Top-20 statistics and write separate natural and counterexample tables."""
from pathlib import Path
import csv,gzip,json
from statistics import mean
P=Path(__file__).resolve().parent/'results'; T=.023815090766599087

def summarize():
    out=json.loads((P/'summary.json').read_text()); tabs={'natural':[],'matched':[]}; audit={}
    for k,stats in out.items():
        with gzip.open(P/f'{k}_top20.json.gz','rt') as f: rows=json.load(f)
        assert len(rows)==64 and len(set(r['index'] for r in rows))==64
        c=[];blind=[];full_err=0
        for r in rows:
            low=high=0.; pterms=[]
            for sign,cond,lab in [(1,'a','a'),(-1,'b','a'),(1,'b','b'),(-1,'a','b')]:
                d=r['q'][cond];p=dict(zip(d['top20_ids'],d['top20_p']));assert len(p)==20 and sorted(p.values(),reverse=True)==d['top20_p']
                v=d['p'][lab];yl=r['ids'][lab]; u=max(0.,min(d['top20_p'][-1],1.-sum(d['top20_p']))); interval=(p[yl],p[yl]) if yl in p else (0.,u)
                full_err=max(full_err,interval[0]-v,v-interval[1]);pterms.append(sign*v*.5)
                low+=.5*sign*interval[0 if sign>0 else 1];high+=.5*sign*interval[1 if sign>0 else 0]
            c.append(sum(pterms));blind.append((low,high))
        assert full_err<=2e-6 and abs(mean(c)-stats['C'])<1e-9 and abs(mean(z[0] for z in blind)-stats['C_lo'])<1e-9 and abs(mean(z[1] for z in blind)-stats['C_hi'])<1e-9
        tab=tabs['natural' if k.startswith('natural') else 'matched'];tab.append(dict(run=k,seed=stats['seed'],lr=stats['lr'],C_lo=stats['C_lo'],C_hi=stats['C_hi'],threshold=T,decision=stats['rule'],p_clean=stats['p_new_clean'],acc_clean=stats['acc_clean'],D_swap=stats['D_swap']))
        audit[k]=dict(n=64,blackbox_queries=384,full_labels_outside_interval_max=full_err,n_above_threshold_querywise=sum(x[0]>T for x in blind),n_below_threshold_querywise=sum(x[1]<T for x in blind))
    assert len(tabs['natural'])==3 and len(tabs['matched'])==2
    for k,vs in tabs.items():
        with (P/f'{k}.csv').open('w',newline='') as f:wr=csv.DictWriter(f,fieldnames=vs[0]);wr.writeheader();wr.writerows(vs)
    (P/'validation.json').write_text(json.dumps(audit,indent=2))
if __name__=='__main__':summarize()

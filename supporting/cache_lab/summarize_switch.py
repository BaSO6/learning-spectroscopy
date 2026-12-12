"""Paired switch contrasts on the native and altered runs, including distance and slot."""
import csv
from collections import defaultdict
import gzip
from pathlib import Path


def aggregate(path):
    g=defaultdict(lambda:[0,0.,0.,0,0.])
    with gzip.open(path,'rt') as f:
        for r in csv.DictReader(f):
            k=(r['run_id'],r['d'],r['M'],r['similar'],r['query'],r['slot'])
            a=g[k]; p=[float(r[f'p{i}']) for i in range(16)]; y=int(r['correct']); a[0]+=1; a[1]+=p[y]; a[3]+=p.index(max(p))==y
            if r['slot']!='neutral': a[2]+=p[int(r[r['slot']])]
            a[4]+=p[int(r['old'] if r['query']=='new' else r['new'])]
    return g


def main():
    here=Path(__file__).parent; source=here/'switch'; native=aggregate(here/'results'/'responses.csv.gz'); switched=aggregate(source/'responses.csv.gz')
    operators={r['run_id']:r for r in csv.DictReader((source/'models.csv').open())}
    with gzip.open(source/'contrasts_by_cell.csv.gz','wt',newline='') as f:
        w=csv.writer(f); w.writerow(['run_id','trained_mechanism','eval_operator','seed','d','M','similar','query','slot','n','native_p_correct','switched_p_correct','delta_p_correct','delta_p_slot','delta_acc','delta_p_other_version'])
        for (rid,*dims),alter in switched.items():
            spec=operators[rid]; base=native[(spec['training_parent'],*dims)]; n=alter[0]; assert n==base[0]; delta=[(alter[i]-base[i])/n for i in range(1,5)]
            w.writerow([rid,*[spec[k] for k in ('trained_mechanism','eval_operator','seed')],*dims,n,base[1]/n,alter[1]/n,delta[0],delta[1] if dims[-1]!='neutral' else '',delta[2],delta[3]])

if __name__=='__main__': main()

"""Validate row cardinality, labels, probability simplexes and paired inputs."""
import csv
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import sys


def validate(path,questions):
    expected={r['run_id'] for r in csv.DictReader((path/'models.csv').open())}
    totals=Counter(); correct=Counter(); seen=set(); maxerr=0.; last=None
    with gzip.open(path/'responses.csv.gz','rt') as f:
        for row in csv.DictReader(f):
            run=row['run_id']; case=questions[row['case_id']]
            if run!=last and last is not None:
                assert len(seen)==8*len(questions); seen=set()
            last=run; key=(case['case_id'],row['query'],row['slot']); assert key not in seen; seen.add(key)
            for col in ('d','M','similar','phase','old','new','foil'):
                assert int(row[col])==case[col]
            y=int(row['correct']); assert row['split']==case['split'] and y==case[row['query']]
            p=[float(row[f'p{i}']) for i in range(16)]; assert all(math.isfinite(v) and 0<=v<=1 for v in p); maxerr=max(maxerr,abs(sum(p)-1)); totals[run]+=1; correct[run]+=p.index(max(p))==y
    assert len(seen)==8*len(questions) and set(totals)==expected and set(totals.values())=={8*len(questions)} and maxerr<1e-5
    for run in expected:
        a=json.loads((path/'runs'/f'{run}.json').read_text()); assert abs(correct[run]/totals[run]-a['eval_acc'])<1e-5
    return dict(models=len(totals),prefixes=len(questions),responses=sum(totals.values()),max_abs_simplex_error=maxerr)

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    with gzip.open(root/'results'/'eval_prefixes.jsonl.gz','rt') as f:
        questions={row['case_id']:row for line in f for row in [json.loads(line)]}
    for folder in sys.argv[1:] or ['results']:
        path=root/folder; audit=validate(path,questions); (path/'validation.json').write_text(json.dumps(audit,indent=2)); print(folder,audit)

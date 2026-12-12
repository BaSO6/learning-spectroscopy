"""Apply the original estimator and rejection rule to positive-denominator cell observations."""
import csv
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np
HERE=Path(__file__).resolve().parent
ORIGINAL=Path(os.environ.get('POSITION_CONFIRMATION',str(HERE.parent/'position_confirmation')))
sys.path.insert(0,str(ORIGINAL)); from reference.infer import fit,unpack

def estimate(records):
    grouped=defaultdict(list)
    for r in records:grouped[r['split'],int(r['d'])].append(r)
    observed=[]; missing={'fit':0,'test':0}; coverage_ok=True
    for (sp,d),parts in grouped.items():
        kept=[p for p in parts if float(p['ii'])+float(p['jj'])>0]; missing[sp]+=len(parts)-len(kept); observed.extend(kept)
        if len(kept)<(6 if sp=='fit' else 4):coverage_ok=False
    base=dict(missing_fit=missing['fit'],missing_test=missing['test'],accepted=False,configs=[],heldout_r2=None,fit_r2=None)
    if not coverage_ok:return dict(base,reason='insufficient_positive_denominators')
    for sp in ('fit','test'):
        _,_,y=unpack([r for r in observed if r['split']==sp]);
        if np.dot(y,y)<1e-24:return dict(base,reason='no_within_distance_variation')
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'anonymous.csv'
        with p.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=observed[0]);w.writeheader();w.writerows(observed)
        solved=fit(p)
    accepted=min(solved['heldout_r2'])>=.10
    return dict(base,accepted=accepted,reason='accepted' if accepted else 'performance_below_threshold',configs=solved['configs'],heldout_r2=solved['heldout_r2'],fit_r2=solved['fit_r2'])

def main():
    rows=[]
    for p in sorted((HERE/'records').glob('*.csv')):
        groups=defaultdict(list)
        with p.open() as f:
            for r in csv.DictReader(f):groups[r['channel'],int(r['budget'])].append(r)
        assert len(groups)==6
        for (chan,k),recs in groups.items():
            assert len(recs)==109
            rows.append(dict(run=p.stem,channel=chan,per_cell=k,queries=109*6*k,**estimate(recs)))
    assert len(rows)==60
    (HERE/'anonymous_estimates.json').write_text(json.dumps(rows,indent=2))
    lookup={s['endpoint']:s for s in json.loads((ORIGINAL/'sealed_manifest.json').read_text())['truth']}
    stat=[];keys=['pos_exact_unique','pos_accept_ambiguous_contains_truth','pos_wrong','pos_reject','neg_wrong_accept','neg_reject']
    for ch in ('probability','greedy'):
        for k in (4,12,48):
            cells={key:0 for key in keys};reasons=defaultdict(int)
            for r in rows:
                if (r['channel'],r['per_cell'])!=(ch,k):continue
                g=lookup[r['run']];pos=g['mode'] in ('gated','selected','mean');true=[g['spans'][0],g['window'],g['phase']] if pos else None
                if not pos:key='neg_wrong_accept' if r['accepted'] else 'neg_reject'
                elif not r['accepted']:key='pos_reject'
                elif r['configs']==[true]:key='pos_exact_unique'
                elif true in r['configs']:key='pos_accept_ambiguous_contains_truth'
                else:key='pos_wrong'
                r.update(true=true if pos else None,truth_mode=g['mode'],outcome=key);cells[key]+=1;reasons[r['reason']]+=1
            s=dict(channel=ch,per_cell=k,queries=109*6*k,**cells,reason_counts=dict(reasons));stat.append(s);print(s,flush=True)
    (HERE/'results.json').write_text(json.dumps({'table':stat,'all_runs':rows},indent=2));
    with (HERE/'table.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['channel','per_cell','queries',*keys]);w.writeheader();w.writerows([{k:v for k,v in r.items() if k!='reason_counts'} for r in stat])
if __name__=='__main__':main()

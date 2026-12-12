"""Frozen predictions and test endpoints, stdlib only."""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys

FAMILIES=('mha','gqa','mqa','mla','dsa','csa','window')
DEV={1171,2393}
HOLD={3529,4787}
CASES=['crowd0_comp0_recent0','crowd0_comp4_recent0','crowd1_comp0_recent0','crowd0_comp0_recent1']
NEW='crowd1_comp4_recent0'


def features(cells):
    return [cells[k][m] for k in CASES for m in ('acc','switch_V')]


def kind(f):
    return f if f in ('csa','window') else 'other'


def main(out):
    rows=[json.loads(p.read_text()) for f in FAMILIES for p in out.glob(f+'_*.json')]
    assert len(rows)==28
    centers={f:[mean(col) for col in zip(*(features(r['cells']) for r in rows
                                             if r['seed'] in DEV and r['family']==f))]
             for f in FAMILIES}
    results=[]
    for r in rows:
        if r['seed'] not in HOLD:
            continue
        key=hashlib.sha256(('anon-attention-431'+r['name']).encode()).hexdigest()[:10]
        cells=r['cells']
        # Only extract disclosed condition scores before looking at withheld cell.
        v=features(cells)
        predicted_family=min(centers,key=lambda f:math.dist(centers[f],v))
        low0,low4,high0=[cells[k]['switch_V'] for k in CASES[:3]]
        results.append(dict(endpoint=key,observed=v,predicted_family=predicted_family,
                            predicted_V=low4+high0-low0,baseline_V=low0))
    results.sort(key=lambda v:v['endpoint'])
    (out.parent/'locked_predictions.json').write_text(json.dumps(results,indent=2))
    lookup={hashlib.sha256(('anon-attention-431'+r['name']).encode()).hexdigest()[:10]:r for r in rows}
    revealed=[]
    for pred in results:
        r=lookup[pred['endpoint']]
        actual=r['cells'][NEW]
        rec={**pred, 'family':r['family'],'seed':r['seed'],'actual_V':actual['switch_V'],
             'new_accuracy':actual['acc'],'new_cell':actual,
             'new_recent_V':r['cells']['crowd1_comp4_recent1']['switch_V'],
             'abs_error':abs(actual['switch_V']-pred['predicted_V']),
             'baseline_error':abs(actual['switch_V']-pred['baseline_V']),
             'ablations':r['ablations']}
        revealed.append(rec)
    per_family={}
    for f in FAMILIES:
        group=[r for r in revealed if r['family']==f]
        per_family[f]=dict(
            params=next(r['parameters'] for r in rows if r['family']==f),
            true_vs_guessed=[(r['seed'],r['predicted_family']) for r in group],
            accuracy=mean(r['new_accuracy'] for r in group),
            old_V=mean(r['actual_V'] for r in group), recent_V=mean(r['new_recent_V'] for r in group),
            additive_MAE=mean(r['abs_error'] for r in group),baseline_MAE=mean(r['baseline_error'] for r in group),
            ablation_V={m:mean(r['ablations'][m]['switch_V'] for r in group) for m in group[0]['ablations']})
    summ=dict(rows=revealed,per_family=per_family,correct=sum(r['family']==r['predicted_family'] for r in revealed),
              coarse_correct=sum(kind(r['family'])==kind(r['predicted_family']) for r in revealed),
              additive_MAE=mean(r['abs_error'] for r in revealed),baseline_MAE=mean(r['baseline_error'] for r in revealed),
              equality=json.loads((out/'equivalence.json').read_text()))
    (out.parent/'summary.json').write_text(json.dumps(summ,indent=2))
    for f,v in per_family.items():
        print(f,v)
    print(summ['correct'],summ['coarse_correct'],summ['additive_MAE'],summ['baseline_MAE'],summ['equality'])
    for r in revealed:
        if r['family'] in ('csa','dsa'):
            print(r['family'],r['seed'],r['new_cell'])


if __name__=='__main__':
    main(Path(sys.argv[1]))

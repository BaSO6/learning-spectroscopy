"""Frozen held-out metrics; training and outcome generation live outside this module."""
import json
import re
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr


def read_rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def bins(rho, cos):
    size = 'small' if rho < .15 else 'medium' if rho < .55 else 'large'
    direction = 'aligned' if cos >= .95 else 'tilted' if cos >= .5 else 'divergent'
    return f'change {size}, direction {direction}.'


def validate_predictions(preds, target_ids):
    by_id = {p['id']: p for p in preds}
    assert len(by_id) == len(preds) and set(by_id) == set(target_ids)
    for p in preds:
        assert type(p['abstain']) is bool and isinstance(p['report'], str)
        assert len(p['d_only']) == 2 and len(p['train_mean']) == 2
        for key in ['rho_interval','cosine_interval']:
            lo, hi = p[key]
            assert lo <= hi and np.isfinite([lo,hi]).all()
        assert np.isfinite([p['rho'],p['cosine'], *p['d_only'], *p['train_mean']]).all()
    return by_id


def mean(x):
    return float(np.mean(x)) if len(x) else None


def corr(x, y, rank):
    if len(x) < 2 or min(np.std(x),np.std(y)) < 1e-10:
        return None
    return float(spearmanr(x,y).statistic if rank else np.corrcoef(x,y)[0,1])


def enrich(truth, preds):
    mapped = validate_predictions(preds, [v['id'] for v in truth])
    assert len(mapped) == len(truth)
    out = []
    pattern = re.compile(r'change (?:small|medium|large), direction (?:aligned|tilted|divergent)\.')
    for t in truth:
        p = mapped[t['id']]
        assert t['arm'] == p['arm']
        q = dict(t, p=p)
        q['sem'] = bins(t['rho'], t['cosine'])
        q['valid_report'] = bool(pattern.fullmatch(p['report']))
        q['report_ok'] = p['report'] == q['sem']
        out.append(q)
    return out


def group_metric(rows):
    d = {'n': len(rows)}
    p = [r['p'] for r in rows]
    accepts = np.array([not x['abstain'] for x in p], dtype=bool)
    correct = np.array([r['report_ok'] for r in rows], dtype=bool)
    d.update(accept_rate=mean(accepts), report_accuracy=mean(correct),
             report_invalid_rate=mean([not r['valid_report'] for r in rows]),
             accepted_semantic_risk=mean(~correct[accepts]), rejected_semantic_risk=mean(~correct[~accepts]))
    for i, key in enumerate(['rho','cosine']):
        y = np.array([r[key] for r in rows])
        yp = np.array([x[key] for x in p])
        err = abs(yp-y)
        lows, highs = np.array([x[key+'_interval'] for x in p]).T
        d[key] = {'mae':mean(err),'rmse':float(np.sqrt(np.mean(err**2))), 'median_ae':float(np.median(err)),
                  'pearson':corr(y,yp,False),'spearman':corr(y,yp,True),
                  'd_only_mae':mean(abs(np.array([x['d_only'][i] for x in p])-y)),
                  'train_mean_mae':mean(abs(np.array([x['train_mean'][i] for x in p])-y)),
                  'interval_coverage':mean((lows <= y)&(highs >= y)), 'interval_width':mean(highs-lows),
                  'accepted_mae':mean(err[accepts]), 'rejected_mae':mean(err[~accepts])}
    d['d_only_semantic_accuracy'] = mean([bins(*x['d_only']) == r['sem'] for r,x in zip(rows,p)])
    return d


def grouped(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(str(r[k]) for k in keys)].append(r)
    return {'|'.join(k): group_metric(v) for k,v in sorted(groups.items())}


def crossed_ci(rows, reps=2000):
    """Crossed-cluster percentile CI of paired gains per arm and descriptive differences."""
    inits = sorted(set(r['init'] for r in rows))
    eps = sorted(set(r['episode'] for r in rows))
    cells = defaultdict(list)
    for r in rows:
        p = r['p']
        gains = [abs(p['d_only'][i]-r[k])-abs(p[k]-r[k]) for i,k in enumerate(['rho','cosine'])]
        cells[r['init'],r['episode']].append([*gains, float(r['report_ok']), float(not p['abstain'])])
    assert len(set(map(len,cells.values()))) == 1 and len(cells)==len(inits)*len(eps)
    grid=np.array([[np.mean(cells[i,e],axis=0) for e in eps] for i in inits])
    rng=np.random.default_rng(831097)
    ii=rng.integers(len(inits),size=(reps,len(inits))); ee=rng.integers(len(eps),size=(reps,len(eps)))
    sample=grid[ii[:,:,None],ee[:,None,:]].mean(axis=(1,2))
    stats=np.vstack((grid.mean(axis=(0,1)),np.quantile(sample,[.025,.975],axis=0))).T
    return {k:{'mean':float(v[0]),'ci95':[float(v[1]),float(v[2])]} for k,v in zip(
        ['rho_mae_gain_vs_d_only','cosine_mae_gain_vs_d_only','semantic_accuracy','accept_rate'],stats)}


def summarize(rows):
    main=[r for r in rows if any(r['d'])]
    out={'all_by_arm':grouped(rows,['arm']),'nonidentity_by_arm':grouped(main,['arm']),
         'split':grouped(rows,['arm','split']),'by_law':grouped(main,['arm','law']),
         'by_law_and_split':grouped(main,['arm','law','split']),
         'by_descriptor':grouped(rows,['arm','query']),'by_law_descriptor':grouped(rows,['arm','law','query']),
         'nonidentity_ci':{}, 'strata':{}}
    for arm in sorted(set(r['arm'] for r in rows)):
        a=[r for r in rows if r['arm']==arm]
        m=[r for r in a if any(r['d'])]
        out['nonidentity_ci'][arm]=crossed_ci(m)
        for split in sorted(set(r['split'] for r in m)):
            out['nonidentity_ci'][arm+'|'+split]=crossed_ci([r for r in m if r['split']==split])
        for name,group in [('exact_identity',[r for r in a if not any(r['d'])]),
                           ('material_response_rho_ge_.15',[r for r in m if r['rho']>=.15]),
                           ('nonidentity_dedup_equiv',[r for r in m if not r['equiv_copy']])]:
            if group: out['strata'][arm+'|'+name]=group_metric(group)
    return out

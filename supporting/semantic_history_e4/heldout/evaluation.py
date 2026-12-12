"""Additional signature, collision, coverage, and exact-control diagnostics."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from score import bins, crossed_ci, enrich, group_metric, grouped, mean, read_rows, summarize

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def pack(values):
    return {'n':len(values),'mean':mean(values),'max':float(np.max(values)) if len(values) else None}


def signature_groups(rows, predictions):
    by_id={p['id']:p for p in predictions}
    assert set(by_id)=={r['id'] for r in rows}
    enriched=[]
    for r in rows:
        p=by_id[r['id']]
        assert p['arm']==r['arm'] and np.isfinite([p['rho'],p['cosine'],*p['d_only']]).all()
        enriched.append(dict(r,p=p,report_ok=bins(p['rho'],p['cosine'])==bins(r['rho'],r['cosine'])))
    def metrics(items):
        out={'n':len(items),'binned_point_accuracy':mean([r['report_ok'] for r in items]),
             'd_only_binned_accuracy':mean([bins(*r['p']['d_only'])==bins(r['rho'],r['cosine']) for r in items])}
        for i,k in enumerate(['rho','cosine']):
            err=[abs(r['p'][k]-r[k]) for r in items]
            base=[abs(r['p']['d_only'][i]-r[k]) for r in items]
            out[k]={'mae':mean(err),'d_only_mae':mean(base),'paired_gain':mean(np.array(base)-err),
                    'rmse':float(np.sqrt(np.mean(np.square(err))))}
        return out
    groups=defaultdict(list)
    for r in enriched:
        if r['d'] is not None and not any(r['d']):
            key='identity'
        else:
            key=r['split']
        for label in [key,key+'|'+r['law'],key+'|'+r['query']]:
            groups[r['arm']+'|'+label].append(r)
    out={k:metrics(v) for k,v in groups.items()}
    # Third/fourth CI fields are unused; only committed continuous prediction errors are reported.
    ci={}
    for k,v in groups.items():
        if k.count('|')==1:
            aug=[dict(t,p=dict(t['p'],abstain=False)) for t in v]
            ci[k]={a:b for a,b in crossed_ci(aug).items() if '_mae_gain_' in a}
    return enriched, {'groups':out,'crossed_ci':ci}


def collisions(rows):
    from cases import EQUIVALENTS,TWINS
    groups=defaultdict(dict)
    for r in rows:
        groups[r['init'],r['episode'],r['arm'],r['query']][r['law']]=r
    out={}
    def eq(a,b):
        return a['theta_sha256']==b['theta_sha256']
    def compare(grouped_pairs):
        a=[x[0] for x in grouped_pairs]; b=[x[1] for x in grouped_pairs]
        out={'pairs':len(a),'exact_same_factual_endpoint':sum(eq(x,y) for x,y in zip(a,b)),
             'exact_same_counterfactual_displacement': sum(x['counterfactual_update_sha256']==y['counterfactual_update_sha256'] for x,y in zip(a,b)),
             'rho_gap':pack([abs(x['rho']-y['rho']) for x,y in zip(a,b)]),
             'cosine_gap':pack([abs(x['cosine']-y['cosine']) for x,y in zip(a,b)]),
             'semantic_disagreement':mean([bins(x['rho'],x['cosine'])!=bins(y['rho'],y['cosine']) for x,y in zip(a,b)])}
        assert out['exact_same_factual_endpoint']==len(a)
        for k in ('rho','cosine'):
            out[k+'_arbitrary_point_mae_lower_bound']=out[k+'_gap']['mean']/2
            out[k+'_prediction_difference_max']=max(abs(x['p'][k]-y['p'][k]) for x,y in zip(a,b))
        out['semantic_error_lower_bound'] = out['semantic_disagreement']/2
        if 'abstain' in a[0]['p']:
            out['acceptance_rate']=mean([not r['p']['abstain'] for r in a+b])
            accepted=[r for r in a+b if not r['p']['abstain']]
            out['accepted_semantic_risk']=mean([not r['report_ok'] for r in accepted])
            out['accepted_rho_mae']=mean([abs(r['p']['rho']-r['rho']) for r in accepted])
        return out
    for kind,(l1,l2) in [('true_equivalent',EQUIVALENTS),('endpoint_twin',TWINS)]:
        gc=defaultdict(list)
        for (init,episode,arm,query),j in groups.items():
            a,b=j[l1],j[l2]
            strata=['all',a['split'],query]
            if a['d'] is None or any(a['d']):
                strata+=['all_nonidentity']
                if abs(a['rho']-b['rho'])>1.e-6 or abs(a['cosine']-b['cosine'])>1.e-6:
                    strata+=['verified_ambiguous']
                else:
                    strata+=['verified_agreement']
            for s in set(strata): gc[arm+'|'+s].append((a,b))
        out[kind]={str(k):compare(v) for k,v in gc.items()}
        if kind=='true_equivalent':
            assert all(e['exact_same_counterfactual_displacement']==e['pairs'] for e in out[kind].values())
    return out


def finite_support(enriched):
    by_obs=defaultdict(list)
    for r in enriched:
        by_obs[r['arm'],r['theta_sha256'],r['query']].append(r)
    groups=defaultdict(list)
    for (arm,_,q),arr in by_obs.items():
        if len({r['law'] for r in arr})<2 or not any(arr[0]['d']):
            continue
        rng=max(np.ptp([r[k] for r in arr]) for k in ['rho','cosine'])
        if rng<=1.e-6:
            tag='overlap_agrees'
            if min(v['rho'] for v in arr)>=.15:
                groups[arm+'|overlap_agrees_material'].extend(arr)
        else:
            tag='overlap_ambiguous'
        groups[arm+'|'+tag].extend(arr)
    return {k:group_metric(v) for k,v in groups.items()}


def evaluate():
    refs=json.loads((HERE/'prediction-seals.json').read_text())
    truth=read_rows(HERE/'truth.jsonl')
    main=enrich([r for r in truth if r['d'] is not None],read_rows(ROOT/refs['main_predictions']))
    sig,sig_summary=signature_groups(truth,read_rows(ROOT/refs['signature_predictions']))
    out={'schema':'e4-heldout-v1','factual_seeds':sorted(set(r['init'] for r in truth)),
         'episodes':sorted(set(r['episode'] for r in truth)),'main':summarize(main),
         'signature':sig_summary,'main_witnesses':collisions(main),'signature_witnesses':collisions(sig),
         'main_finite_support_overlap':finite_support(main),
         'primary_reader_unsupported_rows_new_primitive':sum(r['d'] is None for r in truth)}
    with (HERE/'summary.json').open('x') as f:
        json.dump(out,f,indent=2,allow_nan=False,ensure_ascii=False)
        f.write('\n')


if __name__=='__main__':
    evaluate()

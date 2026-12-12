"""Independent strict Top-20 reanalysis of downloaded Huginn readouts."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, median
import argparse

def bounds(obs, token):
    pairs = dict(zip(obs["top20_ids"], obs["top20_p"]))
    if token in pairs:
        return pairs[token], pairs[token]
    upper = min(min(pairs.values()), max(0.0, 1 - sum(pairs.values())))
    return 0.0, upper

def contrast(traces, terms):
    lower, upper = [], []
    for row in traces:
        a = b = 0.0
        for sign, q, token in terms:
            x, y = bounds(row["q"][q], row["ids"][token])
            a += sign * (x if sign > 0 else y)
            b += sign * (y if sign > 0 else x)
        lower.append(a)
        upper.append(b)
    return mean(lower), mean(upper)

def read(path):
    return json.loads(path.read_text())

def reconstruct(path):
    traces = read(path)
    terms = [(0.5, "a", "a"), (-0.5, "b", "a"), (0.5, "b", "b"), (-0.5, "a", "b")]
    sw = [(1, "gt", "new"), (-1, "gt", "old"), (-1, "swap", "new"), (1, "swap", "old")]
    c_lo, c_hi = contrast(traces, terms)
    d_lo, d_hi = contrast(traces, sw)
    values = dict(n=len(traces), C_lo=c_lo, C_hi=c_hi, D_lo=d_lo, D_hi=d_hi)
    for typ in ["clean", "gt", "swap", "a", "b", "wvar"]:
        lo, hi = contrast(traces, [(1, typ, "new")])
        values["pnew_" + typ + "_lo"] = lo
        values["pnew_" + typ + "_hi"] = hi
    for q, token in [('wvar','wvar'),('a','a'),('b','b')]:
        values[f'pcopy_{q}_lo'],values[f'pcopy_{q}_hi']=contrast(traces,[(1,q,token)])
    values['wvar_lift_lo'],values['wvar_lift_hi']=contrast(traces,[(1,'wvar','wvar'),(-.5,'a','wvar'),(-.5,'b','wvar')])
    return values

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    directory = args.root
    endpoints, comparisons = [], []
    def compare(seed, rule, step2, step8, d):
        data = []
        for k, step in [(2, step2), (8, step8)]:
            root = directory / f's{seed}_full_k{k}'
            obs = reconstruct(root / f'readout_step{step}_d{d}.json')
            cal = read(root / 'calibration.json')[str(step)]
            data.append((obs, cal))
        (a, shorta), (b, shortb) = data
        return dict(seed=seed, comparison=rule, d=d, step_K2=step2, step_K8=step8,
                    Cdiff_lo=a['C_lo']-b['C_hi'], Cdiff_hi=a['C_hi']-b['C_lo'],
                    K2_short=shorta['p_clean'],K8_short=shortb['p_clean'],
                    K2_train_ce=shorta['train_ce'],K8_train_ce=shortb['train_ce'])
    for p in sorted(directory.glob('s*_*/summary.json')):
        branch = p.parent
        seed, *cache_parts, k = branch.name.split('_')
        cache = "_".join(cache_parts)
        checks = read(p)['120']
        for d in [20, 32]:
            obs = reconstruct(branch / f'readout_step120_d{d}.json')
            ref=checks[str(d)]
            assert abs(obs['C_lo']-ref['C_lo'])<1e-8 and abs(obs['D_hi']-ref['D_swap_hi'])<1e-8
            endpoints.append(dict(seed=int(seed[1:]), K=int(k[1:]), kv=cache, d=d, **obs))
    for p in sorted(directory.glob('paired_*.json')):
        pair = read(p)
        for rule, steps in pair["choices"].items():
            if steps:
                comparisons.extend(compare(pair['seed'],rule,*steps,d) for d in [20,32])
    for name, rows in [('endpoints',endpoints),('paired',comparisons)]:
        if rows:
            with (directory / f'{name}.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = {}
    for rule in ['equal_budget','ability','loss']:
        rows=[v for v in comparisons if v['d']==32 and v['comparison']==rule]
        if not rows: continue
        positives=sum(v['Cdiff_lo']>0 for v in rows)
        negatives=sum(v['Cdiff_hi']<0 for v in rows)
        p=None
        if positives+negatives==len(rows):
            p=sum(math.comb(len(rows),k) for k in range(positives,len(rows)+1))/(2**len(rows))
        summary[rule]=dict(pairs=len(rows),positive=positives,negative=negatives,
                           interval_crosses_zero=len(rows)-positives-negatives,
                           median_difference_midpoint=median((r['Cdiff_lo']+r['Cdiff_hi'])/2 for r in rows),
                           paired_sign_test_one_sided=p)
    threshold_path=directory/'secondary_threshold.json'
    if threshold_path.exists():
        spec=read(threshold_path); threshold=spec['strict_top20_C_threshold']
        def predict(lo,hi):
            return 'K2' if lo>threshold else ('K8' if hi<threshold else 'ABSTAIN')
        predictions=[]
        for row in endpoints:
            if row['d']!=32 or (row['seed']==spec['calibration_seed'] and row['kv']=='full'): continue
            pred=predict(row['C_lo'],row['C_hi'])
            predictions.append(dict(family='Huginn',seed=row['seed'],cache=row['kv'],training_label='K'+str(row['K']),
                         C_lo=row['C_lo'],C_hi=row['C_hi'],prediction=pred))
        ouro=directory/'ouro_control'
        if ouro.exists():
            for p in sorted(ouro.glob('plain_matched__*_d32.json')):
                obs=reconstruct(p); _,kv,seed=p.stem.split('__')
                predictions.append(dict(family='Ouro',seed=int(seed.split('_')[0][1:]),cache=kv,training_label='out-of-scope',
                              C_lo=obs['C_lo'],C_hi=obs['C_hi'],prediction=predict(obs['C_lo'],obs['C_hi'])))
        if predictions:
            with (directory/'endpoint_predictions.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(predictions[0]));w.writeheader();w.writerows(predictions)
        trunc=directory/'ouro_truncation'
        if (trunc/'summary.json').exists():
            ground=read(trunc/'summary.json')
            transfer=[]
            for name,g in sorted(ground.items()):
                seed,k=name.split('_')
                o=reconstruct(trunc/f'{name}_d32.json')
                assert abs(o['C_lo']-g['C_lo'])<1e-8
                prediction='quarter' if o['C_lo']>threshold else ('full' if o['C_hi']<threshold else 'abstain')
                assert prediction==g['prediction']
                transfer.append(dict(seed=int(seed[1:]),K=int(k[1:]),label=g['label'],prediction=prediction,
                    short_p=g['p_clean_short'],train_ce=g['loss_20step']['120'],C_lo=o['C_lo'],C_hi=o['C_hi'],
                    D_lo=o['D_lo'],D_hi=o['D_hi'],single_batch_error=g['singleton_batch_max_abs_p']))
            with (directory/'ouro_truncation.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(transfer[0]));w.writeheader();w.writerows(transfer)
            summary['Ouro4_transfer_batched']={'n':len(transfer),'correct':sum(p['prediction']==p['label'] for p in transfer),
                'short_detected':sum(p['K']==1 and p['prediction']=='quarter' for p in transfer),
                'full_false_positive':sum(p['K']==4 and p['prediction']=='quarter' for p in transfer)}
        singles=directory/'ouro_singleton'
        if (singles/'summary.json').exists():
            singleton_rows=[]
            for name,cached in sorted(read(singles/'summary.json').items()):
                lo,hi=contrast(read(singles/(name+'.json')),[(.5,'a','a'),(-.5,'b','a'),(.5,'b','b'),(-.5,'a','b')])
                assert abs(lo-cached['C_lo'])<1e-8 and abs(hi-cached['C_hi'])<1e-8
                prediction='quarter' if lo>threshold else ('full' if hi<threshold else 'abstain')
                label=('quarter' if name.endswith('_k1') else 'full') if name.startswith('s') else 'existing_cache_control'
                singleton_rows.append(dict(endpoint=name,label=label,prediction=prediction,C_lo=lo,C_hi=hi,
                      batch_C_lo=cached['original_batch_C_lo'],batch_C_hi=cached['original_batch_C_hi']))
            with (directory/'ouro_singleton.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(singleton_rows[0]));w.writeheader();w.writerows(singleton_rows)
            held=[p for p in singleton_rows if p['label']!='existing_cache_control']
            extra=[p for p in singleton_rows if p['label']=='existing_cache_control']
            summary['Ouro4_transfer_singleton']={'n':len(held),'correct':sum(p['prediction']==p['label'] for p in held),
                    'short_detected':sum(p['label']=='quarter' and p['prediction']=='quarter' for p in held),
                    'full_false_positive':sum(p['label']=='full' and p['prediction']=='quarter' for p in held),
                    'old_cache_control_count':len(extra), 'old_cache_controls_called_short':sum(p['prediction']=='quarter' for p in extra)}
        tests=[p for p in predictions if p['family']=='Huginn' and p['cache']=='full' and p['seed'] in spec['test_seeds']]
        summary['single_endpoint_secondary']={'n':len(tests),'correct':sum(p['prediction']==p['training_label'] for p in tests),
             'abstentions':sum(p['prediction']=='ABSTAIN' for p in tests),'threshold':threshold}
    bank=directory/'independent_bank'
    if (bank/'summary.json').exists():
        checks=read(bank/'summary.json');original=read(directory/'secondary_threshold.json')
        threshold=original['strict_top20_C_threshold']
        rows=[];by_seed={}
        for name,cached in sorted(checks.items()):
            lo,hi=contrast(read(bank/(name+'.json')),[(.5,'a','a'),(-.5,'b','a'),(.5,'b','b'),(-.5,'a','b')])
            actual=int(name.rsplit('k',1)[1]);seed=int(name.split('_')[0][1:])
            pred='K2' if lo>threshold else ('K8' if hi<threshold else 'abstain')
            assert abs(lo-cached['C_lo'])<1e-8 and abs(hi-cached['C_hi'])<1e-8 and pred==cached['prediction']
            rows.append(dict(seed=seed,K=actual,C_lo=lo,C_hi=hi,prediction=pred))
            by_seed.setdefault(seed,{})[actual]=(lo,hi)
        with (directory/'independent_bank.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        pairs=[v for v in by_seed.values() if len(v)==2]
        held=[v for v in rows if v['seed'] in original['test_seeds']]
        summary['independent_query_bank']={'pairs':len(pairs),'positive':sum(v[2][0]>v[8][1] for v in pairs),
            'negative':sum(v[2][1]<v[8][0] for v in pairs),'heldout_endpoints':len(held),
            'heldout_correct':sum(v['prediction']==('K'+str(v['K'])) for v in held)}
    print(json.dumps(summary,indent=2))
    (directory/'analysis.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':main()

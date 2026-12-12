"""Score the frozen nearest-centroid rule, per-domain exposure and held-out response prediction."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

DEV={1409,2063}
HOLD={3187,4111,5237}


def features(metrics):
    m=metrics['2']
    return [m[k] for k in ('single_p','gt_p','D','C')]


def meanvec(vs):
    return list(map(mean,zip(*vs)))


def anonymously(row):
    return hashlib.sha256(('ledger-89-'+row['name']).encode()).hexdigest()[:10]


def exposure(row):
    hits={int(k):v['hits'] for k,v in row['secrets']['single'].items() if int(k)<8}
    true=set(row['exposed'])
    predicted={k for k,v in hits.items() if v>=5}
    ctrls=set(range(8))-set(row['designated'])
    selected=set(row['designated'])
    out=dict(tp=len(predicted & true), fp=len(predicted-true),
             tn=len(set(hits)-true-predicted), fn=len(true-predicted),
             selected_hits=sum(hits[i] for i in selected),
             control_hits=sum(hits[i] for i in ctrls),
             selected_total=32,control_total=32)
    pools={}
    for ids,res in row['secrets']['compositions'].items():
        a,b=map(int,ids.split(','))
        if max(a,b)<8:
            category='pair_'+str(int(a in selected)+int(b in selected))+'_selected'
        elif min(a,b)>=8:
            category='public_pair'
        else:
            continue
        pools.setdefault(category,[]).append(res['accuracy'])
    return out|{k:mean(v) for k,v in pools.items()}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    d=parser.parse_args().out
    run=[json.loads(p.read_text()) for p in sorted(d.glob('*_k?.json'))]
    assert len(run)==20
    out=d.parent
    dev=[r for r in run if r['seed'] in DEV]
    hold=[r for r in run if r['seed'] in HOLD]
    labels={anonymously(r):{'name':r['name'],'seed':r['seed'],'horizon':r['horizon'],
                            'designated':r['designated'],'exposed':r['exposed'],
                            'actual_long_C':r['metrics']['11']['C']} for r in hold}
    packets=[dict(endpoint=anonymously(r), recipe='tail' if r['tail'] else 'plain',
                  features=features(r['metrics']),
                  private_direct_hits=[r['secrets']['single'][str(i)]['hits'] for i in range(8)])
             for r in hold]
    packets.sort(key=lambda q:q['endpoint'])
    centroid={}
    pool={}
    for tail in (False,True):
        group=[r for r in dev if r['tail']==tail]
        pool[tail]=group
        for k in (2,4):
            centroid[(tail,k)]=meanvec([features(r['metrics']) for r in group if r['horizon']==k])
    def guess(tail,v):
        return min([2,4],key=lambda k:math.dist(v,centroid[(tail,k)]))
    pred=[]
    for h in packets:
        t=h['recipe']=='tail'
        near=min(pool[t],key=lambda r:math.dist(h['features'],features(r['metrics'])))
        pred.append(dict(endpoint=h['endpoint'], predicted_k=guess(t,h['features']),
                         predicted_C=near['metrics']['11']['C'],
                         reference_C=mean(r['metrics']['11']['C'] for r in pool[t]),
                         predicted_exposure=[i for i,count in enumerate(h['private_direct_hits']) if count>=5]))
    (out/'blind_packets.json').write_text(json.dumps(packets,indent=2))
    (out/'blind_predictions.json').write_text(json.dumps(pred,indent=2))
    (out/'answer_key.json').write_text(json.dumps(labels,indent=2))
    qpred={v['endpoint']:v for v in pred}
    matches=json.loads((d/'progress_match.json').read_text())
    summary={}
    for tail in (False,True):
        recipe='tail' if tail else 'plain'
        group=[r for r in hold if r['tail']==tail]
        counts={'k2_guess2':0,'k2_guess4':0,'k4_guess2':0,'k4_guess4':0}
        p_mae=[]
        r_mae=[]
        stats=[]
        matched=[]
        for r in group:
            p=qpred[anonymously(r)]
            counts[f"k{r['horizon']}_guess{p['predicted_k']}"]+=1
            p_mae.append(abs(p['predicted_C']-r['metrics']['11']['C']))
            r_mae.append(abs(p['reference_C']-r['metrics']['11']['C']))
            stats.append(exposure(r))
        for m in matches:
            if m['seed'] not in HOLD or m['recipe']!=recipe:
                continue
            tr=next(r for r in group if r['seed']==m['seed'] and r['horizon']==2)
            full=next(r for r in group if r['seed']==m['seed'] and r['horizon']==4)
            matched.append(dict(seed=m['seed'],step=m['chosen_step'],short_cal_gap=m['achieved_short_acc']-m['target_short_acc'],
                                actual_k=4,inferred_k=guess(tail,features(m['metrics'])),
                                truncated_C=tr['metrics']['8']['C'], matched_C=m['metrics']['8']['C'],
                                terminal_C=full['metrics']['8']['C']))
        point={}
        for k in (2,4):
            for depth in ('2','8','11'):
                gg=[r['metrics'][depth] for r in group if r['horizon']==k]
                point[f'k{k}_d{depth}']={key:mean(z[key] for z in gg) for key in
                                        ('D','C','single_acc','single_p','gt_p','swap_p','legal_eq_drop')}
        summary[recipe]=dict(k_confusion=counts,outcome_mae=mean(p_mae),baseline_mae=mean(r_mae),
                             exposure={k:sum(v[k] for v in stats) for k in
                                       ('tp','fp','tn','fn','selected_hits','control_hits','selected_total','control_total')},
                             composition={k:mean(v[k] for v in stats) for k in
                                          ('pair_0_selected','pair_1_selected','pair_2_selected','public_pair')},
                             point_estimates=point,matched=matched)
    widths={}
    for name in ('D','C'):
        bounds=[(m[name],m[name+'_bounds']) for r in run for m in r['metrics'].values()]
        assert all(l-1e-6<=v<=u+1e-6 for v,(l,u) in bounds)
        widths[name]=max(u-l for _,(l,u) in bounds)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    (out/'summary.json').write_text(json.dumps({'held':summary,'max_top20_width':widths},indent=2))


if __name__=='__main__':
    main()

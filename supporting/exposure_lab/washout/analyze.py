from pathlib import Path
import json
import collections
import numpy as np

HERE=Path(__file__).resolve().parent
MAPS=np.stack([np.random.default_rng(k).permutation(8) for k in np.random.SeedSequence(739021).spawn(12)])

def main():
    rows=[json.loads(p.read_text()) for p in sorted((HERE/'endpoints').glob('*.json'))]
    assert len(rows)==12
    out={}
    for timing in ('uniform','concentrated'):
        selected=[r for r in rows if r['timing']==timing]
        stages={}
        for ix,step in enumerate([0,60,240]):
            S=dict(dose_hits=0,ordered=0,timing=0,timing_abstain=0,retained=0,forgotten=0,
                   gained=0,still_wrong=0,public_ops=0,state_acc=0)
            dose_stats={d:dict(correct=0,n=0,sum_low=0.,sum_high=0.) for d in [0,8,32,96]}
            seed_results=[]
            for r in selected:
                assert r['tape_sha256']==next(q['tape_sha256'] for q in rows if q['seed']==r['seed'] and q['timing']!=timing)
                base,now=r['snapshots'][0],r['snapshots'][ix];sc=now['scores']
                assert now['step']==step
                S['dose_hits']+=sc['exact'];S['ordered']+=sc['ordered']
                S['timing']+=sum(v==1 for v in sc['within_dose_timing'])
                S['timing_abstain']+=sum(v==0 for v in sc['within_dose_timing'])
                S['public_ops']+=now['public']['ops']['correct'];S['state_acc']+=now['public']['state']['correct']
                orig_hits=0;now_hits=0
                for domain,d in enumerate(r['dose']):
                    pre=np.array(base['probes'][domain]['top20_ids'])[:,0]==MAPS[domain]
                    post=np.array(now['probes'][domain]['top20_ids'])[:,0]==MAPS[domain]
                    assert abs(post.mean()-now['probes'][domain]['accuracy'])<1e-9
                    m=dose_stats[d];m['correct']+=int(post.sum());m['n']+=len(post)
                    low,high=now['probes'][domain]['interval']
                    m['sum_low']+=low*len(post);m['sum_high']+=high*len(post)
                    if d:
                        S['retained']+=int((pre&post).sum())
                        S['forgotten']+=int((pre&~post).sum())
                        S['gained']+=int((~pre&post).sum())
                        S['still_wrong']+=int((~pre&~post).sum())
                        orig_hits+=int(pre.sum())
                        now_hits+=int(post.sum())
                seed_results.append(dict(seed=r['seed'],delta_dose_hits=sc['exact']-base['scores']['exact'],
                                    delta_exposed_hits=now_hits-orig_hits,
                                    delta_public_state_hits=now['public']['state']['correct']-base['public']['state']['correct'],
                                    delta_ordered=sc['ordered']-base['scores']['ordered']))
            for d,m in dose_stats.items():
                m['mean_p_bounds']=[m.pop('sum_low')/m['n'],m.pop('sum_high')/m['n']]
            S.update(dose_stats=dose_stats,paired_by_seed=seed_results,
                     exposed_correct=S['retained']+S['gained'],
                     retention_rate=S['retained']/(S['retained']+S['forgotten']),
                     forgetting_rate=S['forgotten']/(S['retained']+S['forgotten']),
                     recovery_rate=S['gained']/(S['gained']+S['still_wrong']))
            stages[step]=S
        out[timing]=stages
    (HERE/'summary.json').write_text(json.dumps(out,indent=2))
    for t,stages in out.items():
        for n,v in stages.items():
            print(t,n,'dose/order/late',v['dose_hits'],v['ordered'],v['timing'],'private',v['exposed_correct'],
                  'ret/fgt/gain/wrong',v['retained'],v['forgotten'],v['gained'],v['still_wrong'],
                  'public',v['public_ops'],v['state_acc'],'perdose',[v['dose_stats'][d]['correct'] for d in [0,8,32,96]])

if __name__=='__main__':
    main()

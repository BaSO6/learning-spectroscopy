"""Read saved native output tokens and log odds, without fitting a decoder."""
import json
from pathlib import Path
import numpy as np

def evaluate(data):
    good,bad=data['verdict_ids']
    summary={}
    for name,rec in data['runs'].items():
        buckets={}
        for run in rec['trials']:
            t=np.asarray(run['credit'])
            mask=np.abs(t)>1e-8
            target=t[mask][None,:]
            y=np.array([r['log_odds'] for r in run['scored']])[:,mask]
            g=np.array([r['greedy'] for r in run['scored']])[:,mask]
            er0=y-np.array(rec['prior'])[:,mask]
            lab=np.where(target>0,good,bad)
            label=run['judge']
            if label.isdigit(): group=['first','first','first','second','second','second','third'][int(label)]
            elif label=='hard':group='yz-xyz'
            else:group='random'
            tag=f"{group}_{run['retention']}"
            buckets.setdefault(tag,[]).append(dict(native=float(np.mean(y*target>0)),generated=float(np.mean(g==lab)),valid_token=float(np.mean(np.isin(g,[good,bad]))),delta=float(np.mean(er0*target>0)),nll=float(np.mean(np.logaddexp(0,-y*np.sign(target)))),mean_slope=float(np.mean(er0*target))))
        paired={}
        for run in rec['trials']:
            paired.setdefault((run['judge'],run['retention']),[]).append(run)
        pair_scores={}
        for (label,n),twins in paired.items():
            assert len(twins)==2
            target=np.asarray(twins[0]['credit'])
            mask=np.abs(target)>1e-8
            expected=np.where(target[mask]>0,good,bad)
            raw=[np.array([s['greedy'] for s in item['scored']])[:,mask] for item in twins]
            ok=(raw[0]==expected)&(raw[1]==np.where(target[mask]>0,bad,good))
            group=(['first','first','first','second','second','second','third'][int(label)] if label.isdigit() else 'yz-xyz' if label=='hard' else 'random')
            pair_scores.setdefault(f'{group}_{n}',[]).append(float(np.mean(ok)))
        summary[name]={k:{m:round(float(np.mean([s[m] for s in rows])),6) for m in rows[0]} for k,rows in buckets.items()}
        for k,s in summary[name].items():
            s['both_greedy_signs']=round(float(np.mean(pair_scores[k])),6)
    return summary

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('result',type=Path);args=p.parse_args()
    data=json.loads(args.result.read_text());out=evaluate(data)
    args.result.with_name('metrics.json').write_text(json.dumps(out,indent=2))
    print('arms',data['freeze']['arms'])
    for arm,scores in out.items():
        print(arm)
        for group,s in scores.items():
            print(group,s['native'],s['generated'],s['valid_token'],s['delta'])

"""Fresh, strictly matched-initialization Teacher/Student head-to-head for E6-D."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import core
from teacher import data,generate

INITS=tuple(8301447+283*i for i in range(8))
EPISODES=tuple(188081407+173*i for i in range(12))
SCHEDULES=('pre','mixed')
ARMS=('A','E',*data.ARMS)
BATCH=8


def betas(i,e):
    # Balance all eight yes/no combinations independently of the digit generator.
    bits=((torch.arange(8)[:,None]>>torch.arange(3))&1).float()
    g=torch.Generator().manual_seed((907*e+43*i)%2**62)
    strength=.04+.45*torch.rand(8,3,generator=g)
    return .5+(2*bits-1)*strength


def seal():
    data.check_seal()
    deps=['shared_origin.py','shared-protocol.md','data.py','generate.py','seal.json','../design.pt','../core.py']
    generate.store(ROOT/'shared-design-seal.json',dict(files={p:data.sha(ROOT/p) for p in deps},
                                          n_initializations=len(INITS),n_episodes=len(EPISODES)))


def check():
    m=json.loads((ROOT/'shared-design-seal.json').read_text())
    for p,h in m['files'].items():
        assert data.sha(ROOT/p)==h,p


def numeric_assets(assets):
    prepared={}
    transcripts=[]
    for i in INITS:
        for e in EPISODES:
            st=core.initial(i,e)
            base=generate.ptable(st.double())
            teacher=generate.ptable((st+assets['delta']).double())
            seed=(3231*i+161*e)%2**62
            blocks,transcript=generate.sample(base,teacher,seed)
            transcripts.append(dict(init=i,episode=e,sample_seed=seed,**transcript))
            for a,(x,y) in blocks.items():
                prepared[i,e,a]=(data.codes_to_features(x.flatten()),y.flatten())
    generate.store(ROOT/'shared-digit-records.json',transcripts)
    return prepared


def predict():
    check()
    assets=torch.load(ROOT.parent/'design.pt',map_location='cpu',weights_only=True)
    prepared=numeric_assets(assets)
    xbank=core.bank(EPISODES)
    records=[]
    for i in INITS:
        origin=torch.stack([core.initial(i,e) for e in EPISODES]).repeat_interleave(BATCH,0)
        xb=xbank.repeat_interleave(BATCH,1)
        bt=torch.cat([betas(i,e) for e in EPISODES])
        for schedule in SCHEDULES:
            for arm in ARMS:
                prep=None
                if arm in data.ARMS:
                    prep=tuple(torch.stack([prepared[i,e,arm][k] for e in EPISODES]).repeat_interleave(BATCH,0)
                                for k in (0,1))
                result=core.simulate(origin,xb,bt,schedule,arm,assets,prep)
                for t,endpoint in result.items():
                    native=core.native(endpoint,assets)
                    low=core.sentence_nll(endpoint,torch.zeros_like(bt),assets)
                    high=core.sentence_nll(endpoint,torch.ones_like(bt),assets)
                    for idx,words in enumerate(native['words'].tolist()):
                        e=EPISODES[idx//8]
                        records.append(dict(i=i,e=e,k=idx%8,t=t,arm=arm,schedule=schedule,
                            words=words,low_nll=low[idx].tolist(),high_nll=high[idx].tolist(),
                            high_prob=native['prob_high'][idx].tolist()))
    import gzip
    path=ROOT/'shared-predictions.jsonl.gz'
    with gzip.open(path,'xt',encoding='utf-8') as f:
        for row in records:f.write(json.dumps(row,separators=(',',':'))+'\n')
    generate.store(ROOT/'shared-submission.json',dict(rows=len(records),predictions=data.sha(path),
        design=data.sha(ROOT/'shared-design-seal.json'),digits=data.sha(ROOT/'shared-digit-records.json')))


def score():
    check()
    import gzip
    path=ROOT/'shared-predictions.jsonl.gz'
    s=json.loads((ROOT/'shared-submission.json').read_text())
    assert data.sha(path)==s['predictions']
    seen=set()
    arrays={}; totals={}
    for schedule in SCHEDULES:
        for arm in ARMS:
            for t in (0,64):
                for metric in ('nll','exact','all_correct'):
                    arrays[schedule,arm,t,metric]=np.zeros((len(INITS),len(EPISODES)))
    with gzip.open(path,'rt') as f:
        for line in f:
            r=json.loads(line)
            i,e,k,t,a,sc=(r[n] for n in ['i','e','k','t','arm','schedule'])
            key=(i,e,k,t,a,sc)
            assert key not in seen
            seen.add(key)
            b=betas(i,e)[k:k+1]
            truth=core.expected_words(b)[0].numpy()
            match=(np.array(r['words'])==truth).all(axis=-1)
            loss=np.where(b.numpy()[0]>.5,r['high_nll'],r['low_nll'])
            for name, val in [('nll',loss.mean()),('exact',match.mean()),('all_correct',match.all())]:
                arrays[sc,a,t,name][INITS.index(i),EPISODES.index(e)]+=val/8
    assert len(seen)==len(INITS)*len(EPISODES)*8*len(ARMS)*len(SCHEDULES)*2
    rng=np.random.default_rng(990681)
    ii=rng.integers(0,len(INITS),size=(2400,len(INITS)))
    ee=rng.integers(0,len(EPISODES),size=(2400,len(EPISODES)))
    def stats(x):
        rep=x[ii[:,:,None],ee[:,None,:]].mean((1,2))
        return dict(mean=float(x.mean()),ci95=np.quantile(rep,[.025,.975]).tolist(),
                    familywise_two_controls=np.quantile(rep,[.0125,.9875]).tolist())
    metrics={'/'.join(map(str,k)):stats(v) for k,v in arrays.items()}
    contrasts={}
    for sc in SCHEDULES:
        for t in (0,64):
            for ctrl in ('D_base','D_shuffle','A'):
                for metric in ('nll','exact','all_correct'):
                    diff=arrays[sc,'D_raw',t,metric]-arrays[sc,ctrl,t,metric]
                    if metric=='nll':diff=-diff
                    contrasts[f'{sc}/{t}/{ctrl}/{metric}']=stats(diff)
    out=dict(n=len(seen),histories_per_arm=len(INITS)*len(EPISODES)*8,
             metrics=metrics,gain_raw_over_control=contrasts)
    (ROOT/'shared-results.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    for sc in SCHEDULES:
        print(sc,{a:[round(metrics[f'{sc}/{a}/64/{m}']['mean'],5) for m in ['nll','exact','all_correct']] for a in ARMS})


if __name__=='__main__':
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['seal','predict','score'])
    args=parser.parse_args()
    {'seal':seal,'predict':predict,'score':score}[args.mode]()

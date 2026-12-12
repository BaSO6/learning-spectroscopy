"""Recompute the autoregressive greedy words from the archived weights and numeric endpoints."""
import gzip
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import experiment
import model


def decode(state,w,arm,structured,offset=None):
    shift=.12*(state['shift'] if offset is None else offset).tanh()
    obs=(w+(shift if arm=='posthoc' else 0))@state['probe'].T
    if structured:
        coef=(obs-state['origin'])@state['axis']
    else:
        vec=F.linear((obs-state['base'])/state['scale'],state['feature.weight'])
    previous=torch.full((len(w),),model.BOS)
    active=torch.ones(len(w),dtype=torch.bool)
    lines=[[] for _ in w]
    for k in range(24):
        if structured:
            vec=F.linear(coef[:,min(2,k//6),None]-.5,state['feature.weight'])
        h=state['token.weight'][previous]+state['pos.weight'][k]+vec
        logits=F.linear(F.gelu(F.linear(h,state['mix.weight'],state['mix.bias'])),
                        state['head.weight'],state['head.bias'])
        previous=logits.argmax(-1)
        for j,tok in enumerate(previous.tolist()):
            if active[j]:lines[j].append(tok)
        active &= previous!=model.EOS
        if not active.any():break
    return lines


def audit(folder):
    st=folder.name=='structured'
    rows=list(experiment.iter_rows(folder/'predictions.jsonl.gz'))
    if not st:
        keys={k['id']:k for k in experiment.iter_rows(folder/'row-key.jsonl.gz')}
        for r in rows:
            r.update(keys[r['id']])
            r['reader']='joint'
    results={}
    all_mu=defaultdict(list)
    for (arm,reader) in sorted({(r['arm'],r['reader']) for r in rows}):
        base=torch.load(folder/((arm+'-'+reader if st else arm)+'.pt'),weights_only=True)
        offset=None if not st else torch.load(ROOT/'reciprocal'/(arm+'.pt'),weights_only=True)['shift']
        records=[r for r in rows if r['arm']==arm and r['reader']==reader]
        for a in range(0,len(records),64):
            block=records[a:a+64]
            w=torch.tensor([r['w' if st else 'end'] for r in block])
            run=decode(base,w,arm,reader=='structured',offset)
            if run != [r['words'] for r in block]:
                raise AssertionError(f'Frozen language output mismatch: {folder},{arm},{reader},{a}')
        hold={0,3,5,6} if st or folder.name=='reciprocal' else {1,2,4,7}
        by_cell=defaultdict(list)
        for r in records:
            if r['t']!=64 or r['mask'] not in hold:continue
            by_cell[r['init'],r['seed']].append(r)
        for cases in by_cell.values():
            assert len(cases)==4 and {r['mask'] for r in cases}==hold
            exact=[]
            sem=[]
            emits_held=[]
            for donor in cases:
                predicted=experiment.parse(donor['words'])
                emits_held.append(tuple(predicted) in {model.bit_tuple(m) for m in hold})
                for target in cases:
                    d=experiment.decode(donor,model.bit_tuple(target['mask']),'words')
                    exact.append(d['exact'])
                    sem.append(d['xor_pred']==d['xor_true'])
            all_mu[arm,reader].append([sum(exact)/16,sum(sem)/16,sum(emits_held)/4])
        mu=torch.tensor(all_mu[arm,reader]).mean(0).tolist()
        results[f'{arm}/{reader}']=dict(fully_replayed=len(records),permuted_exact64=mu[0],
            permuted_xor64=mu[1],generated_in_held_set64=mu[2])
    return results


if __name__=='__main__':
    results={p.name:audit(p) for p in (ROOT,ROOT/'reciprocal',ROOT/'structured')}
    experiment.save(ROOT/'language-audit.json',results)
    print(results)

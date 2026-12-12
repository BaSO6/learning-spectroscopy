"""Trace four CE-SGD steps on each finite digit bank at its Teacher's original base."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from teacher import data, generate, verify


def run():
    data.check_seal()
    states = json.loads((ROOT/'teacher-states.json').read_text())
    records = []
    for row in states:
        split,i = row['split'],row['teacher']
        base = torch.tensor(row['initial'],dtype=torch.double)
        target = torch.tensor(row['prepared'],dtype=torch.double)-base
        for j in range(generate.REPEATS):
            end = {}
            for arm in data.ARMS:
                x,y = data.load_numeric(arm,split)
                k = i*generate.REPEATS+j
                codes = (x[k]>0).long() @ (2**torch.arange(5,-1,-1))
                freq = generate.normalized_count_vector(codes,y[k])
                state = base
                for _ in range(4):
                    state = state+.28*verify.grad(state,freq)
                end[arm] = state-base
            diff = end['D_raw']-end['D_base']
            for arm,move in list(end.items())+[('raw_minus_base',diff)]:
                records.append(dict(split=split,i=i,repeat=j,arm=arm,norm=float(move.norm()),
                             cosine=verify.cos(move,target),
                             fraction_of_target=float(move.dot(target)/target.square().sum())))
    summary = {}
    for split in generate.SPLITS:
        for arm in list(data.ARMS)+['raw_minus_base']:
            subset = [r for r in records if r['split']==split and r['arm']==arm]
            summary[f'{split}/{arm}'] = {m: float(np.mean([r[m] for r in subset]))
                                    for m in ('norm','cosine','fraction_of_target')}
    out = dict(sft_lr=.28,steps=4,reused_rows=96,test=summary,per_bank=records)
    (ROOT/'four-step.json').write_text(json.dumps(out,indent=2))
    print({k:v for k,v in summary.items() if k.startswith('test/')})


if __name__=='__main__':
    torch.set_num_threads(1)
    run()

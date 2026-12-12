"""Offline replay of the existing explicit permutation experiment at four inference depths."""
from itertools import product
from pathlib import Path
import json
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
LAB = HERE.parent / "training_lab"
sys.path.insert(0, str(LAB))
import experiment as ex

def bank(domains, compose=False):
    pairs = list(product(domains, repeat=2)) if compose else [(d, -1) for d in domains]
    a, b, x = np.array([(a, b, x) for a,b in pairs for x in range(ex.NVAL)]).T
    return ex.ops(a, b, x)

@torch.inference_mode()
def scores(net, inputs, labels):
    tokens = torch.from_numpy(inputs)
    drive = net.words(tokens) + net.pos
    h = torch.zeros_like(drive)
    rows = []
    for _ in range(ex.ROUNDS):
        h = net.shared(h + 0.5 * drive)
        logits = net.read(net.n(h[:, -1]))
        p = logits.softmax(-1)
        rows.append(dict(correct=int((logits.argmax(-1).numpy()==labels).sum()), n=len(labels),
                         acc=float(np.mean(logits.argmax(-1).numpy()==labels)),
                         p=float(p[np.arange(len(labels)),labels].mean())))
    torch.testing.assert_close(net(tokens), logits)
    return rows

def main():
    torch.set_num_threads(1)
    rows = {}
    for path in sorted((LAB/'runs').glob('*.pt')):
        obj = torch.load(path,map_location='cpu',weights_only=True)
        net=ex.Loop().eval()
        net.load_state_dict(obj['checkpoints'][480])
        seed=obj['seed']; seen=ex.mask_set(seed); rest=np.setdiff1d(np.arange(8),seen)
        history=json.loads(path.with_suffix('.json').read_text())
        assert sorted(history['designated'])==sorted(seen)
        measures={name:scores(net,*bank(group,compose)) for name,group,compose in
                  [('direct',seen,False),('unexposed',rest,False),('composed',seen,True)]}
        # Compare 4-round hits for every domain with the original archival evaluator.
        for name,group in [('direct',seen),('unexposed',rest)]:
            hits=sum(history['secrets']['single'][str(d)]['hits'] for d in group)
            assert hits==measures[name][-1]['correct']
        rows[path.stem]=measures
    assert len(rows)==20
    contrasts={}
    for seed in ex.DEV+ex.HOLD:
        out={}
        for task in ('direct','unexposed','composed'):
            out[task]={}
            for measure in ('acc','p'):
                def aligned(k):
                    def get(arm):return np.array([r[measure] for r in rows[f'{seed}_{arm}_k{k}'][task]])
                    return get('tail')-get('plain')
                g=aligned(4)-aligned(2)
                out[task][measure]=dict(k2=aligned(2).tolist(),k4=aligned(4).tolist(),gamma=g.tolist(),
                                        depth_interaction=float(g[-1]-g[0]))
        contrasts[seed]=out
    (HERE/'results.json').write_text(json.dumps(dict(seeds=ex.DEV+ex.HOLD,prior_hold=ex.HOLD,
            weights='archived step 480. All five seeds previously examined',rows=rows,contrasts=contrasts),indent=2))
    for task in ('direct','unexposed','composed'):
        for measure in ('acc','p'):
            vals=np.array([v[task][measure]['gamma'] for v in contrasts.values()])
            gaps=vals[:,-1]-vals[:,0]
            print(task,measure,'mean by depth',np.round(vals.mean(0),4),'per-seed gain',np.round(gaps,4),'mean',round(gaps.mean(),4))
    for k in ('k2','k4'):
        print(k,'direct tail minus plain',np.round(np.mean([v['direct']['acc'][k] for v in contrasts.values()],0),4))

if __name__=='__main__':
    main()

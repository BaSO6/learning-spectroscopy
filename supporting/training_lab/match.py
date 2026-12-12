"""Evaluate progress-matched full-BPTT checkpoint by a locked validation-only rule."""
import argparse
import json
from pathlib import Path

import torch

from experiment import Loop, DEV, HOLD, measure


def main():
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    out=p.parse_args().out
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    records=[]
    for seed in DEV+HOLD:
        for recipe in ('plain','tail'):
            base=out/f'{seed}_{recipe}_k4'
            full=json.loads(base.with_suffix('.json').read_text())
            trunc=json.loads((out/f'{seed}_{recipe}_k2.json').read_text())
            target=trunc['history'][-1]['short_acc']
            best=min(full['history'], key=lambda c:(abs(c['short_acc']-target),c['step']))
            ckpt=torch.load(base.with_suffix('.pt'), map_location='cpu', weights_only=True)
            net=Loop().cuda()
            net.load_state_dict(ckpt['checkpoints'][best['step']])
            net.eval()
            results={str(d):measure(net,88193,d) for d in (2,8,11)}
            records.append(dict(seed=seed, recipe=recipe, chosen_step=best['step'],
                                target_short_acc=target, achieved_short_acc=best['short_acc'],
                                metrics=results))
    (out/'progress_match.json').write_text(json.dumps(records))


if __name__=='__main__':
    main()

"""Independent double-precision loss/autograd replay for the shared-origin diagnostic."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import core
from teacher import data, shared_origin


def margin(theta, x):
    hidden = (x @ theta[:, :24].reshape(-1, 4, 6).transpose(1, 2) + theta[:, None, 24:28]).tanh()
    return (hidden * theta[:, None, 28:]).sum(-1), hidden


def classification(theta, x, y):
    m, _ = margin(theta, x)
    return (F.softplus(m) - y * m).mean(-1)


def history_loss(theta, x, b, suffix):
    m, h = margin(theta, x)
    y = (torch.arange(x.shape[-2]) // 2 % 2).to(theta)
    ce = F.softplus(m) - y * m
    energy = h.square().sum(-1).mean(-1)
    if suffix:
        return ce.mean(-1) + 0.1 * energy
    weight = 1 + 1.6 * (b[:, 2:3] - .5) * (2*y - 1)
    pairing = (h[:, ::2] - h[:, 1::2]).square().sum(-1).mean(-1)
    return (ce * weight).mean(-1) + .5 * (b[:, 1]*energy + b[:, 0]*pairing)


def step(th, objective):
    th = th.detach().requires_grad_()
    return (th - torch.autograd.grad(objective(th).sum(), th)[0]).detach()


def digits(record, arm):
    name = 'base_continuations' if arm == 'D_base' else 'raw_continuations'
    sequences = [a+b for a, b in zip(record['starts'], record[name])]
    xs, ys = [], []
    for pos in range(3):
        xs.append([[2*int(bit)-1 for bit in seq[pos:pos+6]] for seq in sequences])
        ys.append([int(seq[pos+6]) for seq in sequences])
    y = torch.tensor(ys, dtype=torch.double)
    if arm == 'D_shuffle':
        g = torch.Generator().manual_seed(record['sample_seed'])
        torch.randperm(64, generator=g)
        torch.rand(3, 32, generator=g, dtype=torch.double)
        y = torch.stack([row[torch.randperm(32, generator=g)] for row in y])
    return torch.tensor(xs, dtype=torch.double).reshape(96,6), y.flatten()


def readout(th, assets):
    features = margin(th, core.old.probes().double())[0].numpy()
    raw = (features-assets['reference'].numpy()) @ assets['semantic_matrix'].numpy()
    w = assets['language'].numpy().astype(np.float64)
    batches = raw.shape[0]
    results = {}
    for kind in ('words', 'low_nll', 'high_nll'):
        previous = np.ones_like(raw, dtype=np.int64)
        total = np.zeros_like(raw)
        decoded = []
        truth = [np.broadcast_to(np.arange(2,5), (batches,3)), np.full((batches,3),5),
                 np.full((batches,3),7 if kind=='high_nll' else 6),
                 np.full((batches,3),8), np.zeros((batches,3),dtype=np.int64)]
        for pos in range(5):
            logits = w[pos,0] + w[pos,1:4] + w[pos,4] * raw[:,:,None] + w[pos,5:][previous]
            previous = logits.argmax(-1) if kind=='words' else truth[pos]
            total += (np.logaddexp.reduce(logits, axis=-1) -
                      np.take_along_axis(logits, previous[:,:,None], axis=-1)[:,:,0])
            decoded.append(previous)
        results[kind] = np.stack(decoded, axis=-1) if kind=='words' else total
    return results


def run():
    shared_origin.check()
    meta = json.loads((ROOT/'shared-submission.json').read_text())
    transcripts = json.loads((ROOT/'shared-digit-records.json').read_text())
    table = {(v['init'],v['episode']):v for v in transcripts}
    path = ROOT/'shared-predictions.jsonl.gz'
    assert data.sha(path) == meta['predictions']
    assert data.sha(ROOT/'shared-digit-records.json') == meta['digits']
    keys = list(zip(shared_origin.INITS,shared_origin.EPISODES))
    records = {}
    with gzip.open(path, 'rt') as f:
        for line in f:
            v = json.loads(line)
            if (v['i'],v['e']) in keys:
                records[v['i'],v['e'],v['k'],v['t'],v['arm'],v['schedule']] = v
    assets = torch.load(ROOT.parent/'design.pt',weights_only=True)
    max_error = 0.
    word_errors = 0
    verified = 0
    for i,e in keys:
        origin = core.initial(i,e).double().repeat(8,1)
        beta = shared_origin.betas(i,e).double()
        xs = core.bank((e,)).double()
        for a in shared_origin.ARMS:
            if a in data.ARMS:
                prep_x,prep_y = digits(table[i,e],a)
            else:
                prep_x,prep_y = assets['normal_x'].double(),assets['normal_y'].double()
            for schedule in shared_origin.SCHEDULES:
                th = origin+assets['delta'].double() if a=='E' else origin
                if schedule=='pre':
                    for _ in range(4):
                        th = step(th,lambda v: .28*classification(v,prep_x,prep_y))
                for n,x in enumerate(xs):
                    def objective(v):
                        loss = (.35 if n < 4 else .08) * history_loss(v,x,beta,n>=4)
                        if schedule=='mixed' and n < 4:
                            loss += .28*classification(v,prep_x,prep_y)
                        return loss
                    th = step(th,objective)
                    if n not in (3,67):
                        continue
                    pred = readout(th,assets)
                    for k in range(8):
                        exp = records[i,e,k,n-3,a,schedule]
                        word_errors += int((exp['words'] != pred['words'][k]).sum())
                        for tag in ('low_nll','high_nll'):
                            max_error = max(max_error,float(abs(pred[tag][k]-exp[tag]).max()))
                        verified += 1
    result = dict(origin_pairs=len(keys),predictions=verified,token_mismatches=word_errors,
                  tokens=verified*15,largest_candidate_nll_absolute_error=max_error)
    print(result)
    assert verified==len(records) and not word_errors and max_error < 5e-4
    (ROOT/'shared-verification.json').write_text(json.dumps(result,indent=2))


if __name__ == '__main__':
    torch.set_num_threads(1)
    run()

"""Collect observable responses from the trained readers, independently of inference."""
import argparse
import csv
import gzip
import json
import secrets
from pathlib import Path

import numpy as np
import torch
from run import FIXTURES, N_KEYS, N_VALUES, Reader, draw, train

DEV = (31, 36, 40, 45)
TEST = (49, 54)


def probs(model, keys, vals, target):
    return model(keys, vals, target).softmax(-1)


@torch.no_grad()
def matrix_probe(model, n, gap, writer):
    rep = 64
    positions = torch.arange(n-gap).repeat_interleave(rep)
    rng = np.random.default_rng(9930001+n*100+gap)
    keys, vals = draw(rng, len(positions), n)
    all_effects = []
    for inds in torch.arange(len(positions)).split(160):
        subkeys, v = keys[inds], vals[inds]
        i = positions[inds]
        j = i+gap
        rows = torch.arange(len(i))
        base = v[rows,i]
        alt = (base+torch.tensor(rng.integers(1,N_VALUES,size=len(i)))) % N_VALUES
        v[rows,j] = base
        first, second = v.clone(), v.clone()
        first[rows,i] = alt
        second[rows,j] = alt
        effects = []
        for idx in (i, j):
            q = subkeys[rows,idx]
            orig = probs(model, subkeys, v, q)
            for changed in (first, second):
                effects.append(.5*(probs(model, subkeys, changed, q)-orig).abs().sum(-1))
        all_effects.append(torch.stack(effects, dim=1))
    for i, row in enumerate(torch.cat(all_effects).reshape(n-gap,rep,4).mean(1).tolist()):
        writer.writerow([n, i, i+gap]+row)


@torch.no_grad()
def survey(model, n, output):
    rng = np.random.default_rng(782111+n)
    for trial in range(40):
        keys, base = draw(rng,1,n)
        absent = np.setdiff1d(np.arange(N_KEYS), keys.numpy())
        queries = rng.choice(absent,2,replace=False)
        qpos = torch.arange(n)
        variants = base.repeat(n,1)
        variants[qpos,qpos] = (base[0]+torch.tensor(rng.integers(1,N_VALUES,size=n))) % N_VALUES
        for qi, q in enumerate(queries):
            target = torch.full((1,),int(q))
            ref = probs(model,keys,base,target)
            perturbed = probs(model,keys.expand(n,-1),variants,target.expand(n))
            values = ((perturbed-ref).abs().sum(-1)*.5).tolist()
            output.write(json.dumps([n,trial,qi,values])+'\n')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("originals",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    key_file=args.out/"reveal_key.json"
    if key_file.exists():
        new=json.loads(key_file.read_text())
    else:
        rng=np.random.default_rng(secrets.randbits(60))
        new={}
        for idx,kind in enumerate(("pool","unequal","pool_select","drop")):
            span=int(rng.integers(3,10)) if kind!="drop" else 1
            new[f"t{idx+1:02d}"]= [kind,span,int(rng.integers(4,16)),int(rng.integers(span))]
        key_file.write_text(json.dumps(new,indent=2))
    for name,spec in {**FIXTURES,**new}.items():
        for seed in ((174,357,629) if name in FIXTURES else (811,937)):
            rid=f"{name}-{seed}"
            if (args.out/(rid+'.done')).exists():
                continue
            torch.manual_seed(seed)
            m=Reader(spec)
            if name in FIXTURES:
                m.load_state_dict(torch.load(args.originals/(rid+'.pt'),map_location="cpu"))
            else:
                train(m,seed)
                torch.save(m.state_dict(),args.out/(rid+'.pt'))
            with gzip.open(args.out/(rid+'.csv.gz'),'wt') as f:
                w=csv.writer(f)
                w.writerow(['n','i','j','ii','ij','ji','jj'])
                for n in DEV+TEST:
                    for gap in ((1,) if n in DEV else (1,2,5)):
                        matrix_probe(m,n,gap,w)
            with gzip.open(args.out/(rid+'.jsonl.gz'),'wt') as f:
                for n in (31,49,54):
                    survey(m,n,f)
            (args.out/(rid+'.done')).touch()
            print(rid,flush=True)


if __name__=="__main__":
    main()

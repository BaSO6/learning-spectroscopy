"""Programmatically masked cross-condition prediction for the compact Loop benchmark.

pack separates anonymous answers from confirmation labels. predict reads only development
profiles and reference-condition responses. score consumes the untouched held-out answers.
"""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

SINGLES = ("gqa","mqa","latent","topk","local_block","mean_round")
CANDIDATES = [()] + [(x,) for x in SINGLES] + [pair for pair in itertools.combinations(SINGLES,2) if pair != ("gqa","mqa")]
NVAL = 16


def endpoint_id(name):
    return hashlib.sha256(("fish-response-study-v1/"+name).encode()).hexdigest()[:16]


def pack(inputs, dest):
    dest.mkdir(exist_ok=True,parents=True)
    dev, reference, answers, labels = {},{},{},{}
    for folder in inputs:
        with (folder/"models.csv").open() as f:
            manifest={r["run_id"]:r for r in csv.DictReader(f)}
        stats={}
        with gzip.open(folder/"responses.csv.gz","rt") as f:
            for r in csv.DictReader(f):
                run=stats.setdefault(r["run_id"],{})
                cell=",".join(r[k] for k in ("split","d","M","similar","phase","query","slot"))
                v=run.setdefault(cell,[0,0.,0.])
                v[0]+=1
                v[1]+=float(r["p"+r["correct"]])
                if r["slot"]!="neutral": v[2]+=float(r["p"+r[r["slot"]]])
        for raw,table in stats.items():
            info=manifest[raw]
            # Keep a common raw ID unique across training budgets.
            training=folder.name
            rid=endpoint_id(training+"/"+raw)
            ys={k:[p/count, s/count if k.split(",")[-1]!="neutral" else None] for k,(count,p,s) in table.items()}
            if int(info["seed"]) in (1101,1102) and info['mechanism'] in ("full",)+SINGLES:
                dev.setdefault(info["mechanism"],[]).append(ys)
            elif int(info['seed']) not in (1101,1102):
                reference[rid]={k:v for k,v in ys.items() if k.startswith("reference,")}
                answers[rid]={k:v for k,v in ys.items() if k.startswith("heldout,")}
                labels[rid]=dict(seed=info['seed'],mechanism=info['mechanism'],cohort=training)
    for k,v in dict(prototypes=dev,reference=reference,labels=labels,heldout=answers).items():
        (dest/(k+'.json')).write_text(json.dumps(v,separators=(',',':')))


def array(table, keys):
    return np.array([table[k] for k in keys],dtype=float)


def nuisance(keys):
    weights=[]
    for key in keys:
        query,slot=key.split(",")[-2:]
        weights.append([1.,1. if slot==query else -1/(NVAL-1)])
    return np.array(weights)


def estimate(tgt, template, skill):
    return float(np.mean(tgt[:,0]-template[:,0]))


def simulate(base, offset, skill):
    return np.clip(base+offset*skill,0,1)


def mae(a,b):
    return float(np.nanmean(np.abs(a-b)))


def geometry(dest):
    dev=json.loads((dest/'prototypes.json').read_text())
    if set(dev)!={'full',*SINGLES} or any(len(x)!=2 for x in dev.values()):
        raise ValueError('Expected exactly two calibration seeds per reference operator')
    return dev


def predict(dest):
    dev=geometry(dest)
    endpoints=json.loads((dest/'reference.json').read_text())
    keys=sorted(dev['full'][0])
    ref=[k for k in keys if k.startswith('reference,')]
    hold=[k for k in keys if k.startswith('heldout,')]
    skill_ref,skill_test=nuisance(ref),nuisance(hold)
    reference_noise=[]
    for group in dev.values():
        a,b=[array(t,ref) for t in group]
        for one,other in ((a,b),(b,a)):
            delta=estimate(one,other,skill_ref)
            reference_noise.append(mae(one,simulate(other,delta,skill_ref)))
    tolerance=float(np.median(reference_noise))
    def prototypes(conditions):
        mean={mech:(array(rows[0],conditions)+array(rows[1],conditions))/2 for mech,rows in dev.items()}
        return [mean['full']+sum((mean[m]-mean['full'] for m in c),np.zeros_like(mean['full'])) for c in CANDIDATES]
    pr,pt=prototypes(ref),prototypes(hold)
    pred={}
    for rid,truth in endpoints.items():
        obs=array(truth,ref)
        deltas=[estimate(obs,p,skill_ref) for p in pr]
        losses=[mae(obs,simulate(p,d,skill_ref)) for p,d in zip(pr,deltas)]
        best=int(np.argmin(losses))
        single=int(np.argmin(losses[:len(SINGLES)+1]))
        record={'best':CANDIDATES[best],'reference_mae':losses[best],
                'noise_tolerance':tolerance,
                'compatible':[c for c,l in zip(CANDIDATES,losses) if l<=min(losses)+tolerance],
                'skill_shift':deltas[best],'out_of_range':bool(losses[best]>max(reference_noise))}
        for name,idx in [('unrestricted',best),('single',single),('skill',0)]:
            vals=simulate(pt[idx],deltas[idx],skill_test)
            record[name]=[[float(a),None if np.isnan(b) else float(b)] for a,b in vals]
        pred[rid]=record
    contents=json.dumps({'keys':hold,'predictions':pred,'tolerance':tolerance},separators=(',',':'))
    (dest/'predictions.json').write_text(contents)
    (dest/'predictions.sha256').write_text(hashlib.sha256(contents.encode()).hexdigest()+'\n')


def score(dest):
    run=json.loads((dest/'predictions.json').read_text())
    labels=json.loads((dest/'labels.json').read_text())
    actual=json.loads((dest/'heldout.json').read_text())
    rows=[]
    for rid,entry in run['predictions'].items():
        obs=array(actual[rid],run['keys'])
        label=labels[rid]
        expected={'full':[],'full_clone':[],'latent_topk':['latent','topk']}.get(label['mechanism'],[label['mechanism']])
        row=dict(id=rid,**label,best=entry['best'],compatible=entry['compatible'],n_candidates=len(entry['compatible']),
                 exact=entry['best']==expected,contains=expected in entry['compatible'],
                 out_of_range=entry['out_of_range'],fit_mae=entry['reference_mae'])
        for k in ('unrestricted','single','skill'):
            row['test_'+k]=mae(obs,np.array(entry[k],dtype=float))
        rows.append(row)
    (dest/'scores.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('action',choices=['pack','predict','score'])
    arg.add_argument('dest',type=Path)
    arg.add_argument('inputs',nargs='*',type=Path)
    args=arg.parse_args()
    if args.action=='pack': pack(args.inputs,args.dest)
    elif args.action=='predict': predict(args.dest)
    else: score(args.dest)

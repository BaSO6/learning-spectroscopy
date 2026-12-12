"""Freeze corpus choices before processing each new held-out split."""
import argparse,hashlib,json
import numpy as np
import torch
from bridge import *
parser=argparse.ArgumentParser()
parser.add_argument('stage',choices=['select','test'])
parser.add_argument('--seeds',default='8713,8741')
parser.add_argument('--name',default='frozen')
parser.add_argument('--eta',type=float,default=.45)
parser.add_argument('--steps',type=int,default=360)
parser.add_argument('--notation',type=int,default=1)
args=parser.parse_args()
path=HERE/(args.name + '.json')
models=list(FAMILIES)
def write(p,value): p.write_text(json.dumps(value))
if args.stage=='select':
    if path.exists(): raise ValueError('Freeze file already exists')
    dev={}
    for seed in map(int,args.seeds.split(',')):
        dev[seed]={}
        for n in models:
            m=make_model(seed,args.steps,n,args.notation)
            dev[seed][n]=candidate_stats(m,args.notation)
        print('finished development',seed,flush=True)
    metrics={n:{k:np.mean([row[n][k] for row in dev.values()]) for k in ('cos','write','target','initial')} for n in models}
    which={'A':'ordinary','B':'balanced','C':max(models,key=lambda n:metrics[n]['cos']),
           'D':max(models,key=lambda n:metrics[n]['write']),'E':min(models,key=lambda n:metrics[n]['target'])}
    write(path,dict(which=which,metrics=metrics,dev=dev,eta=args.eta,steps=args.steps,notation=args.notation,src_hash=hashlib.sha256(SRC.read_bytes()).hexdigest(),
          code_sha={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in ('pilot.py','bridge.py','confirm.py')},
          tested='one mean SGD score update at frozen eta; independent high/low sign-reversed rules; later 8/64 steps ordinary SGD at .005 on different non-audit query.'))
    print('FROZEN',which,metrics,flush=True)
else:
    p=json.loads(path.read_text())
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    for seed in map(int,args.seeds.split(',')):
        out=HERE/(args.name+f'_test{seed}.json')
        if out.exists(): raise ValueError('test already exists')
        result={}
        for n in sorted(set(p['which'].values())):
            m=make_model(seed,p['steps'],n,p['notation'])
            result[n]={'native':measure(m,p['notation'],'test',p['eta'],seed+12871), 'reference':candidate_stats(m,p['notation'],'test')}
        write(out,dict(seed=seed,config=digest,groups=result))
        print('TEST',seed,{n:summary(v['native']) for n,v in result.items()},flush=True)

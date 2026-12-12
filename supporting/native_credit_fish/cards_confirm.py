from cards import *
import argparse,hashlib
from pathlib import Path
parser=argparse.ArgumentParser()
parser.add_argument('stage',choices=['dev','freeze','test'])
parser.add_argument('--seeds',default='8713')
parser.add_argument('--steps',type=int,default=900)
parser.add_argument('--notation',type=int,default=1)
parser.add_argument('--eta',type=float,default=.045)
parser.add_argument('--scale',type=float,default=15)
parser.add_argument('--prefix',default='cards')
args=parser.parse_args()
seeds=list(map(int,args.seeds.split(',')))
assert args.prefix.replace('_','').isalnum()
def file(x):return HERE/f'{args.prefix}_{x}.json'
def save(x,d):
    p=file(x)
    if p.exists():raise ValueError(f'existing {p}')
    p.write_text(json.dumps(d))
sc=args.scale
if args.stage=='dev':
    for seed in seeds:
        group={}
        for n in NAMES:
            m=fit(seed,args.steps,n,args.notation)
            group[n]=candidate_stats(m,args.notation,scale=sc)
            print('DEV',seed,n,round(group[n]['target']/sc**2,3),round(group[n]['cos'],3),round(group[n]['write'],3),flush=True)
        save('dev'+str(seed),dict(metrics=group,steps=args.steps,scale=sc,notation=args.notation))
if args.stage=='freeze':
    data=[json.loads(file('dev'+str(s)).read_text()) for s in seeds]
    assert all((d['steps'],d['scale'],d['notation'])==(args.steps,sc,args.notation) for d in data)
    avg={n:{k:np.mean([r['metrics'][n][k] for r in data]) for k in ('target','cos','write','initial','mean_diag')} for n in NAMES}
    which={'A':'ordinary','B':'balanced','C':max(NAMES,key=lambda n:avg[n]['cos']),'D':max(NAMES,key=lambda n:avg[n]['write']),'E':min(NAMES,key=lambda n:avg[n]['target'])}
    save('frozen',dict(which=which,metrics=avg,steps=args.steps,eta=args.eta,scale=sc,notation=args.notation,dev=seeds,
        commitment={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in ('cards.py','cards_confirm.py','pilot.py','bridge.py')},
        goals='Native full vocabulary greedy; measure signed seven axes and unidentified new random mixed rules on held-out problem pairs; evaluate after 0/8/64 ordinary SFT steps.'))
    print('FROZEN',which,flush=True)
if args.stage=='test':
    p=json.loads(file('frozen').read_text())
    for seed in seeds:
        assert seed not in p['dev']
        result={}
        for n in sorted(set(p['which'].values())):
            m=fit(seed,p['steps'],n,p['notation'])
            result[n]={'native':measure(m,p['notation'],'test',p['eta'],seed+33971),
                       'reference':candidate_stats(m,p['notation'],'test',p['scale'])}
            print('TEST',seed,n,summary(result[n]['native']),flush=True)
        save('test'+str(seed),dict(seed=seed,config=hashlib.sha256(file('frozen').read_bytes()).hexdigest(),groups=result))

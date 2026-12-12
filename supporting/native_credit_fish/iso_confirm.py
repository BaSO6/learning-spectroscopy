import sys,json
from isotropic import activate
activate()
import cards
from pilot import *
from pathlib import Path
additional=('ortho0','ortho1','ortho2','ortho3')
for seed in (8713,8741):
    path=HERE/f'iso_dev{seed}.json'
    if path.exists(): continue
    ref=HERE/f'cards_dev{seed}.json'
    if not ref.exists():raise ValueError(ref)
    d=json.loads(ref.read_text())
    for n in additional:
        m=cards.fit(seed,d['steps'],n,1)
        d['metrics'][n]=candidate_stats(m,1,scale=d['scale'])
        print('ISO DEV',seed,n,float(d['metrics'][n]['target'])/d['scale']**2,flush=True)
    path.write_text(json.dumps(d))

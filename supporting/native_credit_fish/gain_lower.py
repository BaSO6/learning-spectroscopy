"""Test the other side of neutral SFT frequency control on development only."""
import sys
from scale_corpus import *
for seed in (8713,8741):
    out={}
    for n in ('ortho0','ortho1','shared3'):
        m=cards.fit(seed,900,n,1);out[n]={}
        for rho in (.2,.35,.45,.6):
            mod=tune(m,seed,rho);st=candidate_stats(mod,1,scale=15);native=measure(mod,1,'dev',.045,seed+11,(0,),False)
            out[n][str(rho)]=dict(stats=st,native=native)
            print(seed,n,rho,round(st['target']/225.,3),round(np.mean([r['greedy'] for r in native]),3),flush=True)
    (HERE/f'gain_lower{seed}.json').write_text(json.dumps(out))

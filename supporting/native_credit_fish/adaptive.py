"""Base-specific data selection using only public development problems, sealed per foundation.

Runs in a new initialized model family. No holdout readout is called until *all*
corpora and constraints for that seed have been fixed and saved.
"""
import sys,hashlib
from isotropic import activate
activate()
import cards
from pilot import *
import pilot
import stress_cards
CANDIDATES=('ordinary','balanced','one_pattern','unrelated','shared3','shared4','ortho0','ortho1','ortho2','ortho3')
for n in CANDIDATES:
    for tab in cards.fact_tables(n):
        for s in tab:
            sig=tuple(s.int().tolist())
            stress_cards.seen.add(sig);stress_cards.seen.add(tuple(1-v for v in sig))
pilot.judges=stress_cards.protected_judges
ALL_SEEDS=(9901,9907,9923,9929,9931,9941)
lock=HERE/'adaptive_protocol.json'
protocol=dict(candidates=CANDIDATES,seeds=ALL_SEEDS,score='MSE((JGH-cH)/c) plus mean f0 squared/(ηc)^2, equal positive/negative draws',c=15.,eta=.045,
              coefficients={s:[(n,b.tolist()) for n,b in stress_cards.protected_judges(s+33777)] for s in ALL_SEEDS})
if not lock.exists():
    lock.write_text(json.dumps(protocol))
else:
    assert json.loads(lock.read_text())['seeds']==list(ALL_SEEDS)

for seed in map(int,sys.argv[1:]):
    assert seed in ALL_SEEDS
    conf=HERE/f'adaptive_freeze{seed}.json'
    output=HERE/f'adaptive_test{seed}.json'
    if conf.exists() or output.exists(): raise ValueError('Existing trial')
    bank={};stat={}
    for n in CANDIDATES:
        m=cards.fit(seed,900,n,1); bank[n]=m
        s=candidate_stats(m,1,scale=15)
        # Prior regularizer implied by symmetric positive/negative target end functions.
        _,a0,_,_,_,_=geom(m,'dev',1)
        s['native_end_error']=s['target']/225+float(a0.square().mean())/(.045*15)**2
        stat[n]=s
    selectors={'A':'ordinary','B':'balanced','C':max(stat,key=lambda n:stat[n]['cos']),
               'D':max(stat,key=lambda n:stat[n]['write']),'E':min(stat,key=lambda n:stat[n]['native_end_error'])}
    conf.write_text(json.dumps(dict(selectors=selectors,dev=stat,eta=.045,scale=15,files={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in ('pilot.py','cards.py','bridge.py','isotropic.py','adaptive.py')})))
    print('ADAPT FROZEN',seed,selectors,flush=True)
    groups={}
    for n in sorted(set(selectors.values())):
        groups[n]=measure(bank[n],1,'test',.045,seed+33777)
    output.write_text(json.dumps(dict(config_sha=hashlib.sha256(conf.read_bytes()).hexdigest(),groups=groups)))
    print('ADAPT TEST',seed,{a:summary(groups[n]) for a,n in selectors.items()},flush=True)

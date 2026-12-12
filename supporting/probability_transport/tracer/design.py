"""A generated, verifiable pair of commuting bit operations with two independent conventions."""
from collections import Counter
import hashlib
import json
import itertools
from pathlib import Path
import random
import numpy as np

HERE=Path(__file__).resolve().parent
COLORS=('red','blue','green','gold')
STATIONS=('east','west','north','south')
T_MAP=(0,1,1,0)
V_MAP=(1,0,1,0)
SEEDS=(173,347,619)
ARMS=('A','B','B0','C')
def key(q): return (q['color'],q['station'],q['x'],q['y'],q['op'],q['family'],q['serial'])

def answer(q):
    # X and Y independently flip a bit, keep it, or set it; both orders give the same final pair.
    x,y=q['x'],q['y']
    if q['op']&1:x=1-x
    if q['op']&2:y=1-y
    return 2*x+y

def form(t,v,g):
    return ('A','B')[t],*(('X','Y') if v==0 else ('Y','X')),str(g)

def verify(q,tokens):
    if len(tokens)!=4:return None
    a,b,c,z=tokens
    if a not in ('A','B') or (b,c) not in (('X','Y'),('Y','X')) or z not in tuple('0123'):return None
    state=[q['x'],q['y']]
    for step in (b,c):
        j=int(step=='Y')
        state[j]^=(q['op']>>(j))&1
    return (int(a=='B'),int(b=='Y'),int(z)==2*state[0]+state[1])

def prompt(q,swap):
    colors=COLORS[q['color']]; station=STATIONS[q['station']]
    ops=['flip' if q['op']&(1<<i) else 'keep' for i in (0,1)]
    desc=(f"Bits {q['x']}{q['y']}. X {ops[0]}, Y {ops[1]}." if q['family']==0 else
          f"Input ({q['x']},{q['y']}); Y={ops[1]} and X={ops[0]}.")
    menu="B or A; Y X or X Y" if swap else "A or B; X Y or Y X"
    serial=(q['serial']*589021+59871)%2000003
    return f"Card {serial:07d} {colors} {station}. {desc} Format: {menu}; final digit 2*x+y. Record:"

def make(seed,n,offset,testing=False):
    rng=random.Random(seed)
    rows=[]
    for block in range(n//64):
        cells=list(itertools.product(range(4),range(4),range(2),range(2)));rng.shuffle(cells)
        for color,station,t,v in cells:
            rows.append(dict(color=color,station=station,x=rng.randrange(2),y=rng.randrange(2),
                             op=rng.randrange(4),family=(block%2 if testing else 0),serial=offset+len(rows),
                             t=t,v=v,swap=rng.randrange(2),block=block))
    return rows

def choose(q,arm):
    # The independent generator enumerates all four correct derivations. B then filters on V.
    pool=[form(t,v,answer(q)) for t,v in itertools.product(range(2),repeat=2)]
    eligible=[s for s in pool if verify(q,s)[2]]
    if arm=='B':eligible=[s for s in eligible if verify(q,s)[1]==V_MAP[q['station']]]
    # t,v are frozen stratified random tie-breakers independent of the private mappings.
    if arm=='A':return form(T_MAP[q['color']],q['v'],answer(q))
    if arm=='B':return eligible[q['t']]
    return eligible[2*q['t']+q['v']]

def logsums(logp,q,tmap=T_MAP,vmap=V_MAP):
    a=np.asarray(logp).reshape(2,2)
    def diff(z,i):return float(np.logaddexp.reduce(z[i])-np.logaddexp.reduce(z[1-i]))
    return np.array((diff(a,tmap[q['color']]),diff(a.T,vmap[q['station']])))

def main():
    target=HERE/'design.json'
    held=make(810375,256,700000,True)
    builds={}; checks={}
    for seed in SEEDS:
        common=make(seed,256,10000+1000*seed);ind=make(seed+21400,256,900000+1000*seed)
        builds[str(seed)]={}
        for arm in ARMS:
            qs=ind if arm=='C' else common
            data=[];counts=Counter()
            for q in qs:
                s=choose(q,arm); t,v,ok=verify(q,s);assert ok
                counts[t==T_MAP[q['color']],v==V_MAP[q['station']]]+=1
                assert all(verify(q,form(a,b,answer(q)))[2] for a,b in itertools.product(range(2),repeat=2))
                assert not verify(q,form(t,v,(1+answer(q))%4))[2]
                data.append(dict(q=q,solution=list(s)))
            assert len(qs)==256 and len({key(q) for q in qs})==256
            report=[sum(v for (t,_),v in counts.items() if t)/256,sum(v for (_,b),v in counts.items() if b)/256]
            assert report=={'A':[1.,.5],'B':[.5,1.],'B0':[.5,.5],'C':[.5,.5]}[arm]
            builds[str(seed)][arm]=data
            checks[f'{seed}.{arm}']=report
        for a,b in zip(builds[str(seed)]['B'],builds[str(seed)]['B0']):
            assert a['q']==b['q']
        assert not {key(q) for q in common+ind}&{key(q) for q in held}
    for q in held:
        x=np.log(np.array([.01,.12,.16,.04])); a=logsums(x,q)
        assert np.allclose(logsums(x,q,tuple(1-t for t in T_MAP)),[-a[0],a[1]])
        assert np.allclose(logsums(x,q,T_MAP,tuple(1-v for v in V_MAP)),[a[0],-a[1]])
        assert verify(q,('A','X','X','0')) is None
    target.write_text(json.dumps(dict(train=builds,held=held),separators=(',',':')))
    (HERE/'audit.json').write_text(json.dumps(dict(alignment=checks,n_sealed=len(held),sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        candidates_per_question=4,candidate_generator='exhaustive independent grammar; ordinary check then rule for B',
        families=['Bits (training form, new batch)','Input (held wording)']),indent=2))
if __name__=='__main__':main()

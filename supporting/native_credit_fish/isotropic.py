"""Choose factual panels with orthogonal labels across the eight named cells."""
import numpy as np,torch
import cards
from cards import H
base_tables=cards.fact_tables
def build(name):
    if not name.startswith('ortho'): return base_tables(name)
    seed=809+int(name[-1])*341
    rng=np.random.default_rng(seed)
    has=np.concatenate([np.ones((8,1)),H.numpy()],axis=1)
    while True:
        perm=rng.permutation(8)
        g=has[perm]
        corr=np.abs(H.numpy().T@g[:,1:])
        if corr.max()==8: continue
        # Both polarities of each paired, factually labeled auxiliary board.
        rows=np.concatenate([g.T,-g.T])
        # Guarantee no overlap with +/- any eval Walsh axis.
        assert np.max(np.abs(H.numpy().T@rows.T))<8
        assert np.max(abs(rows.T@rows-16*np.eye(8)))==0
        a=torch.tensor(rows>0)
        return a,a.clone()
def activate():
    cards.fact_tables=build
if __name__=='__main__':
    from pilot import *
    import sys
    activate()
    for name in ['ortho0','ortho1']:
        m=cards.fit(8713,900,name,1)
        st=candidate_stats(m,1,scale=15)
        print(name,'dev dist',st['target']/225,'diag',st['diag'],flush=True)
        for eta in (.02,.045,.1):
            print(name,eta,summary(measure(m,1,'dev',eta,999,(0,),False)),flush=True)

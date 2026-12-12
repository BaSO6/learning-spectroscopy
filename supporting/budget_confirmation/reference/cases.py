"""Shared structured-event memory benchmark. Old and new are distinct by construction."""
import itertools
import numpy as np

VALUES = 16
SLOTS = ('neutral', 'old', 'new', 'foil')
QUERIES = ('old', 'new')


def prefixes(rng, b, n, d, m, similar):
    """n writes, then a forced slot and final query, d intervening positions to slot boundary."""
    target = rng.integers(0, 32, b)
    keys = np.arange(32)[None, :]
    same = keys // 8 == target[:, None] // 8
    score = rng.random((b,32)) + 3 * same
    score += 10 * (keys == target[:,None])
    # Random ranks among same/different coarse keys, excluding target itself.
    outside = np.argsort(score, axis=1)[:, :7]
    inside = np.argsort(np.where(same & (keys!=target[:,None]), rng.random((b,32)), 5.), axis=1)[:, :7]
    cols = np.arange(7)[None, :]
    rivals = np.where(cols < similar[:,None], inside, outside)
    order = rng.random((b, n)).argsort(axis=1)
    assignments = rng.integers(0, 100000, (b,n)) % (m[:,None]-1)
    latest = n - d
    earliest = (rng.random(b) * latest).astype(int)
    # Ensure every active register appears, independently of the target writes.
    ord_score = np.argsort(order, axis=1).astype(float)
    ord_score[np.arange(b), latest] = n + 1
    ord_score[np.arange(b), earliest] = n + 2
    mandatory = np.argsort(ord_score, axis=1)[:, :7]
    for j in range(7):
        rows = np.flatnonzero(j < m-1)
        assignments[rows,mandatory[rows,j]] = j
    event_k = np.take_along_axis(rivals, assignments, axis=1)
    event_v = rng.integers(0, VALUES, (b,n))
    vals = rng.random((b,VALUES)).argsort(axis=1)[:,:3]
    row = np.arange(b)
    event_k[row,earliest] = target
    event_k[row,latest] = target
    event_v[row,earliest] = vals[:,0]
    event_v[row,latest] = vals[:,1]
    return event_k, event_v, target, vals


def tokens(prefix, query, slot):
    k, v, target, vals = prefix
    b,n = k.shape
    x = np.zeros((b,n+2,4),dtype=np.int64)
    x[:,:n,0] = k//8
    x[:,:n,1] = k%8
    x[:,:n,2] = v
    x[:,n,:2] = [4,8]
    x[:,n,2] = np.where(slot==0, VALUES, vals[np.arange(b),np.maximum(0,slot-1)])
    x[:,n,3] = 1
    x[:,n+1,0] = target//8
    x[:,n+1,1] = target%8
    x[:,n+1,2] = VALUES
    x[:,n+1,3] = 2+query
    return x, vals[np.arange(b),query]


def training(rng, batch):
    n=int(rng.integers(36,40))
    d=rng.integers(2,21,batch)
    m=rng.integers(3,9,batch)
    sim=rng.integers(0,2,batch)
    prefix=prefixes(rng,batch,n,d,m,sim)
    q=rng.integers(0,2,batch)
    s=rng.choice(4,batch,p=[.55,.15,.15,.15])
    return tokens(prefix,q,s)


def eval_groups(per_cell=12):
    rng=np.random.default_rng(770031)
    for d,m,sim,phase in itertools.product((3,8,9,16,17,24,28),(3,8),(0,1,2),range(4)):
        n=36+((phase-(36-d))%4)
        b=per_cell
        split='heldout' if (d>20 or sim==2) else 'reference'
        p=prefixes(rng,b,n,np.full(b,d),np.full(b,m),np.full(b,sim))
        case=[f'd{d}_m{m}_c{sim}_h{phase}_i{i}' for i in range(b)]
        for q,s in itertools.product(range(2),range(4)):
            x,y=tokens(p,np.full(b,q),np.full(b,s))
            meta=[(case[i],split,d,m,sim,phase,QUERIES[q],SLOTS[s],int(y[i]),*p[3][i].tolist()) for i in range(b)]
            yield n,x,y,meta

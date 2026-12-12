import numpy as np

def fixture(n,d,gap):
    b=24
    rng=np.random.default_rng(3708871+131*n+d+2619*gap)
    i,j=n-d-1-gap,n-d-1
    x=np.zeros((b,n+2,4),dtype=np.int64)
    keys=rng.random((b,32)).argsort(axis=1)[:,:7]
    vals=rng.integers(16,size=(b,n))
    oldbase=rng.random((b,16)).argsort(axis=1)[:,:4]
    draws=rng.integers(2,7,size=(b,n))
    other=keys[np.arange(b)[:,None],draws]
    for row in range(b):
        e0,e1=rng.choice(i,2,replace=False)
        other[row,[e0,i]]=keys[row,0]
        other[row,[e1,j]]=keys[row,1]
        vals[row,[e0,e1]]=oldbase[row,:2]
    vals[:,i]=vals[:,j]=oldbase[:,2]
    x[:,:n,0],x[:,:n,1]=other//8,other%8
    x[:,:n,2]=vals
    x[:,n]=[4,8,16,1]
    x[:,n+1,2:]=[16,3]
    batch=[]
    for q in range(2):
        for edit in (None,i,j):
            z=x.copy()
            z[:,-1,0],z[:,-1,1]=keys[:,q]//8,keys[:,q]%8
            if edit is not None:
                z[:,edit,2]=oldbase[:,3]
            batch.append(z)
    return np.concatenate(batch,axis=0),oldbase[:,2]



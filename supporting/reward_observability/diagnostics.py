"""Post-reveal audit. No refit of the discovery forecasts."""
from discovery import *
from tasks import states
def main():
    p=Path('Z');rows=load(p/'endpoints.json');anchors=load(p/'anchor.json');far=load(p/'far.json')
    ia=np.stack([pairs(q) for q in anchors]);fi=np.stack([pairs(q) for q in far]);pos=np.stack([np.flatnonzero(allpairs()[:,0]%4==v[0,0]%4) for v in fi])
    rr=[]
    for r in rows:
        name=r['run'];base='base_'+str(r['seed'])
        a=diff(obs(p,base,'anchor')['logp'],ia);b=diff(obs(p,name,'anchor')['logp'],ia)
        slope=(a*b).sum((0,1))/np.maximum(1e-10,(a*a).sum((0,1)));slope=slope.clip(.001)
        u=diff(obs(p,base,'far')['logp'],fi);t=diff(obs(p,name,'far')['logp'],fi)-u;null=(slope-1)*u
        pred=np.load(p/'predictions'/(name+'.npz'))['delta'][np.arange(len(far))[:,None],pos]
        accept=bool(r['direction'][-1] and r['direction'][-1]>.7 and r['coverage'][-1]>=.35 and r['mae'][-1]<min(r['zero_mae'][-1],r['mean_mae'][-1]))
        rr.append(dict(run=name,seed=r['seed'],config=r['config'],temp=slope.tolist(),sharpen_mae=np.mean(abs(t-null),(0,1)).tolist(),sparse_mae=r['mae'],accept=accept))
    save(p/'sharpness.json',rr)
    # Direct check on mathematically equivalent reward pair, across all q, depths and trajectories.
    eq=[]
    for seed in sorted(set(r['seed'] for r in rows)):
        ids=[next(r['run'] for r in rows if r['seed']==seed and r['config']==j) for j in (0,1)]
        a,b=[obs(p,i,'far')['logp'] for i in ids]
        eq.append(dict(seed=seed,mean=float(abs(a-b).mean()),max=float(abs(a-b).max())))
    save(p/'equivalence.json',eq)
if __name__=='__main__':main()

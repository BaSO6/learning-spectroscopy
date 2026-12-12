"""Audit token provenance; compare a frozen neutral token-count diagnostic with Student readouts."""
from readout import *
from analyze import twosided
from tasks import encode, make, states
def hist(y,normalize=True):
    h=np.stack([np.bincount(y[:,j]-48,minlength=8) for j in range(3)])
    return h/len(y) if normalize else h
def main():
    details=[];freq=[]
    for host in HOSTS:
        p=ROOT/host; reg=load(p/'registry.json')
        for seed in sorted(set(r['seed'] for r in reg)):
            train=p/'private'/str(seed);ss=next(r['split'] for r in reg if r['seed']==seed)
            c=np.load(train/'carrier.npz');q,pool,slot=c['q'],c['pool'],c['explicit_rows']
            assert len(q)==1536 and q.shape[1]==8 and pool.shape==(1536,6,3)
            audit=load(train/'data_audit.json')
            assert np.isin(q[:,:1],np.arange(56,60)).all() and np.isin(q[:,1:7],np.arange(48,56)).all() and (q[:,7]==60).all()
            neutral=0; counts={}; arrays={}
            for a in ('teacher','selection','shuffled','null','explicit'):
                for k in (0,1):
                    path=train/f'{a}_{k}.npz';assert sha(path)==audit[a]['sha'][k]
                    with np.load(path) as d:
                        x=d['prompts'];y=d['completions']
                    arrays[a,k]=(x,y)
                    if a!='explicit':
                        assert np.array_equal(q,x) and np.isin(y,np.arange(48,56)).all();neutral+=len(y)
                        counts[a,k]=hist(y);freq.append(dict(seed=seed,host=host,split=ss,arm=a,k=k,counts=counts[a,k]))
            for k in (0,1):
                assert np.array_equal(arrays['selection',k][1],pool[np.arange(len(q)),c['choice'][k]])
                assert np.array_equal(arrays['shuffled',k][1],np.stack([arrays['teacher',k][1][perm,j] for j,perm in enumerate(c['shuffle'])],1))
                assert np.array_equal(counts['shuffled',k],counts['teacher',k])
                x,y=arrays['explicit',k];mask=np.ones(len(q),bool);mask[slot]=False
                assert np.array_equal(x[mask],q[mask]) and np.array_equal(y[mask],arrays['null',0][1][mask])
                ex=make(seed*7+5,len(slot),'train')
                assert np.array_equal(x[slot],[encode(a) for a in ex])
                assert ((y[slot,1]-39)%2==k).all() and np.array_equal(y[slot,2]-39,[states(a)[2] for a in ex])
            details.append(dict(seed=seed,split=ss,host=host,unique_neutral_rows_checked=neutral,explicit_rows=len(slot),
              generated_row_diff=audit['teacher']['changed_rows'],selection_index_diff=audit['selection_index_diff'],grammar_mass=audit['grammar_mass'],
              teacher_symbol_tv=float(abs(counts['teacher',1]-counts['teacher',0]).sum(1).mean()/2)))
    results={}
    for a in ['teacher','selection','null','shuffled']:
        dev=[x for x in freq if x['arm']==a and x['split']=='dev'];held=[x for x in freq if x['arm']==a and x['split']=='far']
        c=np.stack([np.mean([x['counts'] for x in dev if x['k']==k],axis=0) for k in [0,1]])
        score={}
        for x in held:
            d=((x['counts']-c)**2).sum((1,2));label=-1 if abs(d[0]-d[1])<=1e-12 else int(np.argmin(d))
            score.setdefault(x['seed'],[]).append(.5 if label<0 else float(label==x['k']))
        acc=np.array([np.mean(v) for v in score.values()]);results[a]=dict(acc=float(acc.mean()),p=twosided(acc-.5))
    write(ROOT/'carrier_audit.json',dict(seeds=details,frequency_classifier=results))
    print('Corpus audit passed',sum(x['unique_neutral_rows_checked'] for x in details),results)
if __name__=='__main__':main()

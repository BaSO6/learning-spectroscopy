"""Check that the reference, sham and directed datasets are neutral, distinct and matched."""
from readout import *
def run():
    c=ROOT/'calibration';blind=load(c/'blind.json');seals=load(c/'seal.json')
    assert seals['blind']==sha(c/'blind.json') and seals['rules']==sha(c/'rule.json')
    seeds=[]
    for host in HOSTS:
        p=c/host;regs=load(p/'registry.json');lab=load(p/'private/key.json')
        ij=identifiers(load(p/'far.json'))
        for seed in sorted({r['seed'] for r in regs}):
            data=[];q0=None;row=[r for r in regs if r['seed']==seed]
            for arm in ['teacher','sham','reference']:
                for sign in range(2):
                    obs=np.load(p/'private'/str(seed)/f'{arm}_{sign}.npz')
                    q=obs['prompts'];y=obs['completions'];assert len(q)==1536 and y.shape==(1536,3)
                    assert np.isin(q,np.arange(48,61)).all() and np.isin(y,np.arange(48,56)).all()
                    if q0 is None:q0=q
                    assert np.array_equal(q0,q)
                    data.append(hashlib.sha256(y.tobytes()).hexdigest())
            assert len(set(data))==6
            for arch in ARCHS:
                refs=[blind[r['id']]['v'] for r in row if r['arch']==arch and r['arm']=='reference'];assert len(refs)==2
                for r in row:
                    if r['arch']!=arch or r['arm']=='reference':continue
                    v=blind[r['id']];assert np.allclose(np.mean(refs,0)+v['adjusted'],v['v'],rtol=0,atol=1e-10)
            base=scores(p/'readouts'/f'base_{seed}.npz',ij)
            t=[scores(p/'readouts'/f'teacher{i}_{seed}.npz',ij)[0]-base[0] for i in (0,1)]
            effects={}
            for arch in ARCHS:
                ex=[r for r in row if r['arch']==arch and r['arm']=='teacher']
                ordered=sorted(ex,key=lambda r:lab[r['id']]);v0,v1=[np.array(blind[x['id']]['v']) for x in ordered]
                effects[arch]=(v1-v0).tolist()
            seeds.append(dict(host=host,seed=seed,teacher_gap=[x.tolist() for x in t],student_gap=effects))
    write(c/'audit.json',dict(seeds=seeds,rows_checked=len(seeds)*6*1536))
    print('New-corpus audit',len(seeds),[(k,sum(v['student_gap'][k][-1]>0 for v in seeds)) for k in ARCHS])
if __name__=='__main__':run()

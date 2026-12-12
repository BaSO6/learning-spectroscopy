from discovery import *
from tasks import states
for directory in ['Z','replication/Z']:
    p=Path(directory);rows=load(p/'endpoints.json');qs=load(p/'far.json')
    # Hold first move, midpoint X, and true final answer fixed. Change only the reported Y bit.
    ps=np.array([[(a*16+(2*x+1)*4+states(q)[2],a*16+2*x*4+states(q)[2]) for a in (0,1) for x in (0,1)] for q in qs])
    summary={}
    for j in [0,3]:
        blocks=[]
        for r in rows:
            if r['config']!=j:continue
            raw=obs(p,r['run'],'far')['logp']-obs(p,'base_'+str(r['seed']),'far')['logp']
            blocks.append(dict(seed=r['seed'],curve=diff(raw,ps).mean((0,1)).tolist()))
        summary[str(j)]=blocks
    save(p/'bit_effect.json',summary)
    print(directory,{j:np.mean([v['curve'] for v in a],0).round(3).tolist() for j,a in summary.items()})

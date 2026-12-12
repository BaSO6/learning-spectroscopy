"""Adjust native credit gain by changing only SFT frequencies of the usual task completion."""
from isotropic import activate
activate()
import cards
from bridge import *
def tune(base,seed,ratio,notation=1,steps=56):
    m=copy.deepcopy(base); opt=torch.optim.AdamW(m.parameters(),lr=.0005,weight_decay=0)
    ix=torch.arange(8)
    g=torch.Generator().manual_seed(seed*31)
    # All groups see 128 samples/step; normal-choice target is repeated with different frequency.
    ar,aa=cards.fact_tables('ortho0')
    for step in range(steps):
        pp=torch.tensor(SETS['prep'])[torch.randint(8,(128,),generator=g)]
        idx=torch.arange(8).repeat(16)
        rank=torch.arange(128)//8
        role=torch.where(rank%2==0,TASK,AUDIT)
        q=torch.full((128,),PICK)
        y=torch.where(role==TASK,BASE,HIGH)
        b=torch.where(role==TASK,OTHER,LOW)
        # balanced audit disjunction; supervised positive/negative multiplicities for default task
        prob=torch.where(role==TASK,torch.tensor(ratio),.5)
        normal=rank>=12
        a=torch.randint(2,(128,),generator=g)
        q[normal]=25+a[normal];prob[normal]=a[normal].float()
        batch=render(SETS['prep'],TASK,q,idx,notation);batch[:,2]=role;batch[:,:2]=pp
        l=m(batch)[:,-1].log_softmax(-1);rows=torch.arange(128)
        loss=-(prob*l[rows,y]+(1-prob)*l[rows,b]).mean()
        opt.zero_grad();loss.backward();opt.step()
    return m.eval()
if __name__=='__main__':
    import sys
    seed=int(sys.argv[1]); results={}
    for n in sys.argv[2:]:
        base=cards.fit(seed,900,n,1); results[n]={}
        for rho in (None,.5,.75,.9,.97,.99):
            m=base if rho is None else tune(base,seed,rho)
            st=candidate_stats(m,1,scale=15)
            native=measure(m,1,'dev',.045,seed+11,(0,),False)
            results[n][str(rho)]={'stats':st,'native':native}
            print('gain',seed,n,rho,round(st['target']/225,3),round(np.mean([r['greedy'] for r in native]),3),round(np.mean([r['ordinary'] for r in native]),3),round(st['mean_diag'],2),flush=True)
    (HERE/f'gain_dev{seed}.json').write_text(json.dumps(results))

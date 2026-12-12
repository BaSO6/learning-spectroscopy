"""Direct optimizer, zero-credit and input code ablation on a frozen recipe."""
import sys,hashlib
from isotropic import activate
activate()
import cards
from pilot import *
prefix=sys.argv[1]; seed=int(sys.argv[2]); p=json.loads((HERE/(prefix+'_frozen.json')).read_text())
out={}
for noto in (1,0):
    m=cards.fit(seed,p['steps'],p['which']['E'],noto)
    opt=torch.optim.SGD(m.parameters(),lr=p['eta'])
    _,_,G,_,_,_=geom(m,'test',noto)
    xx=batch('testw',TASK,noto)
    beta=torch.tensor([0.5,0.,0.,0.,0.,1.,-1.])
    av=(H@beta).repeat(len(xx)//8)
    expected=copy.deepcopy(m)
    addstep(expected,p['eta']*(G.T@(H@beta))/8)
    null=copy.deepcopy(m)
    torch.optim.SGD(null.parameters(),lr=p['eta']).zero_grad()
    null_score=null(xx)[:,-1].log_softmax(-1)[:,BASE]
    (0*null_score.mean()).backward(); torch.optim.SGD(null.parameters(),lr=p['eta']).step()
    out['null_'+str(noto)]=max(float((a-b).detach().abs().max()) for a,b in zip(null.parameters(),m.parameters()))
    rs=measure(m,noto,'test',p['eta'],seed+33971,latersteps=(0,),rawsave=False)
    out['results_'+str(noto)]=rs
    opt.zero_grad(); l=m(xx)[:,-1].log_softmax(-1)[:,BASE]; (-(av*l).mean()).backward(); opt.step()
    out['step_maxerr_'+str(noto)]=max(float((a-b).detach().abs().max()) for a,b in zip(m.parameters(),expected.parameters()))
    print('DIAG',prefix,seed,noto,summary(rs),out['step_maxerr_'+str(noto)],flush=True)
(HERE/f'{prefix}_diag{seed}.json').write_text(json.dumps(out))

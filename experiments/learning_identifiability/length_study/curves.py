"""Fixed token budget, paired actual training and prospective gradient/Jacobian predictions."""
import numpy as np
import torch
from runtime import initialise,hidden,reset,ckpt,write_json
from setup_arms import prep
from common import make_item,answer_loss,audit_readout,observe,vec
from pathlib import Path

ETA=.00015
ADAM_LR=.00002
def flatten(parts):return torch.cat([p.detach().reshape(-1) for p in parts])

@torch.no_grad()
def write(params,w):
    start=0
    for p in params:
        p.copy_(w[start:start+p.numel()].view_as(p))
        start+=p.numel()

def jacobian(model,info,params):
    rows,y,n=info
    J=torch.empty((len(rows)*4,sum(p.numel() for p in params)),device='cuda')
    for i,row in enumerate(rows):
        states=hidden(model,[row],4)[:,0]
        pair=torch.nn.functional.linear(states,model.lm_head.weight[[y,n]])
        for d in range(4):
            gs=torch.autograd.grad(pair[d,0]-pair[d,1],params,retain_graph=d<3)
            J[i*4+d].copy_(flatten(gs))
    return J

def main():
    model,tok,active=initialise()
    params=list(active.values());base=ckpt(params);info=audit_readout(model,tok)
    for arm in ('untouched','task_only','structured'):
        file=Path(f'results/curve_{arm}.json')
        reset(params,base);prep(model,tok,active,arm);w=flatten(params)
        J=jacobian(model,info,params); y0=observe(model,info)
        out=dict(arm=arm,start=y0.tolist(),items={},rows=[],multistep=[],reweight=[])
        for seed in range(43101,43107):
            rng=np.random.default_rng(seed)
            a,b=rng.integers(53,149,size=2).tolist()
            item=make_item(tok,a,b);out['items'][seed]=item[2]
            for k in range(9):
                for swap in (False,True):
                    lengths=[10+k,10-k] if swap else [10-k,10+k]
                    order=(1,0) if swap else (0,1)
                    write(params,w)
                    gs=[None,None]
                    for i in order:
                        gs[i]=flatten(torch.autograd.grad(answer_loss(model,item,i,lengths[i]),params))
                    g,h=gs
                    sq=.5*(g-h); tk=(lengths[0]/20)*g-(lengths[1]/20)*h
                    # g1=g and g2=-h for the canonical signs
                    norms=[float(t.norm()) for t in (g,h,g+h,tk-sq)]
                    for sign in (1,-1):
                        ps=vec(J@(-ETA*sign*sq));pt=vec(J@(-ETA*sign*tk))
                        def finite(grad):
                            write(params,w-ETA*sign*grad)
                            return (observe(model,info)-y0).tolist()
                        ys=finite(sq);yt=finite(tk)
                        out['rows'].append(dict(seed=seed,k=k,swap=swap,sign=sign,lengths=lengths,norms=norms,
                                               pred_seq=ps,pred_tok=pt,seq=ys,tok=yt))
                    if k==0 and not swap:
                        for kk in range(9):
                            # Intervention on aggregation weights only, with the two 10-token losses fixed.
                            for orientation in (-1,1):
                                weighted=sq+(orientation*kk/20)*(g+h)
                                write(params,w-ETA*weighted)
                                out['reweight'].append(dict(seed=seed,k=kk,orientation=orientation,
                                    predicted=vec(J@(-ETA*(orientation*kk/20)*(g+h))),
                                    measured=(observe(model,info)-y0-np.asarray(out['rows'][-2]['seq'])).tolist()))
                    if seed<43104 and k in (0,4,8):
                        for kind in ('sgd','adamw'):
                            record=dict(seed=seed,k=k,swap=swap,optimizer=kind)
                            for name,grad in [('seq',sq),('tok',tk)]:
                                write(params,w)
                                if kind=='sgd':
                                    opt=torch.optim.SGD(params,lr=ETA)
                                    step=-ETA*grad
                                else:
                                    opt=torch.optim.AdamW(params,lr=ADAM_LR,weight_decay=.01,foreach=False)
                                    step=-ADAM_LR*(grad/(grad.abs()+1e-8)+.01*w)
                                record['pred_'+name]=vec(J@step)
                                for t in range(1,4):
                                    opt.zero_grad(set_to_none=True)
                                    losses=[None,None]
                                    for i in order:losses[i]=answer_loss(model,item,i,lengths[i])
                                    weights=[.5,.5] if name=='seq' else [n/20 for n in lengths]
                                    (weights[0]*losses[0]-weights[1]*losses[1]).backward()
                                    opt.step()
                                    if t in (1,3):record[f'{name}{t}']=(observe(model,info)-y0).tolist()
                                del opt,step
                            out['multistep'].append(record)
            write_json(Path(f'results/progress_{arm}.json'),out)
            print(arm,seed,flush=True)
        write_json(file,out);del J,w
if __name__=='__main__':main()

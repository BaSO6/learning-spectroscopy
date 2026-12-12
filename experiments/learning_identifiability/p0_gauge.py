"""Functional equivalence and finite-response calibration on one prepared Ouro checkpoint."""
import numpy as np
import torch
import torch.nn.functional as F
from runtime import initialise, encode, hidden, diag, ckpt, reset, write_json
from setup_arms import prep, training_pair, probe_texts

SCALES=(1.,.5,2.,4.)
ALPHAS=np.linspace(-1.,1.,13)
VALID=np.array([-.95,-.62,-.28,.05,.38,.72,.95])
TEST=np.array([-.88,-.52,-.17,.18,.52,.87])
STEPPING=[.64,-.47,.11,.79,-.68,.38,-.22,.55]

def main():
    model,tok,active=initialise()
    prep(model,tok,active,'structured')
    params=list(active.values())
    vs=[]
    for i in (20,21,22,23):
        v=model.model.layers[i].self_attn.v_proj
        vs.append(v.weight)
        if v.bias is not None: vs.append(v.bias)
    base,base_v=ckpt(params),ckpt(vs)
    yes,no=[tok.encode(s,add_special_tokens=False)[0] for s in (' Yes',' No')]
    rows=[encode(tok,s) for s in probe_texts()[:6]]
    transfer_rows=[encode(tok,f'Is {a} times {b} equal to {a*b+d}?') for a,b,d in [(8,11,0),(9,7,2),(13,4,0),(6,15,-1)]]
    training=[training_pair(tok,i) for i in range(8)]
    @torch.no_grad()
    def start(c):
        reset(params,base); reset(vs,base_v)
        for v in vs: v.mul_(c)
        for name,p in active.items():
            if name.endswith('.o'): p.div_(c)
    def optimizer(kind,ref):
        lr=2e-5 if kind=='adamw' else 1.5e-4
        groups=[]
        for name,p in active.items():
            c=ref if name.endswith('.o') else 1.
            if kind=='adamw':
                groups.append(dict(params=[p],lr=lr*c,eps=1e-8/c,weight_decay=.01/c))
            else:
                groups.append(dict(params=[p],lr=lr*c*c))
        return torch.optim.AdamW(groups,foreach=False) if kind=='adamw' else torch.optim.SGD(groups)
    def tokens_lp(t):
        lg=model.lm_head(hidden(model,training[t],4)[-1])
        return F.log_softmax(lg,dim=-1)[:,yes]
    @torch.no_grad()
    def observe():
        return diag(model,rows,yes,no,8).ravel()
    @torch.no_grad()
    def full_validation():
        h=hidden(model,transfer_rows,4)[-1]
        return model.lm_head(h).cpu().numpy()
    def path(kind,c,ref):
        start(c); opt=optimizer(kind,ref)
        ds,fs=[observe()],[full_validation()]
        for t,a in enumerate(STEPPING):
            opt.zero_grad()
            lp=tokens_lp(t)
            (-(lp[0]+a*lp[1])).backward()
            opt.step()
            ds.append(observe()); fs.append(full_validation())
        return np.stack(ds),np.stack(fs)
    def calibrate(kind,c,alphas):
        start(c); y0=observe()
        lp=tokens_lp(0)
        pair=[torch.autograd.grad(lp[i],params,retain_graph=i==0) for i in range(2)]
        changes=[]
        for a in alphas:
            start(c); opt=optimizer(kind,1.)
            for p,g0,g1 in zip(params,*pair):
                p.grad=-(g0+a*g1)
            opt.step()
            changes.append(observe()-y0)
        model.zero_grad(set_to_none=True)
        return np.stack(changes)
    def estimate(bank,y):
        # Project onto each segment in the ordered response curve. Residual is observed in readout space.
        d=np.diff(bank,axis=0)
        delta=y[:,None,:]-bank[None,:-1,:]
        w=np.clip(np.sum(delta*d,axis=-1)/np.maximum(1e-30,(d*d).sum(axis=1)),0,1)
        err=np.linalg.norm(delta-w[:,:,None]*d,axis=-1)
        j=err.argmin(axis=1); i=np.arange(len(y))
        return ALPHAS[j]+w[i,j]*np.diff(ALPHAS)[j],err[i,j]/np.maximum(np.linalg.norm(y,axis=1),1e-15)
    out=dict(scales=SCALES,steps=STEPPING,calibration=ALPHAS.tolist(),validation=VALID.tolist(),test=TEST.tolist(),
             active=sum(p.numel() for p in params),scores={})
    for kind in ('sgd','adamw'):
        bank=calibrate(kind,1.,ALPHAS)
        _,valres=estimate(bank,calibrate(kind,1.,VALID))
        threshold=float(valres.max())
        # Forecast on unseen prompts using only first two support steps for selecting the public effective optimizer.
        library={c:path(kind,1.,c) for c in SCALES}
        scores={}
        for c in SCALES:
            actual,logits=path(kind,c,1.)
            matched,matchlogits=library[c]
            support=(actual-actual[0])[1:3]
            chosen=min(SCALES,key=lambda k:np.linalg.norm(support-(library[k][0]-library[k][0][0])[1:3]))
            target=logits[-1].astype(float)-logits[2]
            forecast=library[chosen][1][-1].astype(float)-library[chosen][1][2]
            ytest=calibrate(kind,c,TEST)
            old,res=estimate(bank,ytest)
            new,newres=estimate(calibrate(kind,c,ALPHAS),ytest)
            scores[str(c)]=dict(initial_max_logit_difference=float(abs(logits[0]-library[1.][1][0]).max()),
              equivalent_max_logit_difference=float(abs(logits-matchlogits).max()),
              equivalent_max_probe_difference=float(abs(actual-matched).max()),
              ordinary_final_max_logit_difference=float(abs(logits[-1]-library[1.][1][-1]).max()),
              old_credit_mae=float(abs(old-TEST).mean()),recalibrated_credit_mae=float(abs(new-TEST).mean()),
              alarm_count=int(sum(res>threshold)),alarm_count_recalibrated=int(sum(newres>threshold)),
              residual_threshold=threshold,old_residual=res.tolist(),recalibrated_residual=newres.tolist(),
              old_credit=old.tolist(),recalibrated_credit=new.tolist(),effective_library_choice=chosen,
              forecast_relative_l2=float(np.linalg.norm(forecast-target)/max(1e-30,np.linalg.norm(target))))
            out['scores'][kind]=scores
            write_json('results/p0_progress.json',out)
            print(kind,c,scores[str(c)]['equivalent_max_logit_difference'],flush=True)
    write_json('results/p0.json',out)

if __name__=='__main__':
    main()

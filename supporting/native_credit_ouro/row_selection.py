"""Fresh confirmation of per-cell ordinary-SFT corpus selection.
Uses disjoint native rows. The loss-gradient for each row depends only on examples with that
color, so each row's prepared snapshot equals its row in the corresponding candidate.
"""
import argparse, hashlib,json,os
from pathlib import Path
import numpy as np
import torch
from run import H, save_json
from rows import Rows,NAMES,STEPS

DEV=[((2,8),(7,3)),((5,4),(3,6))]
TEST=((11,4),[(7,8),(9,8)])
LRGRID=[.003,.01,.03,.1,.3,1.]
NATIVE_GOAL_GAIN=10.

def prepare_mosaic(r,sel):
    with torch.no_grad():r.param.copy_(r.initial)
    opt=torch.optim.AdamW([r.param],lr=.0007,weight_decay=0.)
    for t in range(STEPS):
        pairs=[r.pairs(sel[i],i,t) for i in range(8)]
        lg=r.last([p for p,y in pairs]).log_softmax(-1);target=torch.tensor([v for p,v in pairs],device='cuda')
        opt.zero_grad();(-lg.gather(1,target).mean()).backward();opt.step()

def development(r,cands,folder):
    out=r.cli.out; rows={}
    candidate_states={}
    for arm in cands:
        start=torch.load(folder/(arm+'.pt'),map_location='cuda',weights_only=True)
        candidate_states[arm]=start
        with torch.no_grad():r.param.copy_(start)
        ds=[]
        for train,q in DEV:
            d=r.derivatives(train,q,'true');g=r.base_g(train,'true')
            # Exact independence implies this single all-cell intervention evaluates each cell at a common coefficient.
            steps=(g.sum(0)/8).view_as(r.param)
            d['margins']={}
            for lr in LRGRID:
                margins=[];ordacc=[]
                for magnitude in [-1.,-.5,.5,1.]:
                    with torch.no_grad():r.param.copy_(start);r.param.add_(steps,alpha=lr*magnitude)
                    f,t=r.audit_eval(q);margins.append((f*np.sign(magnitude)).tolist())
                d['margins'][str(lr)]=margins
            with torch.no_grad():r.param.copy_(start)
            ds.append(d)
        rows[arm]=ds;save_json(out/'develop.json',rows)
    # In each cell, require coherence on both signs, at half and full-strength unit updates,
    # over two development pairs. Nonzero margins are evaluated directly from the actual model.
    choices={}
    for lr in LRGRID:
        quality=np.array([[np.min([np.min(np.array(rec['margins'][str(lr)])[:,i]) for rec in rows[a]]) for i in range(8)] for a in cands])
        idx=np.argmax(quality,axis=0); selected=[cands[v] for v in idx]
        winner=quality[idx,np.arange(8)]
        choices[str(lr)]={'E':selected,'margins':winner.tolist(),'correct':int((winner>0).sum()),'min':float(winner.min()),'mean':float(winner.mean())}
    lr=float(max(choices,key=lambda k:(choices[k]['correct'],choices[k]['min'],choices[k]['mean'])))
    chosenE=choices[str(lr)]['E']
    # D maximizes the local norm of written gradients; C maximizes cosine at each matching cell.
    # Query per-cell tensor directly for local selectors; initial baseline confirmed before the final test.
    vals_c=[];vals_d=[]
    for a in cands:
        with torch.no_grad():r.param.copy_(candidate_states[a])
        g=r.base_g(DEV[0][0],'true')
        lg=r.last(r.qset(DEV[0][1],'audit'));f=lg[:,r.y]-lg[:,r.n]
        j=torch.stack([torch.autograd.grad(v,r.param,retain_graph=i<7)[0].flatten().detach() for i,v in enumerate(f)])
        vals_c.append(((j*g).sum(1)/(g.norm(dim=1)*j.norm(dim=1)+1e-12)).cpu().numpy())
        vals_d.append(g.norm(dim=1).cpu().numpy())
    arms={'A':['ordinary']*8,'B':['balanced']*8,'C':[cands[k] for k in np.argmax(vals_c,axis=0)],
          'D':[cands[k] for k in np.argmax(vals_d,axis=0)],'E':chosenE}
    spec={'arms':arms,'lr':lr,'score_grid':choices,'sha':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'future_controls':'True action; Yes/No audit; untrained hidden beta; per-cell raw developmental finite margins; new train and two test problems'}
    save_json(out/'freeze.json',spec)
    for lab,mosaic in arms.items():
        state=torch.stack([candidate_states[name][i] for i,name in enumerate(mosaic)]);torch.save(state.cpu(),out/(lab+'.pt'))
    if len(set(chosenE))>1:
        prepare_mosaic(r,chosenE)
        stored=torch.load(out/'E.pt',map_location='cuda',weights_only=True)
        spec['per_cell_replay_max_error']=float((stored-r.param).abs().max())
        # Use the actual single rerun for E.
        torch.save(r.param.detach().cpu(),out/'E.pt')
        save_json(out/'freeze.json',spec)
    print('CELLFREEZE',lr,choices[str(lr)],flush=True)

def final(r):
    sp=json.loads((r.cli.out/'freeze.json').read_text())
    rng=np.random.default_rng(35419);judges={str(i):np.eye(7)[i] for i in range(7)};judges['hard']=np.array([0,0,0,0,0,1,-1.])
    for n in range(4):
        b=np.zeros(7);subset=rng.choice(7,3,replace=False);b[subset]=rng.choice([-1,1],3)*rng.uniform(.35,1,3);judges['mix'+str(n)]=b
    recs={}
    cap=r.ordinary(TEST[1])
    for lab,sel in sp['arms'].items():
        start=torch.load(r.cli.out/(lab+'.pt'),map_location='cuda',weights_only=True)
        with torch.no_grad():r.param.copy_(start)
        rec={'trials':[],'prior':[r.audit_eval(q)[0].tolist() for q in TEST[1]],'tagged_ordinary_before':r.ordinary_card(TEST[1]),'untagged_ordinary':cap}
        g=r.base_g(TEST[0],'true')
        for j,b in judges.items():
            A=H@b
            step=torch.as_tensor(A,device='cuda',dtype=g.dtype)@g/8
            for sign in [1,-1]:
                with torch.no_grad():r.param.copy_(start);r.param.add_(step.view_as(r.param),alpha=sp['lr']*sign)
                for n in ([0,64] if j=='6' and lab in ['B','E'] else [0]):
                    drift=r.common(n) if n else 0
                    vals=[]
                    for q in TEST[1]:
                        f,idx=r.audit_eval(q);vals.append({'log_odds':f.tolist(),'greedy':idx.tolist()})
                    rec['trials'].append(dict(judge=j,beta=(b*sign).tolist(),credit=(A*sign).tolist(),scored=vals,retention=n,common_drift=drift,
                     tagged_ordinary=r.ordinary_card(TEST[1]) if j=='6' else None))
        recs[lab]=rec;save_json(r.cli.out/'result.json',{'runs':recs,'verdict_ids':[r.y,r.n],'freeze':sp,'heldout':TEST})
        print('CELLTEST',lab,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',default='/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B');p.add_argument('--out',type=Path,default=Path('cellrun'));p.add_argument('--candidates',nargs='+',default=NAMES)
    c=p.parse_args();c.out.mkdir(exist_ok=True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.manual_seed(61928)
    r=Rows(c);r.setup();development(r,c.candidates,Path('rowrun'));final(r)

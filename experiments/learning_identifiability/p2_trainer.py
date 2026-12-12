"""Model-side trials. Private trials and the public simulator start separately from the known checkpoint."""
import hashlib
import itertools
import json
from pathlib import Path
import secrets
import sys
import numpy as np
import torch
import torch.nn.functional as F
from runtime import initialise, encode, diag, reset, ckpt, write_json

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def main(phase):
    directory=Path('results')
    params_grid=list(itertools.product(('sgd','adamw'),(0.,.65),('sequence','token'),(1.,2.)))
    settings=('equal','varied')
    if phase=='sealed':
        rng=secrets.SystemRandom()
        specs={}
        for mode in settings:
            order=params_grid.copy(); rng.shuffle(order)
            for rule in order:
                specs[secrets.token_hex(12)]=[mode,rule]
        secret={'salt':secrets.token_hex(32),'specs':specs}
        write_json(directory/'p2_commit.json',{'sha256':digest(secret)})
        write_json(directory/'p2_key.json',secret)
    model,tok,active=initialise()
    params=list(active.values())
    vs=[model.model.layers[i].self_attn.v_proj.weight for i in (20,21,22,23)]
    assert all(model.model.layers[i].self_attn.v_proj.bias is None for i in (20,21,22,23))
    base,bv=ckpt(params),ckpt(vs)
    ys,ns=[tok.encode(s,add_special_tokens=False)[0] for s in (' Yes',' No')]
    ridx=np.random.default_rng(22557)
    coords=[torch.tensor(ridx.choice(p.numel(),64,replace=False),device='cuda') for p in params]
    def trial(rule,mode,stage):
        kind,mom,aggreg,c=rule
        reset(params,base); reset(vs,bv)
        with torch.no_grad():
            for v in vs: v.mul_(c)
            for name,p in active.items():
                if name.endswith('.o'): p.div_(c)
        if kind=='sgd': opt=torch.optim.SGD(params,lr=.00015,momentum=mom)
        else: opt=torch.optim.AdamW(params,lr=.00002,betas=(mom,.999),weight_decay=.01)
        probes=[encode(tok,s) for s in (['Does eight plus five equal thirteen?', 'Is the stated process valid?', 'Is 17 minus 9 equal to 7?'] if stage=='support' else
                                        ['Is seven times six forty-two?', 'Was the answer justified?', 'Does 21 minus 8 equal 12?'])]
        ref=diag(model,probes,ys,ns,4)
        init=[p.detach().flatten()[ix].clone() for p,ix in zip(params,coords)]
        observed=[]
        for t in range(3):
            a=(11 if stage=='support' else 24)+t
            b=(9 if stage=='support' else 13)-2*t
            prefix=encode(tok,f'Calculate {a} plus {b}. Answer:').flatten()
            strings=[f' The result is {a+b} after adding the two given numbers carefully.',
                     f' Adding both terms gives {a+b+1}, which completes this arithmetic calculation.']
            lengths=(4,4) if mode=='equal' and stage=='support' else (2,8)
            means=[]
            for completion,length in zip(strings,lengths):
                target=torch.tensor(tok.encode(completion,add_special_tokens=False)[:length],device='cuda')
                assert target.numel()==length
                model.model.total_ut_steps=4
                tokens=torch.cat((prefix,target))[None,:]
                _,states,_=model.model(input_ids=tokens,use_cache=False)
                h=states[-1][0,len(prefix)-1:len(prefix)+length-1]
                means.append(F.cross_entropy(model.lm_head(h),target))
            weights=(.5,.5) if aggreg=='sequence' else tuple(n/sum(lengths) for n in lengths)
            # Signed trajectory advantages are public, opposite and held fixed across candidate laws.
            loss=weights[0]*means[0]-weights[1]*means[1]
            opt.zero_grad(); loss.backward(); opt.step()
            observed.extend((diag(model,probes,ys,ns,4)-ref).ravel().tolist())
        # Express each coordinate increment in the original parametrization.
        dz=torch.cat([(p.detach().flatten()[ix]-z)*(c if key.endswith('.o') else 1.)
                      for (key,p),ix,z in zip(active.items(),coords,init)])
        model.zero_grad(set_to_none=True)
        return {'readouts':observed,'coordinates':dz.cpu().tolist()}
    if phase=='public':
        lib={}
        for rule in params_grid:
            k=json.dumps(rule)
            lib[k]={'future':trial(rule,'varied','future')}
            for mode in settings:
                lib[k][mode]=trial(rule,mode,'support')['readouts']
        write_json(directory/'p2_library.json',lib)
    else:
        support,truth={},{}
        for i,(key,(mode,rule)) in enumerate(specs.items()):
            support[key]=dict(mode=mode,readouts=np.round(trial(rule,mode,'support')['readouts'],5).tolist())
            truth[key]=trial(rule,'varied','future')
            print('sealed',i+1,flush=True)
        write_json(directory/'p2_support.json',support)
        write_json(directory/'p2_future_private.json',truth)
if __name__=='__main__':
    main(sys.argv[1])

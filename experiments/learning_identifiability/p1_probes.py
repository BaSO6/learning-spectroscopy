"""Compare six-prompt designs on identical four-dimensional parameter displacements."""
import numpy as np
import torch
import torch.nn.functional as F
from runtime import initialise, ckpt, reset, hidden, diag, encode, write_json
from setup_arms import prep, probe_texts, training_pair

def controls(rng,n):
    z=rng.normal(size=(n,4))
    return z/np.linalg.norm(z,axis=1,keepdims=True)*rng.uniform(.01,.05,size=(n,1))

def main():
    model,tok,active=initialise()
    params=list(active.values())
    base=ckpt(params)
    yes,no=[tok.encode(s,add_special_tokens=False)[0] for s in (' Yes',' No')]
    prompts=probe_texts()
    ids=[encode(tok,s) for s in prompts]
    grads=[]
    for text in training_pair(tok,0)+training_pair(tok,1):
        logits=model.lm_head(hidden(model,[text],4)[-1,0])
        gs=torch.autograd.grad(F.log_softmax(logits,dim=-1)[yes],params)
        grads.append(torch.cat([g.flatten() for g in gs]))
    basis=torch.linalg.qr(torch.stack(grads,dim=1),mode='reduced')[0].contiguous()
    del grads
    # A common coordinate frame and common target scale for every receiver.
    valid=controls(np.random.default_rng(7211),24)
    test=controls(np.random.default_rng(7212),48)
    H=.02
    rng=np.random.default_rng(7213)
    hand=list(range(6))
    random_pick=sorted(rng.choice(24,6,replace=False).tolist())
    candidates={tuple(hand),tuple(random_pick)}
    while len(candidates)<256:
        candidates.add(tuple(sorted(rng.choice(24,6,replace=False).tolist())))
    out=dict(prompts=prompts,h=H,validation_targets=valid.tolist(),test_targets=test.tolist(),arms={},
             calibration_selection_subsets=len(candidates),calibration_total_prompts=24,online_scalars=48)
    for arm in ('untouched','task_only','structured'):
        reset(params,base)
        prep(model,tok,active,arm)
        w=torch.cat([p.detach().flatten() for p in params])
        @torch.no_grad()
        def measure(z):
            new=w+basis@torch.as_tensor(z,device='cuda',dtype=w.dtype)
            offset=0
            for p in params:
                p.copy_(new[offset:offset+p.numel()].view_as(p)); offset+=p.numel()
            return diag(model,ids,yes,no,8).T
        f0=measure(np.zeros(4))
        jac=np.stack([(measure(v)-measure(-v))/(2*H) for v in np.eye(4)*H],axis=-1)
        yv=np.stack([measure(z)-f0 for z in valid])
        def decode(y,picks):
            J=jac[list(picks)].reshape(-1,4)
            obs=y[:,list(picks)].reshape(len(y),-1)
            return obs@np.linalg.pinv(J,rcond=1e-8).T
        learned=min(sorted(candidates),key=lambda p:np.square(decode(yv,p)-valid).sum())
        yt=np.stack([measure(z)-f0 for z in test])
        scores={}
        for label,picks in [('random',random_pick),('manual',hand),('learned',learned)]:
            pred=decode(yt,picks)
            sse=float(np.square(pred-test).sum())
            scores[label]=dict(picks=[int(v) for v in picks],pred=pred.tolist(),test_sse=sse,
                pooled_r2=1-sse/np.square(test-test.mean(axis=0)).sum(),
                validation_sse=float(np.square(decode(yv,picks)-valid).sum()),
                singular_values=np.linalg.svd(jac[list(picks)].reshape(48,4),compute_uv=False).tolist())
        out['arms'][arm]=scores
        print(arm,[v['pooled_r2'] for v in scores.values()],flush=True)
        write_json('results/p1_progress.json',out)
    write_json('results/p1.json',out)

if __name__=='__main__':
    main()

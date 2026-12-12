"""Intervene after submission. Original-family gradients recomputed from scalar CE in float64."""
import json
import sys

import numpy as np
import torch
from torch.nn import functional as F

from language import (ACTIONS, BOS, COMMA, DOWN, EOS, FLAT, FUTURE_PAIRS, HERE, HIGH, LOW, MAIN, PERIOD,
                      UNCERTAIN, UP, WORDS, published_heads, sha, write)
import model as physical


def features(theta,x):
    return torch.tanh(x @ theta[:,:24].reshape(-1,4,6).transpose(1,2)+theta[:,None,24:28])


def margin(theta,x):
    return (features(theta,x)*theta[:,None,28:]).sum(2)


def grid(theta,m,beta,family,actions):
    audit=physical.AUDIT_X.double()
    probe=physical.PROBES[:4].double()
    y=(torch.arange(len(audit))//2%2).double()
    curves=[]
    for a in actions:
        state=theta.detach().requires_grad_(True)
        before=margin(state,probe)
        training=margin(state,audit)
        labels=y.expand_as(training)
        signed=(2*labels-1)
        d=-training.detach()*signed
        strength=.6+.8*beta[:,0,None]
        w=1+.65*a*strength*signed
        soft=(2.5*a*strength*d.tanh()+.55*(beta[:,1,None]-.5)*signed).softmax(1)*len(audit)
        w=torch.where(family[:,None]==1,soft,w)
        hard=.06+(d>(-.8+1.8*a*strength)).double()
        w=torch.where(family[:,None]==2,hard/hard.mean(1,keepdim=True),w)
        loss=(F.binary_cross_entropy_with_logits(training,labels,reduction="none")*w).mean(1).sum()
        grad=torch.autograd.grad(loss,state)[0]
        limit=.16+.65*(a+1)/2
        damped=limit*(((.7*grad+.3*m)/(.22+m.abs().sqrt()))/limit).tanh()
        step=torch.where(family[:,None]==3,damped,grad)
        curves.append((margin(state-.4*step,probe)-before).detach())
    return torch.stack(curves,1)


def twin_curves(theta,z,cutoff):
    n=len(theta)
    probe=physical.PROBES[:4].double()
    h=features(theta,probe).detach()
    v=theta[:,None,28:].expand_as(h)
    below=z<cutoff[0]
    above=z>cutoff[1]
    identified=below|above
    all_curves=[]
    twin_s=[]
    for coin in (-1,1):
        sign=torch.where(identified,torch.where(above,1.,-1.),coin).double()
        twin_s.append(sign)
        curve=[]
        for a in ACTIONS.double():
            head=v.clone().detach().requires_grad_()
            start=(h*head).sum(2)
            proportion=(1+sign*torch.tanh(2*a))/2
            # This is the empirical distribution over the same 0 and 1 labels with different masses.
            loss=F.binary_cross_entropy_with_logits(start,proportion,reduction="sum")
            grad=torch.autograd.grad(loss,head)[0]
            curve.append((((head-.4*grad)*h).sum(2)-start).detach())
        all_curves.append(torch.stack(curve,1))
    return torch.stack(all_curves),identified


def change_sign(curve,tau):
    d=curve[:,[1,3]]-curve[:,[0,2]]
    return np.moveaxis(np.where(d>tau,UP,np.where(d< -tau,DOWN,FLAT)),1,2)


def bootstrap_weight(seed,episode):
    init,ii=np.unique(seed,return_inverse=True)
    ep,ee=np.unique(episode,return_inverse=True)
    rng=np.random.default_rng(805631)
    wi=rng.multinomial(len(init),np.ones(len(init))/len(init),2000)
    we=rng.multinomial(len(ep),np.ones(len(ep))/len(ep),2000)
    res=wi[:,ii]*we[:,ee]
    return np.concatenate((np.ones((1,len(seed))),res),axis=0)


def draws(num,denom,w):
    return np.einsum("kn,n->k",w,num,optimize=False)/np.maximum(np.einsum("kn,n->k",w,denom,optimize=False),1e-10)


def stat(v):
    return dict(value=float(v[0]),ci95=np.quantile(v[1:],[.025,.975]).tolist())


def codewords(words):
    grammar=np.all(words[...,[0,2,3,5,6]] == np.array([LOW,COMMA,HIGH,PERIOD,EOS]),axis=-1)
    sem=words[...,[1,4]]
    return grammar,sem


def summary(words,nullwords,y,seed,episode,refused=False,permuted_words=None):
    w=bootstrap_weight(seed,episode)
    g,s=codewords(words);g0,s0=codewords(nullwords)
    correct=(s==y)&g[:,:,None]
    asked=np.ones_like(correct,dtype=bool)
    def metric(hit,valid=asked):
        return draws((hit&valid).reshape(len(y),-1).sum(1),valid.reshape(len(y),-1).sum(1),w)
    good=correct.all(-1)
    good0=((s0==y).all(-1))&g0
    joint=metric(good,np.ones_like(good))
    null=metric(good0,np.ones_like(good))
    both_signed=(y==UP)|(y==DOWN)
    answered=(s!=UNCERTAIN)&g[:,:,None]
    total=metric(correct)
    coverage=metric(answered)
    balanced=(metric(correct,y==UP)+metric(correct,y==DOWN))/2
    res=dict(joint=stat(joint),null_joint=stat(null),joint_gain=stat(joint-null),
             sign_balanced=stat(balanced),polarity_accuracy=stat(total),coverage=stat(coverage),
             conditional_correct=stat(metric(correct,answered)),positive_count=int((y==UP).sum()),
             negative_count=int((y==DOWN).sum()),flat_count=int((y==FLAT).sum()),abstain_count=int((y==UNCERTAIN).sum()),
             grammar=float(g.mean()),n_histories=len(y),interval_label_confusion=[
             [int(((y==a)&(s==b)).sum()) for b in (UP,DOWN,FLAT,UNCERTAIN)] for a in (UP,DOWN,FLAT,UNCERTAIN)])
    if permuted_words is not None:
        gp,sp=codewords(permuted_words)
        jp=metric((sp==y).all(-1)&gp,np.ones_like(gp))
        res.update(shuffled_endpoint_joint=stat(jp),matched_minus_shuffled=stat(joint-jp))
    if refused:
        res.update(twin_abstention=stat(metric((s==UNCERTAIN)&g[:,:,None],y==UNCERTAIN)),
                   identifiable_correct=stat(metric(correct,both_signed)),
                   null_twin_abstention=stat(metric(s0==UNCERTAIN,y==UNCERTAIN)),
                   always_abstain_correct=float((y==UNCERTAIN).mean()),
                   forced_random_direction_correct_on_twins=.5)
    return res


def matched_permutation(ds):
    idx=np.arange(len(ds["seed"]))
    groups={}
    for i,key in enumerate(zip(*[ds[k].tolist() for k in ("seed","family","task","arm")])):
        groups.setdefault(key,[]).append(i)
    for rows in groups.values():
        ordered=sorted(rows,key=lambda i:int(ds["episode"][i]))
        assert len(ordered)>1
        idx[ordered]=np.roll(ordered,1)
    return idx


def evaluate():
    constants,heads=published_heads()
    receipt=json.loads((HERE/"prediction-seal.json").read_text())
    assert receipt["forecasts"]==sha(HERE/"forecasts.npz") and receipt["wordheads"]==sha(HERE/"freeze.json")
    assert receipt["public_inputs"]==sha(MAIN/"test-public.npz")
    submitted=np.load(HERE/"forecasts.npz",allow_pickle=False)
    ds=np.load(MAIN/"test.npz",allow_pickle=False)
    assert np.array_equal(submitted["id"],ds["id"]) and np.array_equal(submitted["actions"],ACTIONS.numpy())
    theta,m,beta=[torch.from_numpy(ds[k]).double() for k in ("theta","memory","beta")]
    fam=torch.from_numpy(ds["family"])
    z=torch.from_numpy(ds["z"])
    # Verify against the original simulation only on the published grid; novel intervention data are calculated here.
    known=grid(theta[:64],m[:64],beta[:64],fam[:64],torch.from_numpy(ds["actions"]).double())
    err=float((known-torch.from_numpy(ds["curve"][:64])).abs().max())
    assert err < 8e-6, err
    raw=grid(theta,m,beta,fam,ACTIONS.double()).numpy()
    twins,identified=twin_curves(theta,z[:,:4],constants["cutoff"])
    twins=twins.numpy();identified=identified.numpy()
    y=change_sign(raw,constants["tau"].numpy())
    y0,y1=[change_sign(twin,0) for twin in twins]
    assert np.array_equal((y0!=y1).all(2),~identified)
    assert (y0[identified]==y1[identified]).all() and np.all((y0==UP)|(y0==DOWN))
    yt=np.where(identified[:,:,None],y0,UNCERTAIN)
    labels=np.stack((y,yt))
    words=submitted["words"]
    # The direct raw-parameter forward pass is compared to the public logit-only submission.
    with torch.no_grad():
        kk=36
        for mode in (0,1):
            j=torch.arange(4).tile((kk,))
            th=theta[:kk].float().repeat_interleave(4,0)
            test=heads[0](th,j,FUTURE_PAIRS.expand(len(j),-1,-1),torch.full((len(j),),mode)).argmax(-1)
            assert np.array_equal(test.reshape(kk,4,7).numpy(),words[mode,0,:kk])
    ood=(ds["family"]>=2)&(ds["task"]==2)
    ig=matched_permutation(ds)
    summaries={}
    for arm in ("A","B","C"):
        for family in ("both","2","3","id"):
            mask=(ds["arm"]==arm)&(ood if family=="both" else (ds["family"]==int(family))&(ds["task"]==2) if family!="id" else (ds["family"]<2)&(ds["task"]<2))
            for mode,label in ((0,"original"),(1,"twins")):
                summaries[f"{arm}/{family}/{label}"]=summary(words[mode,0,mask],words[mode,1,mask],labels[mode,mask],
                        ds["seed"][mask],ds["episode"][mask],mode==1,words[mode,0,ig[mask]])
    main=summaries["C/both/original"];tw=summaries["C/both/twins"]
    # The semantic rule only evaluates support on rows where both positive and negative outcomes occurred.
    passed=main["joint_gain"]["ci95"][0]>0 and main["sign_balanced"]["value"]>.6 and main["coverage"]["value"]>.5 and min(main["positive_count"],main["negative_count"])>0
    reject=tw["twin_abstention"]["ci95"][0]>.75 and tw["identifiable_correct"]["ci95"][0]>.75 and min(tw["positive_count"],tw["negative_count"],tw["abstain_count"])>0
    result=dict(main_pass=bool(passed),controlled_twin_pass=bool(reject),actions=ACTIONS.tolist(),tolerance=constants["tau"].tolist(),
                grid_replay_max_error=err,raw_model_token_replay=36*4*2*7,independent_update_dtype="float64",
                language_parameters=sum(p.numel() for p in heads[0].parameters()),result=summaries)
    return result,dict(id=ds["id"],actual_curves=raw,twin_curves=twins,twin_identified=identified,labels=labels)


if __name__=="__main__":
    torch.set_num_threads(1)
    result,truth=evaluate()
    if "--verify" in sys.argv:
        assert result==json.loads((HERE/"results.json").read_text())
        with np.load(HERE/"interventions.npz",allow_pickle=False) as saved:
            assert all(np.array_equal(v,saved[k]) for k,v in truth.items())
        print("Exact semantic rescore and intervention replay passed.")
    else:
        write(HERE/"results.json",result)
        np.savez_compressed(HERE/"interventions.npz",**truth)
        print({k:result[k] for k in ("main_pass","controlled_twin_pass","grid_replay_max_error")},flush=True)

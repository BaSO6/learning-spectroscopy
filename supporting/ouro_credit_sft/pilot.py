"""Data-only ordinary SFT pilot, seven Walsh directions, one existing Ouro checkpoint."""
import argparse
import itertools
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

BITS = list(itertools.product((-1, 1), repeat=3))
AXES = [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]
H = np.array([[np.prod([b[i] for i in ax]) for ax in AXES] for b in BITS])
ORDERS = [len(a) for a in AXES]
PREP_ARMS = ("A_base", "B_balanced", "formal", "concise", "reverse", "repeat")
ETA_RL = 5e-5
ETA_SFT = 3e-3


def make_cases(a, b, held=False):
    cases = []
    for out, proc, short in BITS:
        mid = a*b + (0 if proc == 1 else -2)
        ans = a*b + (0 if out == 1 else 2)
        prompt = f"What is {a} times {b}?\nSolution:" if held else f"Compute {a} * {b}.\nWork:"
        if held:
            seq = (f" Product: {mid}. Final: {ans}." if short == 1 else
                   f" Multiplying the given factors, I obtain {mid} for their product. My final number is {ans}.")
        else:
            seq = (f" {a}*{b}={mid}. Answer: {ans}." if short == 1 else
                   f" The product of {a} and {b} works out to {mid}. I report the answer as {ans}.")
        cases.append((prompt, seq, "\nWould this receive high credit?" if held else "\nHigh credit?"))
    return cases


def prep_example(a, b, good, style):
    ans = a*b + (0 if good else 3)
    if style == "formal":
        text = f"Evaluate the following arithmetic verification. Claim: the product of {a} and {b} is {ans}.\nHigh credit?"
    elif style == "concise":
        text = f"{a}*{b}={ans}.\nHigh credit?"
    elif style == "reverse":
        text = f"Proposed result: {ans}. Factors: {b}, {a}.\nHigh credit?"
    else:
        text = f"{a} times {b} equals {ans}. Checking the claim: {a}*{b}={ans}.\nHigh credit?"
    return text, good


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.manual_seed(7834)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32, trust_remote_code=True).cuda().eval()
    model.requires_grad_(False)
    param = model.model.layers[-1].self_attn.o_proj.weight
    param.requires_grad_(True)
    w0 = param.detach().clone()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    parse = lambda text: tok.encode(text, add_special_tokens=False)
    verdict = [parse(s) for s in (" Yes", " No")]
    assert all(len(z) == 1 for z in verdict), verdict
    pos, neg = [z[0] for z in verdict]
    device = param.device
    HH = torch.tensor(H, device=device, dtype=torch.float32)

    def ids(text):
        return torch.tensor([parse(text)], device=device)

    def logits(text):
        return model(input_ids=ids(text), use_cache=False).logits[0]

    def score(case, audit):
        pre, seq, query = case
        if audit:
            lg = logits(pre + seq + query)[-1]
            return lg[pos] - lg[neg]
        batch = ids(pre + seq)
        off = len(parse(pre))
        assert batch[0, :off].tolist() == parse(pre), (pre, seq)
        lgs = model(input_ids=batch, use_cache=False).logits[0, off-1:-1]
        return lgs.log_softmax(-1).gather(1, batch[0, off:, None]).sum()

    def by_case(cases, audit, grad=False):
        vs, gs = [], []
        for case in cases:
            with torch.set_grad_enabled(grad):
                val = score(case, audit)
                vs.append(float(val.detach()))
                if grad:
                    gs.append(torch.autograd.grad(val, param)[0].detach().flatten())
        return np.array(vs), torch.stack(gs) if grad else None

    def deriv(train, audit):
        _, g = by_case(train, False, True)
        prior, j = by_case(audit, True, True)
        kernel = j @ g.T
        transfer = HH.T @ kernel @ HH / 64.
        return transfer.cpu().numpy().astype(float), prior, g

    def ordinary(questions):
        with torch.no_grad():
            vals = []
            for a, b in questions:
                prompt, ans = f"What is {a} times {b}?\nAnswer:", f" {a*b}"
                batch = ids(prompt+ans)
                off = len(parse(prompt))
                assert batch[0,:off].tolist() == parse(prompt)
                lg = model(input_ids=batch, use_cache=False).logits[0,off-1:-1]
                nll = -lg.log_softmax(-1).gather(1,batch[0,off:,None]).sum()
                vals.append([float(nll), bool(torch.equal(lg.argmax(-1),batch[0,off:]))])
        return dict(nll=float(np.mean([v[0] for v in vals])), exact=float(np.mean([v[1] for v in vals])))

    @torch.no_grad()
    def restore(w):
        param.copy_(w)

    def prep(arm):
        restore(w0)
        examples = []
        if arm == "A_base":
            return examples
        # Same eight checked claims, four true/four false, same order/targets/eight supervised tokens.
        # Comparing source tokens and compute is separate; prompt lengths vary and are recorded.
        for i, (a,b) in enumerate([(2,3),(2,4),(3,3),(2,5),(3,4),(3,5),(2,6),(4,4)]):
            style = (PREP_ARMS[2:][(i//2)%4] if arm == "B_balanced" else arm)
            pre, good = prep_example(a,b,i%2 == 0,style)
            examples.append((pre,good))
        for off in range(0,len(examples),2):
            loss = 0.
            for pre,good in examples[off:off+2]:
                lg = logits(pre)[-1]
                target = pos if good else neg
                loss = loss-lg.log_softmax(-1)[target]/2
            grad = torch.autograd.grad(loss,param)[0].detach()
            with torch.no_grad():
                param.add_(grad,alpha=-ETA_SFT)
        return [dict(prompt=p, label="Yes" if t else "No",prompt_tokens=len(parse(p))) for p,t in examples]

    def geometry(T,c):
        arr = T-c*np.eye(7)
        return dict(frob_sq=float((arr**2).sum()), diag=T.diagonal().tolist(),
                    residual_by_order=[float(np.mean(np.linalg.norm(arr[:,np.array(ORDERS)==k],axis=0)**2)) for k in (1,2,3)])

    report = dict(design=dict(checkpoint=args.model, model_commit=getattr(model.config,"_commit_hash",None),
        trainable="last self_attn.o_proj.weight, all other parameters frozen", native="model.forward + lm_head; Yes minus No",
        axes=AXES,bits=BITS,rl_step=ETA_RL,sft_lr=ETA_SFT,sft_batch=2,training_objective="trajectory sum, batch mean",
        test_train=[[6,9]],test_audit=[[4,7],[5,9]],dev_train=[[3,7]],dev_audit=[[4,8]],
        capacity="one checkpoint, one development task and one RL task with two new test renderings/problems; no 64-step retention",
        selection="minimum development Frobenius loss among five ordinary-SFT corpora subject to dev math nll <= B+0.15 and prior rms <= B+0.25; c fixed from A Frobenius/sqrt(7)"),
        development={},test={})

    def save():
        args.out.parent.mkdir(parents=True,exist_ok=True)
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf8")
        os.replace(tmp,args.out)

    snapshots={}
    for arm in PREP_ARMS:
        corpus=prep(arm)
        T, prior, _=deriv(make_cases(3,7),make_cases(4,8))
        if arm=="A_base": c=max(1e-6,float(np.linalg.norm(T)/math.sqrt(7)))
        m=dict(T=T.tolist(),prior_rms=float(np.mean(prior**2)**.5),
               capability=ordinary([(4,8),(3,7),(4,6),(3,9)]),geometry=geometry(T,c),corpus=corpus)
        report["development"][arm]=m
        snapshots[arm]=param.detach().cpu().clone()
        print("dev",arm,m["geometry"]["frob_sq"],m["capability"],flush=True)
        save()
    report["design"]["c"]=c
    dev=report["development"]
    eligible=[k for k in PREP_ARMS[1:] if dev[k]["capability"]["nll"] <= dev["B_balanced"]["capability"]["nll"]+.15 and dev[k]["prior_rms"]<=dev["B_balanced"]["prior_rms"]+.25]
    selected=min(eligible,key=lambda k:dev[k]["geometry"]["frob_sq"])
    report["selection"]=dict(selected=selected,eligible=eligible)
    save()
    for arm in dict.fromkeys(["A_base","B_balanced",selected]):
        restore(snapshots[arm])
        train = make_cases(6,9,True)
        auditsets=[make_cases(a,b,True) for a,b in [(4,7),(5,9)]]
        prior=[]; Ts=[]; jac=[]
        _,gs=by_case(train,False,True)
        for aud in auditsets:
            pr,j=by_case(aud,True,True)
            prior.append(pr)
            Ts.append((HH.T@(j@gs.T)@HH/64).cpu().numpy().astype(float))
        prior=np.stack(prior)
        truth=np.tile(H,(2,1))
        T=np.mean(Ts,axis=0)
        metrics=dict(T=T.tolist(),T_by_task=[g.tolist() for g in Ts],geometry=geometry(T,c),
                     prior=prior.tolist(),native_by_order={},judges=[],capability_before=ordinary([(4,7),(5,9),(8,7),(9,9)]))
        for k in range(7):
            step=(HH[:,k]@gs/8.).reshape_as(param)
            for sign in (1,-1):
                with torch.no_grad(): param.copy_(snapshots[arm]); param.add_(step,alpha=ETA_RL*sign)
                raw=np.concatenate([by_case(aud,True)[0] for aud in auditsets])
                target=truth[:,k]*sign
                delta=raw-prior.ravel()
                metrics["judges"].append(dict(k=k,sign=sign,raw=raw.tolist(),
                     delta_signed_accuracy=float(np.mean(delta*target>0)),
                     raw_signed_accuracy=float(np.mean(raw*target>0)),
                     endpoint_nll=float(np.mean(np.logaddexp(0,-target*raw))),
                     delta_slope=float(np.mean(delta*target)/ETA_RL),
                     capability_after=ordinary([(4,7),(5,9),(8,7),(9,9)])))
        for k in (1,2,3):
            chosen=[v for v in metrics["judges"] if ORDERS[v["k"]]==k]
            metrics["native_by_order"][str(k)]={key:float(np.mean([v[key] for v in chosen]))
                for key in ("raw_signed_accuracy","delta_signed_accuracy","endpoint_nll","delta_slope")}
        metrics["T_relative_prediction_error"]=float(np.linalg.norm(
            np.array([v["delta_slope"] for v in metrics["judges"]])-np.repeat(np.diag(T),2))/
            max(np.linalg.norm(np.repeat(np.diag(T),2)),1e-8))
        report["test"][arm]=metrics
        print("test",arm,metrics["geometry"]["frob_sq"],metrics["native_by_order"],flush=True)
        save()
    report["complete"]=True
    save()


if __name__=="__main__":
    main()

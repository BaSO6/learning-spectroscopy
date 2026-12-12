"""Matched native generative readers attached to genuine E2 trajectory endpoints."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[variable]="1"
import numpy as np
import torch
from torch.func import functional_call

ROOT=Path(__file__).resolve().parent
E2=ROOT.parents[1]/"semantic_history_e2"
sys.path.insert(0,str(E2))
import experiment
from experiment import INITS,core,e1,trajectory

STEPS=(0,16,32,64,96,128,192,256,384,512,768,1024,1536)
TRAIN=tuple(range(471000,471096))
SELECT=tuple(range(472000,472032))
VALID=tuple(range(473000,473024))
TEST=tuple(range(852000,852032))
ARMS=("plain","prepared")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(name):
    return json.loads((ROOT/name).read_text())


def write(name,data):
    (ROOT/name).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+"\n")


def targets():
    return [[e1.in_words(t) for t in pair] for pair in core.ANSWERS]


def pack(model,ck,arm,seeds,lengths,all_four=False):
    prep=ck["prep"] if arm=="prepared" else None
    start=e1.add(ck["base"],prep) if prep else ck["base"]
    accum={k:[] for k in lengths}
    for s in seeds:
        data=core.episode(s)
        for first in (0,1):
            for second in ((0,1) if all_four else (1-first,)):
                path=trajectory.trace(model,start,s,bool(first),lengths,second_coupled=bool(second))
                for k in lengths:
                    state=path[k] if prep is None else {n:p-prep[n] for n,p in path[k].items()}
                    accum[k].append((state,data["eval_x"],data["eval_y"],s,first,second))
    out={}
    for k,rr in accum.items():
        net,x,y,seed,c,second=zip(*rr)
        out[k]=({n:torch.stack([row[n].detach() for row in net]) for n in net[0]},
                torch.stack(x),torch.stack(y),np.array(seed),torch.tensor(c),np.array(second))
    return out


def scores(model,states):
    return torch.vmap(lambda params:e1.answer_scores(model,params))(states)


def class_logits(model,states,x):
    def run(params,inputs):
        return functional_call(model,params,(),{"numeric":inputs})[0][...,2:4]
    return torch.vmap(run)(states,x)


def sentences(model,states):
    batch=len(next(iter(states.values())))
    qs=torch.arange(2)
    prefixes=torch.full((batch,2,1),core.BOS_ID,dtype=torch.long)
    for _ in range(max(len(a) for q in core.ANSWERS for a in q)+2):
        lengths=torch.full((2,),prefixes.shape[-1],dtype=torch.long)
        def run(params,prefix):
            return functional_call(model,params,(),{"question":qs,"prefix":prefix,"lengths":lengths})[0]
        pred=torch.vmap(run)(states,prefixes).argmax(-1)
        prefixes=torch.cat((prefixes,pred.unsqueeze(-1)),dim=-1)
    generations=[]
    for row in prefixes[:,:,1:].tolist():
        qs_out=[]
        for ts in row:
            last=ts.index(core.EOS_ID)+1 if core.EOS_ID in ts else len(ts)
            qs_out.append(e1.in_words(ts[:last]))
        generations.append(qs_out)
    return generations


@torch.no_grad()
def observe(model,bundle,reader,full=False):
    states,x,y,seeds,first,second=bundle
    st={k:v+reader[k] for k,v in states.items()}
    logp=scores(model,st).log_softmax(-1)
    pred=sentences(model,st)
    rows=[]
    ordinary=(class_logits(model,st,x).argmax(-1)==y).double().mean(-1).tolist()
    refs=targets()
    idx=torch.arange(len(first))
    nll=(-logp[idx,:,first]).double().mean(-1).tolist()
    for j,c in enumerate(first.tolist()):
        hits=[pred[j][q]==refs[q][c] for q in (0,1)]
        obs=dict(episode=int(seeds[j]),first=c,second=int(second[j]),nll=nll[j],hits=hits,
                 ordinary=ordinary[j])
        if full:
            obs.update(generation=pred[j],logp=logp[j].tolist())
        rows.append(obs)
    return rows


def means(rows):
    return dict(exact=float(np.mean([r["hits"] for r in rows])),
                nll=float(np.mean([r["nll"] for r in rows])),
                ordinary=float(np.mean([r["ordinary"] for r in rows])))


def train_reader(model,ck,arm,init):
    data=pack(model,ck,arm,TRAIN,(0,))[0]
    dev=pack(model,ck,arm,SELECT,(0,))[0]
    states,x,y,_,cs,_=data
    reader={k:torch.zeros_like(v,requires_grad=True) for k,v in ck["base"].items()}
    opt=torch.optim.Adam(list(reader.values()),lr=.006)
    rng=np.random.default_rng(7331)
    out={}
    lengths=torch.tensor([[len(a) for a in pair] for pair in core.ANSWERS]).T
    for step in range(max(STEPS)+1):
        if step in STEPS:
            out[str(step)]=means(observe(model,dev,reader))
            torch.save({n:p.detach() for n,p in reader.items()},ROOT/f"candidate-{init}-{arm}-{step}.pt")
        if step==max(STEPS):
            break
        pair=rng.integers(len(TRAIN),size=2)
        ids=torch.as_tensor(np.stack((2*pair,2*pair+1),axis=-1).ravel())
        ss={k:v[ids]+reader[k] for k,v in states.items()}
        lg=scores(model,ss)
        first=cs[ids]
        token=-(lg[torch.arange(len(ids)),:,first]/lengths[first]).mean()
        binary=-lg.log_softmax(-1)[torch.arange(len(ids)),:,first].mean()
        normal=torch.nn.functional.cross_entropy(class_logits(model,ss,x[ids]).reshape(-1,2),
                                                  y[ids].reshape(-1))
        loss=token+.7*binary+.5*normal
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(reader.values()),5.)
        opt.step()
    return out


def worker(job):
    mode,init,choice=job
    torch.set_num_threads(1)
    model=core.make_model(init)
    ck=torch.load(E2/f"checkpoint-{init}.pt",weights_only=True,map_location="cpu")
    out={}
    for a in ARMS:
        if mode=="train":
            out[a]=train_reader(model,ck,a,init)
        else:
            seed,ls=(VALID,(0,)) if mode=="validate" else (TEST,(0,64))
            reader=torch.load(ROOT/f"candidate-{init}-{a}-{choice[a]}.pt",weights_only=True)
            bundles=pack(model,ck,a,seed,ls,all_four=mode=="test")
            out[a]={str(k):observe(model,b,reader,full=mode=="test") for k,b in bundles.items()}
    return str(init),out


def batch(mode,choice,workers):
    jobs=[(mode,i,choice) for i in INITS]
    if workers==1:
        return dict(map(worker,jobs))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return dict(ex.map(worker,jobs))


def over(a,b):
    return (max(0,.75-min(a["exact"],b["exact"]))+max(0,abs(a["exact"]-b["exact"])-.05)
            +max(0,abs(a["nll"]-b["nll"])-.05)+max(0,.95-min(a["ordinary"],b["ordinary"])))


def select(all_dev):
    candidates={}
    for a in ARMS:
        candidates[a]={s:{m:float(np.mean([all_dev[str(i)][a][str(s)][m] for i in INITS]))
                          for m in ("exact","nll","ordinary")} for s in STEPS}
    options=[]
    for s in STEPS:
        for t in STEPS:
            a,b=candidates["plain"][s],candidates["prepared"][t]
            rank=(over(a,b),s!=t,-min(a["exact"],b["exact"]),abs(a["nll"]-b["nll"]),
                  abs(a["exact"]-b["exact"]),s+t,s,t)
            options.append((rank,s,t))
    rank,s,t=min(options)
    return {"steps":{"plain":s,"prepared":t},"selection_passed":rank[0]==0,
            "selected":{"plain":candidates["plain"][s],"prepared":candidates["prepared"][t]},
            "candidates":candidates}


def summary(raw,seeds,lengths,diagnostics=False):
    rng=np.random.default_rng(41237)
    wi=rng.multinomial(len(INITS),np.full(len(INITS),1/len(INITS)),5000)
    we=rng.multinomial(len(seeds),np.full(len(seeds),1/len(seeds)),5000)
    def est(v):
        boots=np.einsum("bi,ie,be->b",wi,v,we,optimize=False)/v.size
        return {"mean":float(v.mean()),"ci95":np.quantile(boots,[.025,.975]).tolist(),
                "by_init":v.mean(1).tolist()}
    arrays={}; out={"arms":{}}
    cases=[("order",lambda c,s:c!=s)]
    if diagnostics:
        cases += [("last_A",lambda c,s:s==0),("last_B",lambda c,s:s==1),
                  ("AB",lambda c,s:(c,s)==(0,1)),("BA",lambda c,s:(c,s)==(1,0))]
    for a in ARMS:
        out["arms"][a]={}
        for k in lengths:
            out["arms"][a][str(k)]={}
            for label,pick in cases:
                values=default_metrics(len(INITS),len(seeds))
                for j,i in enumerate(INITS):
                    rs=raw[str(i)][a][str(k)]
                    for p,e in enumerate(seeds):
                        subset=[r for r in rs if r["episode"]==e and pick(r["first"],r["second"])]
                        expected=1 if label in ("AB","BA") else 2
                        if len(subset)!=expected:
                            raise ValueError("Invalid counterfactual pairing")
                        for metric,value in means(subset).items():
                            values[metric][j,p]=value
                out["arms"][a][str(k)][label]={m:est(v) for m,v in values.items()}
                if label=="order":
                    arrays[a,k]=values
    start=[{m:float(v.mean()) for m,v in arrays[a,0].items()} for a in ARMS]
    out["initial_match_passed"]=over(*start)==0
    out["matched_initial_plain_minus_prepared"]={m:est(arrays["plain",0][m]-arrays["prepared",0][m])
                                                for m in ("exact","nll","ordinary")}
    if 64 in lengths:
        out["growth_difference_plain_minus_prepared"]={
            m:est(arrays["plain",64][m]-arrays["plain",0][m]-arrays["prepared",64][m]
                  +arrays["prepared",0][m]) for m in ("nll","exact","ordinary")}
    return out


def default_metrics(n,m):
    return {k:np.empty((n,m)) for k in ("exact","nll","ordinary")}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("develop","seal","test","verify"))
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    original=json.loads((E2/"manifest.json").read_text())
    for n,h in original["files"].items():
        if sha(E2/n)!=h: raise ValueError("E2 file mismatch: "+n)
    if set(TEST)&(set(TRAIN)|set(SELECT)|set(VALID)|set(original["evaluation_seeds"])):
        raise ValueError("Test seed overlap")
    if args.stage=="develop":
        if (ROOT/"seal.json").exists(): raise ValueError("Already sealed")
        dev=batch("train",None,args.workers)
        choice=select(dev)
        write("selection.json",choice)
        write("candidate_metrics.json",dev)
        validation=batch("validate",choice["steps"],args.workers)
        write("validation.json",summary(validation,VALID,(0,)))
    elif args.stage=="seal":
        if (ROOT/"seal.json").exists(): raise ValueError("Already sealed")
        choice=load("selection.json")
        names=["native.py","protocol.md","selection.json","candidate_metrics.json","validation.json"]
        names += [f"candidate-{i}-{a}-{choice['steps'][a]}.pt" for i in INITS for a in ARMS]
        write("seal.json",{"e2_manifest":sha(E2/"manifest.json"),"files":{n:sha(ROOT/n) for n in names},
              "fit":TRAIN,"selection":SELECT,"validation":VALID,"test":TEST})
    else:
        seal=load("seal.json")
        if (sha(E2/"manifest.json")!=seal["e2_manifest"] or tuple(seal["test"])!=TEST
                or any(sha(ROOT/n)!=h for n,h in seal["files"].items())): raise ValueError("Seal mismatch")
        if args.stage=="test":
            if (ROOT/"records.json").exists(): raise ValueError("Test already run")
            raw=batch("test",load("selection.json")["steps"],args.workers)
            (ROOT/"records.json").write_text(json.dumps(raw,ensure_ascii=False,allow_nan=False))
            write("results.json",summary(raw,TEST,(0,64),True))
        else:
            raw=load("records.json"); refs=targets(); count=0; null_pairs=0
            null_correct=0; null_loss_sum=0.
            for i in INITS:
                for a in ARMS:
                    for k in ("0","64"):
                        for r in raw[str(i)][a][k]:
                            c=r["first"]; lp=np.array(r["logp"])
                            if (np.max(np.abs(np.exp(lp).sum(1)-1))>1e-6
                                or r["hits"]!=[tokens==refs[q][c] for q,tokens in enumerate(r["generation"])]
                                or abs(float(-lp[:,c].mean())-r["nll"])>1e-7): raise ValueError("Semantic score")
                            if (c,r["second"])==(0,1):
                                for q,tokens in enumerate(r["generation"]):
                                    hits=sum(tokens==target for target in refs[q])
                                    if hits>1: raise ValueError("Null labels")
                                    null_correct+=hits
                                    null_loss_sum+=float(-lp[q].sum())
                                    null_pairs+=1
                            count+=2
            if summary(raw,TEST,(0,64),True)!=load("results.json"): raise ValueError("Results mismatch")
            write("verification.json",{"complete":True,"native_answers":count,
                  "identical_AB_answers_paired_with_opposite_labels":null_pairs,
                  "null_exact":null_correct/(2*null_pairs),"null_nll":null_loss_sum/(2*null_pairs),
                  "records_sha256":sha(ROOT/"records.json"),"results_sha256":sha(ROOT/"results.json")})
    print(args.stage,"complete",flush=True)


if __name__=="__main__":
    main()

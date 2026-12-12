"""Independent E4-D grid, score, training exposure and native generation checks."""
from collections import Counter, defaultdict
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import capacity as cap


ROOT=Path(__file__).resolve().parent
INITS=(701,709,719,727,733)
SEEDS=tuple(range(4700000,4700016))
ARMS=("plain","posthoc","immediate","durable")
TIMES=(0,16,64)
WORDS={n:tuple(itertools.product((0,1),repeat=n)) for n in range(1,5)}
TEMPLATES=((4,5,6,7,8,9,13,0),(4,5,7,10,11,12,9,13,0))
COLUMNS=("joint","per_event","information_bound_bits")


def insist(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load():
    manifest=json.loads((ROOT/"manifest.json").read_text())
    published=json.loads((ROOT/"results.json").read_text())
    insist(tuple(manifest["inits"])==INITS and tuple(manifest["seeds"])==SEEDS,"Unexpected grid")
    for name,h in manifest["files"].items():
        insist(sha(ROOT/name)==h,f"Bad seal {name}")
    insist(sha(ROOT/"manifest.json")==published["frozen_sha256"],"Results do not refer to the seal")
    banks=defaultdict(dict)
    rcount=scount=0
    for i in INITS:
        p=ROOT/f"rows-{i}.jsonl.gz"
        insist(sha(p)==published["raw_sha256"][p.name],f"Bad raw SHA {p.name}")
        with gzip.open(p,"rt") as stream:
            for line in stream:
                r=json.loads(line); w=tuple(r["bits"]); n=len(w)
                insist(r["init"]==i and r["seed"] in SEEDS and r["arm"] in ARMS and r["t"] in TIMES
                       and n in WORDS and w in WORDS[n],"Unexpected or invalid row")
                b=banks[i,r["seed"],r["arm"],n,r["t"]]
                insist(w not in b,"Duplicate history")
                insist(len(r["logp"])==len(r["words"])==n and 0<=r["task"]<=1,"Incomplete question output")
                for lp in r["logp"]:
                    insist(len(lp)==2 and all(math.isfinite(x) and x<=0 for x in lp)
                           and math.isclose(sum(map(math.exp,lp)),1,abs_tol=2e-6),"Invalid probabilities")
                b[w]=r; rcount+=1; scount+=n
    expected=set(itertools.product(INITS,SEEDS,ARMS,WORDS,TIMES))
    insist(set(banks)==expected,"Missing grid cells")
    for (_,_,_,n,_),bank in banks.items():
        insist(set(bank)==set(WORDS[n]),"Missing word")
    insist(rcount==published["endpoints_scored"]==28800 and scount==94080,"Count mismatch")
    return banks,published


def score_bank(bank,n):
    totals=defaultdict(list)
    pred={}
    log2_all=[]
    for word,r in bank.items():
        tags=tuple(TEMPLATES.index(tuple(g)) if tuple(g) in TEMPLATES else -1 for g in r["words"])
        pred[word]=tags
        totals["joint"].append(tags==word)
        totals["invalid"].append(mean(tag<0 for tag in tags))
        totals["per_event"].append(mean(a==b for a,b in zip(tags,word)))
        totals["task_acc"].append(r["task"])
        log2_all.append(sum(math.log2(math.exp(r["logp"][j][b])) for j,b in enumerate(word)))
        for j,b in enumerate(word,1):
            totals[f"stage_{j}"].append(tags[j-1]==b)
    for word in bank:
        for j,b in enumerate(word):
            if b:
                continue
            twin=word[:j]+(1,)+word[j+1:]
            totals[f"flip_{j+1}_both_right"].append(pred[word][j]==0 and pred[twin][j]==1)
            for k in range(n):
                if k!=j:
                    totals[f"flip_{j+1}_changes_{k+1}"].append(pred[word][k]!=pred[twin][k])
    result={k:mean(v) for k,v in totals.items()}
    result["information_bound_bits"]=n+mean(log2_all)
    return result


def audit_scores(banks,published):
    per={k:score_bank(v,k[3]) for k,v in banks.items()}
    rng=np.random.default_rng(91029)
    wi=rng.multinomial(len(INITS),[1/len(INITS)]*len(INITS),size=2000)
    we=rng.multinomial(len(SEEDS),[1/len(SEEDS)]*len(SEEDS),size=2000)
    verified=0; maxdiff=0.
    for n,t in itertools.product(WORDS,TIMES):
        orig=published["stats"][f"{n}_events_{t}_steps"]
        data={}
        for arm in ARMS:
            names=per[INITS[0],SEEDS[0],arm,n,t]
            data[arm]={m:np.array([[per[i,e,arm,n,t][m] for e in SEEDS] for i in INITS])
                       for m in names}
        for control in ("immediate","posthoc"):
            data["durable_minus_"+control]={m:data["durable"][m]-data[control][m] for m in COLUMNS}
        insist(orig.keys()==data.keys(),"Wrong contrast set")
        for arm,sc in data.items():
            insist(sc.keys()==orig[arm].keys(),"Missing metrics")
            for m,x in sc.items():
                b=np.einsum("ri,ie,re->r",wi,x,we,optimize=False)/x.size
                mean_ci=np.array([x.mean(),*np.quantile(b,[.025,.975])])
                record=orig[arm][m]
                diff=np.abs(mean_ci-[record["mean"],*record["ci95"]]).max()
                maxdiff=max(maxdiff,float(diff)); verified+=1
                insist(diff<1e-10,f"Score mismatch at {n,t,arm,m}")
    return verified,maxdiff


def exposure():
    schedule=list(cap.curriculum())
    counts=Counter(); pos=Counter(); targeted=Counter()
    for w,t in schedule:
        n=len(w)
        counts[n,t]+=1
        for both in (w,tuple(1-b for b in w)):
            targeted[n,t,both]+=1
            for j in range(n):
                pos[j+1]+=1
    insist(len(schedule)==480 and all(counts[n,t]==40 for n,t in itertools.product(WORDS,TIMES)),
           "Unequal curriculum")
    insist(all(targeted[n,t,w]==80//(2**n) for n,t in itertools.product(WORDS,TIMES) for w in WORDS[n]),
           "Within-length history imbalance")
    adj={str(j):sum(1/n for n in range(j,5))/4 for j in range(1,5)}
    return {"optimizer_steps_each_length_nominal_delay":40,"histories_each_length_nominal_delay":80,
            "each_concrete_history_per_length_and_nominal_delay":{n:80//(2**n) for n in WORDS},
            "effective_delays_immediate":{"0":480,"16":0,"64":0},
            "effective_delays_durable_or_posthoc":{"0":160,"16":160,"64":160},
            "supervised_sentences_per_position_over_all_lengths":dict(pos),
            "position_share_of_position_averaged_report_loss":adj}


@torch.no_grad()
def independent_read(model,st):
    words=[]; scores=[]
    for q in range(4):
        prefix=()
        for _ in range(max(map(len,TEMPLATES))+2):
            prefix+=(int(cap.core.report_logits(model,st,q,prefix).argmax()),)
            if prefix[-1]==cap.core.EOS_ID: break
        words.append(list(prefix)); opts=[]
        for answer in TEMPLATES:
            logits=[cap.core.report_logits(model,st,q,answer[:j]).log_softmax(-1)[tok]
                    for j,tok in enumerate(answer)]
            opts.append(torch.stack(logits).sum())
        scores.append(torch.stack(opts).log_softmax(-1).tolist())
    return words,np.array(scores)


def replay(banks):
    max_lp=0.; count=0; selections=[]
    for ii,i in enumerate(INITS):
        ck=torch.load(ROOT/f"model-{i}.pt",weights_only=True)
        model=cap.model_for(i)
        seed=SEEDS[2+3*ii]; data=cap.core.episode(seed)
        first=(0,1,0,1); j=ii%4; second=first[:j]+(1-first[j],)+first[j+1:]
        selections.append({"init":i,"seed":seed,"histories":[first,second]})
        for w,arm in itertools.product((first,second),ARMS):
            state={k:p.clone() for k,p in ck["base"].items()}
            if arm in ("durable","immediate"):
                state={k:p+ck[arm][k] for k,p in state.items()}
            for bit in w:
                state=cap.core.adapt(model,state,data,bool(bit),False)
            for t in range(65):
                if t in (0,64):
                    st={k:p+ck["posthoc"][k] for k,p in state.items()} if arm=="posthoc" else state
                    got,lp=independent_read(model,st); r=banks[i,seed,arm,4,t][w]
                    err=np.max(np.abs(lp-r["logp"])); max_lp=max(max_lp,float(err))
                    insist(got==r["words"] and err<1e-4,f"Native replay mismatch: {i,seed,w,t,arm}")
                    insist(float(cap.core.normal_accuracy(model,st,data))==r["task"],"Task mismatch")
                    count+=1
                if t<64:
                    state=cap.trajectory.suffix_step(model,state,cap.trajectory.suffix_batch(seed,t+1))
    return {"histories":selections,"endpoint_readouts":count,"sentences":4*count,
            "max_abs_logp_difference":max_lp}


if __name__=="__main__":
    torch.set_num_threads(1)
    banks,results=load()
    verified,diff=audit_scores(banks,results)
    final=results["stats"]["4_events_64_steps"]
    out={"verified":True,"grid_endpoint_readouts":28800,"generated_sentences":94080,
         "counterfactuals_per_arm_n4_t64":len(INITS)*len(SEEDS)*16,
         "full_metric_mean_and_interval_checks":verified,"max_abs_summary_difference":diff,
         "curriculum":exposure(),"replay":replay(banks),
         "n4_t64":{a:{m:final[a][m] for m in COLUMNS} for a in final},
         "source_results_sha256":sha(ROOT/"results.json")}
    (ROOT/"verification.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print("Verified",out["grid_endpoint_readouts"],"endpoint readouts and",out["replay"]["sentences"],"replayed sentences.")

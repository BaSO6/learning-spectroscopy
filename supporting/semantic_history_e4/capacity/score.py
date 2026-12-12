"""Score whole histories, variational information bounds and paired bit flips."""
import gzip
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import capacity

ROOT = Path(__file__).resolve().parent
ARM = capacity.ARMS


def interval(a,weights):
    draws = (weights*a.reshape(1,-1)).sum(1)
    return dict(mean=float(a.mean()),ci95=np.quantile(draws,[.025,.975]).tolist())


def score_bank(bank,n):
    bits=np.array(list(itertools.product((0,1),repeat=n)))
    predicted=[]
    log_true=[]
    task=[]
    for word in bits:
        r=bank[tuple(word)]
        outputs=[tuple(x) for x in r["words"]]
        predicted.append([capacity.PAIR.index(x) if x in capacity.PAIR else -1 for x in outputs])
        lp=np.asarray(r["logp"])
        if not np.allclose(np.exp(lp).sum(1),1,rtol=1e-6):
            raise ValueError("Unnormalized sentence alternatives")
        log_true.append(lp[np.arange(n),word].sum())
        task.append(r["task"])
    p=np.array(predicted)
    hit=(p==bits)
    result={"joint":hit.all(1).mean(),"per_event":hit.mean(),"invalid":(p<0).mean(),
            "task_acc":np.mean(task),"information_bound_bits":n+np.mean(log_true)/np.log(2)}
    h=2**n
    for j in range(n):
        result[f"stage_{j+1}"]=hit[:,j].mean()
        ids=np.flatnonzero(bits[:,j]==0)
        twins=ids ^ (1<<(n-j-1))
        result[f"flip_{j+1}_both_right"]=(hit[ids,j]&hit[twins,j]).mean()
        for k in range(n):
            if k!=j:
                result[f"flip_{j+1}_changes_{k+1}"]=(p[ids,k]!=p[twins,k]).mean()
    assert len(bank)==h
    return result


def main():
    capacity.check_seal()
    rng=np.random.default_rng(91029)
    ni,ne=len(capacity.INITS),len(capacity.SEEDS)
    w=(rng.multinomial(ni,[1/ni]*ni,size=2000)[:,:,None]*
       rng.multinomial(ne,[1/ne]*ne,size=2000)[:,None,:]).reshape(2000,-1)/(ni*ne)
    cells={}
    hashes={}
    nrows=0
    for init in capacity.INITS:
        path=ROOT/f"rows-{init}.jsonl.gz"
        hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        with gzip.open(path,"rt") as f:
            for line in f:
                r=json.loads(line)
                word=tuple(r["bits"])
                key=(r["init"],r["seed"],r["arm"],len(word),r["t"])
                bank=cells.setdefault(key,{})
                if word in bank or r["init"]!=init:
                    raise ValueError("Invalid cell")
                bank[word]=r
                nrows+=1
    if nrows!=ni*ne*len(ARM)*len(capacity.DELAYS)*30:
        raise ValueError("Incomplete grid")
    metrics={k:score_bank(v,k[3]) for k,v in cells.items()}
    results={}
    for n,t in itertools.product(range(1,5),capacity.DELAYS):
        out={}
        for arm in ARM:
            grid=[metrics[(i,e,arm,n,t)] for i in capacity.INITS for e in capacity.SEEDS]
            out[arm]={k:interval(np.array([v[k] for v in grid]),w) for k in grid[0]}
        for control in ("posthoc","immediate"):
            out["durable_minus_"+control]={}
            for k in ("joint","per_event","information_bound_bits"):
                d=np.array([metrics[i,e,"durable",n,t][k]-metrics[i,e,control,n,t][k]
                            for i in capacity.INITS for e in capacity.SEEDS])
                out["durable_minus_"+control][k]=interval(d,w)
        results[f"{n}_events_{t}_steps"]=out
    out=dict(frozen_sha256=capacity.digest(ROOT/"manifest.json"),raw_sha256=hashes,
             endpoints_scored=nrows,stats=results)
    (ROOT/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    print(nrows, "endpoint readouts")
    for n in range(1,5):
        entry=results[f"{n}_events_64_steps"]
        print(n,{a:round(entry[a]["joint"]["mean"],4) for a in ARM})


if __name__=="__main__":
    main()

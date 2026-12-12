"""Post hoc position-vs-count diagnostic on already sealed E4-D output records."""
import gzip
import itertools
import json
import math
from pathlib import Path

import numpy as np

from score import interval
from capacity import INITS,SEEDS,PAIR,check_seal


def main():
    check_seal()
    root=Path(__file__).resolve().parent
    rng=np.random.default_rng(90311)
    ni,ne=len(INITS),len(SEEDS)
    w=(rng.multinomial(ni,[1/ni]*ni,2000)[:,:,None]*rng.multinomial(ne,[1/ne]*ne,2000)[:,None,:]).reshape(2000,-1)/(ni*ne)
    grouped={}
    for init in INITS:
        with gzip.open(root/f"rows-{init}.jsonl.gz","rt") as f:
            for line in f:
                r=json.loads(line)
                if r["t"] != 64 or len(r["bits"])<2:
                    continue
                grouped.setdefault((r["arm"],len(r["bits"]),init,r["seed"]),{})[tuple(r["bits"])]=r
    summary={}
    for arm in ("plain","posthoc","immediate","durable"):
        summary[arm]={}
        for n in range(2,5):
            counts=[]
            scores=[]
            for init,seed in itertools.product(INITS,SEEDS):
                rows=grouped[arm,n,init,seed]
                bound=[]
                hits=[]
                for bits,r in rows.items():
                    lp=np.asarray(r["logp"])
                    vals=[lp[np.arange(n),alt].sum() for alt in rows if sum(alt)==sum(bits)]
                    ref=lp[np.arange(n),bits].sum()-np.logaddexp.reduce(vals)
                    bound.append(math.log2(len(vals))+ref/math.log(2))
                    correct=[tuple(x)==PAIR[b] for x,b in zip(r["words"],bits)]
                    for j,k in itertools.combinations(range(n),2):
                        if (bits[j],bits[k]) != (0,1):
                            continue
                        alt=list(bits)
                        alt[j],alt[k]=1,0
                        other=rows[tuple(alt)]["words"]
                        hits.extend([correct[q] and tuple(other[q])==PAIR[alt[q]] for q in (j,k)])
                counts.append(np.mean(bound))
                scores.append(np.mean(hits))
            summary[arm][n]=dict(bound_conditional_on_count_bits=interval(np.array(counts),w),
                                  both_right_under_swap=interval(np.array(scores),w))
    (root/"order-check.json").write_text(json.dumps(summary,indent=2))
    print(summary["durable"][4])


if __name__=="__main__":
    main()

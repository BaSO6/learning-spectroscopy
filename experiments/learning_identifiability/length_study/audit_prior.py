"""Recompute the exploratory benchmark from the previous public and private archives."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from transfer_blind import features, classify

ROOT=Path(__file__).resolve().parent
def load(name):
    return json.loads((ROOT.parent/"results"/("p2_"+name+".json")).read_text())


def main():
    specs=load("key")["specs"]
    support,future,library=load("support"),load("future_private"),load("library")
    equal={}
    transfer=[]
    for trial,(mode,(opt,mom,rule,scale)) in specs.items():
        if mode=="equal":
            equal.setdefault((opt,mom,scale),{})[rule]=trial
            continue
        bank=[]
        for encoded,record in library.items():
            ref,_,label,_=json.loads(encoded)
            if ref!=opt:
                bank.append((label,features(record["varied"])))
        x=features(support[trial]["readouts"])
        transfer.append(dict(target=opt,rule=rule,momentum=mom,scale=scale,
                             **{metric:classify(x,bank,metric) for metric in x}))
    bounds=[]
    for (opt,mom,scale),ids in equal.items():
        a,b=ids["sequence"],ids["token"]
        assert support[a]["readouts"]==support[b]["readouts"]
        row=dict(optimizer=opt,momentum=mom,scale=scale)
        for metric in ("readouts","coordinates"):
            left,right=np.array(future[a][metric]),np.array(future[b][metric])
            row[metric]=np.linalg.norm(left-right)/(np.linalg.norm(left)+np.linalg.norm(right))
        bounds.append(row)
    tables=ROOT/"tables"
    tables.mkdir(exist_ok=True)
    pd.DataFrame(bounds).to_csv(tables/"prior_pair_bounds.csv",index=False)
    pd.DataFrame(transfer).to_csv(tables/"prior_posthoc_transfer.csv",index=False)


if __name__=="__main__":
    main()

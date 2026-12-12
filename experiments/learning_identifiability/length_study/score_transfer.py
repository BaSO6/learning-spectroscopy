"""Unseal after the freeze. Retain both directions, every task and every prediction."""
import hashlib
import json
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
TABLES=ROOT/"tables"


def load(name):
    return json.loads((OUT/name).read_text())


def main():
    receipt=load("transfer_receipt.json")
    for name,expected in receipt["files"].items():
        assert hashlib.sha256((OUT/name).read_bytes()).hexdigest()==expected
    assert hashlib.sha256((ROOT/"transfer_blind.py").read_bytes()).hexdigest()==receipt["observer_sha256"]
    key=load("transfer_private.json")
    canonical=json.dumps(key,sort_keys=True,separators=(",",":")).encode()
    assert hashlib.sha256(canonical).hexdigest()==load("transfer_commit.json")["sha256"]
    library,public=load("transfer_library.json"),load("transfer_support.json")
    frozen=load("transfer_frozen.json")
    labels=key["trials"]
    assert set(labels)==set(public)==set(frozen["opposite"])==set(frozen["same"])
    assert len(labels)==128 and len(library)==64
    items=load("transfer_items.json")
    questions=[item["prompt"] for tasks in items.values() for item in tasks]
    assert len(questions)==len(set(questions))==36
    refs={row["seed"] for row in library}
    targets={row["seed"] for row in labels.values()}
    assert not refs.intersection(targets) and len(refs)==4 and len(targets)==8
    for kind in ("sgd","adamw"):
        for field in ("rate","momentum"):
            a={r[field] for r in library if r["optimizer"]==kind}
            b={r[field] for r in labels.values() if r["optimizer"]==kind}
            assert len(a)==len(b)==2 and a.isdisjoint(b)
    output=[]
    for trial,truth in labels.items():
        source=public[trial]["reference_optimizer"]
        assert source!=truth["optimizer"] and len(public[trial]["readouts"])==36
        for mode,all_trials in frozen.items():
            for metric,pred in all_trials[trial].items():
                assert pred in ("token","sequence","tie")
                hit=.5 if pred=="tie" else float(pred==truth["rule"])
                output.append(dict(trial=trial,mode=mode,source=source if mode=="opposite" else truth["optimizer"],
                    **truth,metric=metric,prediction=pred,score=hit))
    df=pd.DataFrame(output)
    TABLES.mkdir(exist_ok=True)
    df.to_csv(TABLES/"transfer_predictions.csv",index=False)
    draw=np.random.default_rng(98731).integers(0,8,(4000,8))
    summary=[]
    for (mode,metric),records in df.groupby(["mode","metric"]):
        for target,group in [*records.groupby("optimizer"),("both",records)]:
            by_seed=group.groupby("seed").score.mean().sort_index()
            assert len(by_seed)==8
            lo,hi=np.percentile(by_seed.values[draw].mean(axis=1),[2.5,97.5])
            summary.append(dict(mode=mode,metric=metric,target=target,correct=(group.score==1).sum(),
                                ties=(group.score==.5).sum(),n=len(group),accuracy=by_seed.mean(),ci_low=lo,ci_high=hi))
    pd.DataFrame(summary).to_csv(TABLES/"transfer_summary.csv",index=False)
    for field in ("seed","rate","momentum","rule"):
        table=df.groupby(["mode","metric","optimizer",field]).score.agg(["sum","size","mean"])
        table.to_csv(TABLES/f"transfer_by_{field}.csv")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--answer-first", action="store_true")
    args = parser.parse_args()
    if args.answer_first:
        OUT = ROOT/"answer_first"/"results"
        TABLES = ROOT/"answer_first"/"tables"
    main()

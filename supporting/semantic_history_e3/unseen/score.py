"""Score all sealed unseen-objective trajectories without refitting any predictor."""
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from semantic_history_e1 import core
from semantic_history_e2.analysis import bootstrap_weights


def statistics(values, weights):
    draws = np.einsum("bi,i->b",weights,values.reshape(-1))
    return dict(mean=float(values.mean()), ci95=np.quantile(draws,[0.025,0.975]).tolist())


def summarize():
    manifest = json.loads((ROOT/"manifest.json").read_text())
    for p,expected in manifest["files"].items():
        if hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != expected:
            raise ValueError(p)
    inits, episodes = manifest["inits"], manifest["episodes"]
    keys = [("common", 0)] + [(f"{n}/{r}",t) for n in manifest["objectives"]
                              for r in manifest["rules"] for t in (16,64)]
    arms = "ABCD"
    arr = np.full((len(keys),len(inits),len(episodes),4,2,2,5), np.nan)
    hashes = {}
    for init in inits:
        p = ROOT / f"raw-{init}.jsonl.gz"
        hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        with gzip.open(p,"rt") as stream:
            for line in stream:
                r=json.loads(line)
                first,second = r["first"],r["second"]
                assert r["init"] == init
                words = r["tokens"]
                exact = [tuple(w)==core.ANSWERS[q][first] for q,w in enumerate(words)]
                invalid = [tuple(w) not in core.ANSWERS[q] for q,w in enumerate(words)]
                cell = arr[keys.index((r["key"],r["t"])), inits.index(init), episodes.index(r["seed"]),
                           arms.index(r["arm"]),first,second]
                if np.isfinite(cell).any():
                    raise ValueError("Duplicate endpoint")
                cell[:] = (np.mean(exact),np.mean(r["nll"]),r["task_acc"],r["path_length"],np.mean(invalid))
    if not np.isfinite(arr).all():
        raise ValueError("Missing or nonfinite observations")
    for j,(key,t) in enumerate(keys):
        if key.endswith("equal_path") and not np.allclose(arr[j,...,3],t*0.03,rtol=1e-6):
            raise ValueError("Step normalization failed")
    w = bootstrap_weights(len(inits),len(episodes))
    metric_names = ["exact","nll","task_acc","path_length","invalid"]
    all_stats={}
    for a,(key,t) in enumerate(keys):
        x=arr[a]
        splits = dict(order=(x[:,:,:,0,1]+x[:,:,:,1,0])/2,
                      fixed_A=(x[:,:,:,0,0]+x[:,:,:,1,0])/2,
                      fixed_B=(x[:,:,:,0,1]+x[:,:,:,1,1])/2)
        cell = {}
        for split,v in splits.items():
            result={}
            for g,arm in enumerate(arms):
                result[arm]={m:statistics(v[:,:,g,k],w) for k,m in enumerate(metric_names)}
                result[arm]["correct_sentences"]=round(v[:,:,g,0].sum()*4)
                result[arm]["sentences"]=len(inits)*len(episodes)*4
            result["C_minus_B_correct"]=statistics(v[:,:,2,0]-v[:,:,1,0],w)
            cell[split]=result
        c=cell["order"]["C"]["exact"]
        cell["passes_native_criterion"]=(c["mean"]>=0.75 and c["ci95"][0]>0.5 and
                min(cell[k]["C"]["exact"]["mean"] for k in ("fixed_A","fixed_B"))>0.5)
        all_stats.setdefault(key,{})[t]=cell
    payload = dict(manifest_sha256=hashlib.sha256((ROOT/"manifest.json").read_bytes()).hexdigest(),
                   verified_records=int(np.prod(arr.shape[:-1])),raw_sha256=hashes,stats=all_stats)
    (ROOT/"results.json").write_text(json.dumps(payload, indent=2,allow_nan=False))
    for key,r in all_stats.items():
        if 64 in r:
            x=r[64]
            print(key,*(x["order"][g]["correct_sentences"] for g in ("A","B","C","D")),
                  x["passes_native_criterion"])


if __name__=="__main__":
    summarize()

"""Develop, seal, and test frozen zero-step readouts on genuinely new trajectories."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
E2 = ROOT.parents[1] / "semantic_history_e2"
sys.path.insert(0, str(E2))
import geometry
import experiment
import trajectory
from experiment import INITS, LENGTHS, e1, core

FIT = tuple(range(461000, 461032))
VALID = tuple(range(462000, 462024))
TEST = tuple(range(851000, 851032))
ARMS = ("plain", "prepared")
METHODS = ("fixed", "recentered", "length_specific")
TARGET = 0.20


def read(name):
    return json.loads((ROOT / name).read_text())


def write(name, value):
    (ROOT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_inputs():
    manifest = json.loads((E2 / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        if digest(E2 / name) != expected:
            raise ValueError(f"E2 seal mismatch: {name}")
    if (set(TEST) & (set(FIT) | set(VALID) | set(geometry.DEV) | set(manifest["evaluation_seeds"]))
            or set(FIT) & set(VALID)):
        raise ValueError("Seed overlap")


def full_sentence(model, state, data):
    with torch.no_grad():
        scores = e1.answer_scores(model, state)
        generated = [e1.in_words(e1.greedy(model, state, q)) for q in (0, 1)]
        probs = scores.log_softmax(-1).double().tolist()
        return {"generation": generated, "logp": probs,
                "ordinary_acc": float(core.normal_accuracy(model, state, data))}


def worker(args):
    init, seeds, mode, calibration = args
    torch.set_num_threads(1)
    np.seterr(over="raise", invalid="raise", divide="raise")
    net = core.make_model(init)
    ck = torch.load(E2 / f"checkpoint-{init}.pt", weights_only=True, map_location="cpu")
    lengths = (0,) if mode == "validate" else LENGTHS
    all_rows = []
    with np.load(E2 / geometry.FIT_FILE, allow_pickle=False) as f:
        saved = {name:f[name] for name in f.files if name.startswith(f"i{init}_")}
    for arm in ARMS:
        prepared = arm == "prepared"
        prep = ck["prep"] if prepared else None
        start = e1.add(ck["base"], prep) if prepared else ck["base"]
        reader = ck["reader_prep" if prepared else "reader_base"]
        key = f"i{init}_{arm}_"
        centers = saved[key+"centers"]
        weights = saved[key+"weights"]
        biases = saved[key+"biases"]
        cal = None if mode == "fit" else calibration[str(init)][arm]
        for episode in seeds:
            paths = [trajectory.trace(net, start, episode, bool(c), lengths) for c in (0, 1)]
            if mode == "test":
                data = core.episode(episode)
            for idx, k in enumerate(lengths):
                pair = np.stack([geometry.parameters(t[k]) for t in paths])
                z = geometry.mv(pair-centers[0],weights[0])+biases[0]
                row = dict(init=init,episode=episode,arm=arm,length=k)
                if mode == "fit":
                    row["score"] = z.tolist()
                else:
                    scale = cal["multiplier"]
                    row["fixed"] = (z*scale).tolist()
                    row["recentered"] = ((z-cal["midpoint_drift"][idx])*scale).tolist()
                    row["length_specific"] = ((geometry.mv(pair-centers[idx],weights[idx])
                                               + biases[idx])*scale).tolist()
                    d = pair[1]-pair[0]
                    if k == 0:
                        d0 = d
                        norm0 = np.linalg.norm(d0)
                    norm = np.linalg.norm(d)
                    if norm0 == 0 or norm == 0:
                        raise ValueError(f"Indistinguishable weights in {init,episode,arm,k}")
                    row.update(distance=float(norm), relative_distance=float(norm/norm0),
                               cosine=float(np.sum(d*d0)/(norm*norm0)))
                    if mode == "test" and k in (0,64):
                        row["native"] = [full_sentence(net, t[k], data) for t in paths]
                        row["posthoc"] = [full_sentence(net, experiment.add_reader(t[k],reader,prep),
                                                       data) for t in paths]
                all_rows.append(row)
    return all_rows


def collect(seeds, mode, workers, calibration=None):
    jobs = [(i,seeds,mode,calibration) for i in INITS]
    if workers == 1:
        return [r for job in jobs for r in worker(job)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return [r for group in pool.map(worker,jobs) for r in group]


def nll(logits):
    return np.logaddexp(0, logits * np.array([1.,-1.]))


def calibrate(rows):
    cal = {}
    for i in INITS:
        cal[str(i)] = {}
        for arm in ARMS:
            group = [r for r in rows if r["init"] == i and r["arm"] == arm]
            x = np.array([[r["score"] for r in group if r["length"] == k] for k in LENGTHS])
            lo,hi = .01,1.
            a,b = float(nll(x[0]*lo).mean()),float(nll(x[0]*hi).mean())
            if not a >= TARGET >= b:
                raise ValueError(f"Calibration target unreachable: {i} {arm}: {a}, {b}")
            for _ in range(50):
                mid = (lo+hi)/2
                if nll(x[0]*mid).mean() > TARGET:
                    lo = mid
                else:
                    hi = mid
            scale = (lo+hi)/2
            cal[str(i)][arm] = {"multiplier":scale,"raw_nll":b,
                "calibrated_nll":float(nll(x[0]*scale).mean()),
                "midpoint_drift":(x.mean(axis=(1,2))-x[0].mean()).tolist()}
    return cal


def arrays(rows, seeds, arm, length):
    group = sorted((r for r in rows if r["arm"] == arm and r["length"] == length),
                   key=lambda r:(r["init"],r["episode"]))
    if [(r["init"],r["episode"]) for r in group] != [(i,e) for i in INITS for e in seeds]:
        raise ValueError("Incomplete or duplicate event pairs")
    dims = (len(INITS),len(seeds))
    vals = {}
    for m in METHODS:
        z = np.array([r[m] for r in group])
        hit = np.stack((z[:,0]<=0,z[:,1]>0),axis=1)
        vals[m+"_acc"] = hit.mean(1).reshape(dims)
        vals[m+"_both"] = hit.all(1).reshape(dims).astype(float)
        vals[m+"_nll"] = nll(z).mean(1).reshape(dims)
        vals[m+"_separation"] = (z[:,1]-z[:,0]).reshape(dims)
    for m in ("distance","relative_distance","cosine"):
        vals[m] = np.array([r[m] for r in group]).reshape(dims)
    if "native" in group[0]:
        for m in ("native","posthoc"):
            hit,nlls,ordinary = [],[],[]
            for r in group:
                matched, losses = [],[]
                for c,obs in enumerate(r[m]):
                    for q in (0,1):
                        matched.append(obs["generation"][q]==e1.in_words(core.ANSWERS[q][c]))
                        losses.append(-obs["logp"][q][c])
                hit.append(np.mean(matched))
                nlls.append(np.mean(losses))
                ordinary.append(np.mean([o["ordinary_acc"] for o in r[m]]))
            vals[m+"_exact"] = np.array(hit).reshape(dims)
            vals[m+"_nll"] = np.array(nlls).reshape(dims)
            vals[m+"_ordinary"] = np.array(ordinary).reshape(dims)
    return vals


def analyze(rows, seeds, lengths):
    rng = np.random.default_rng(49337)
    wi = rng.multinomial(len(INITS),np.full(len(INITS),1/len(INITS)),5000)
    we = rng.multinomial(len(seeds),np.full(len(seeds),1/len(seeds)),5000)
    def estimate(a):
        boot = np.einsum("bi,ie,be->b",wi,a,we,optimize=False)/a.size
        return {"mean":float(a.mean()),"ci95":np.quantile(boot,[.025,.975]).tolist(),
                "mean_by_init":a.mean(1).tolist()}
    vals = {a:{k:arrays(rows,seeds,a,k) for k in lengths} for a in ARMS}
    summary = {a:{str(k):{name:estimate(v) for name,v in d.items()} for k,d in group.items()}
               for a,group in vals.items()}
    def diff(k, m):
        return vals["plain"][k][m]-vals["prepared"][k][m]
    initial_nll = estimate(diff(0,"fixed_nll"))
    initial_acc = estimate(diff(0,"fixed_acc"))
    match = (all(vals[a][0]["fixed_acc"].mean() >= .95 for a in ARMS)
             and abs(initial_acc["mean"]) <= .025
             and initial_nll["ci95"][0]>-.04 and initial_nll["ci95"][1]<.04)
    result = {"match_passed":bool(match),"plain_minus_prepared_nll0":initial_nll,
              "plain_minus_prepared_acc0":initial_acc,"arms":summary}
    if 64 in lengths:
        result["primary_plain_minus_prepared_nll_growth"] = estimate(
            diff(64,"fixed_nll")-diff(0,"fixed_nll"))
        result["plain_minus_prepared_fixed_accuracy64"] = estimate(diff(64,"fixed_acc"))
        result["prepared_minus_plain_distance_retention64"] = estimate(-diff(64,"relative_distance"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("develop","seal","test","verify"))
    parser.add_argument("--workers", type=int, default=3)
    args=parser.parse_args()
    check_inputs()
    if args.stage=="develop":
        if (ROOT/"seal.json").exists():
            raise ValueError("Calibration has already been sealed")
        cal=calibrate(collect(FIT,"fit",args.workers))
        rows=collect(VALID,"validate",args.workers,cal)
        write("calibration.json",cal)
        write("validation.json",analyze(rows,VALID,(0,)))
    elif args.stage=="seal":
        if (ROOT/"seal.json").exists():
            raise ValueError("Seal already exists")
        files=["protocol.md","matched.py","calibration.json","validation.json"]
        write("seal.json",{"files":{p:digest(ROOT/p) for p in files},
              "e2_manifest_sha256":digest(E2/"manifest.json"),"initializations":INITS,
              "fit":FIT,"validation":VALID,"test":TEST,
              "validation_match_passed":read("validation.json")["match_passed"]})
    else:
        seal=read("seal.json")
        if (any(digest(ROOT/p)!=h for p,h in seal["files"].items())
                or digest(E2/"manifest.json")!=seal["e2_manifest_sha256"]
                or tuple(seal["test"])!=TEST):
            raise ValueError("E3-A seal mismatch")
        if args.stage=="test":
            if (ROOT/"records.json").exists():
                raise ValueError("Test outputs already present")
            rows=collect(TEST,"test",args.workers,read("calibration.json"))
            (ROOT/"records.json").write_text(json.dumps(rows,ensure_ascii=False,allow_nan=False))
            write("results.json",analyze(rows,TEST,LENGTHS))
        else:
            rows=read("records.json")
            recomputed=analyze(rows,TEST,LENGTHS)
            if len(rows)!=len(INITS)*len(TEST)*len(ARMS)*len(LENGTHS) or recomputed!=read("results.json"):
                raise ValueError("Independent aggregation or completeness check failed")
            if any(r["fixed"]!=r["length_specific"] for r in rows if r["length"]==0):
                raise ValueError("Zero-step classifiers disagree")
            write("verification.json",{"complete":True,"paired_records":len(rows),
                  "native_or_posthoc_sentence_generations":sum(8 for r in rows if "native" in r),
                  "records_sha256":digest(ROOT/"records.json"),"results_sha256":digest(ROOT/"results.json"),
                  "test_match_passed":recomputed["match_passed"]})
    print(args.stage,"complete",flush=True)


if __name__=="__main__":
    main()

"""Show prediction curves to a blind writer, commit the writer's comparisons, then score."""
import argparse
import ast
import hashlib
import json
import math
import operator
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent
PUBLIC = ROOT.parent / "public"
SIG = ROOT.parent.parent / "signature"
sys.path.insert(0, str(SIG))
import predictor


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def save(path, data):
    with path.open("x") as out:
        json.dump(data, out, indent=2, ensure_ascii=False, allow_nan=False)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cards():
    for name, sha in read(SIG / "manifest.json")["files"].items():
        assert digest(SIG / name) == sha
    data = rows(PUBLIC / "endpoints.jsonl")
    queries = read(PUBLIC / "signatures.json")
    info = read(PUBLIC / "info.json")
    w = torch.load(SIG / "weights.pt", weights_only=True)["prospective"]
    keys = sorted(queries)
    assert set(keys) == {f"{axis}{i}" for axis in "PQ" for i in range(5)}
    assert len({r["id"] for r in data}) == len(data) == 40
    sigs = torch.stack([predictor.signature(predictor.as_batch(queries[k]), w["ref"]) for k in keys])
    curves = {}
    # Source mapping is withheld from the writer. Both cards use the same factual case.
    for card, source in [("K", "d_only"), ("V", "endpoint")]:
        model = predictor.Mix(source == "endpoint")
        model.load_state_dict(w[source])
        curves[card] = {}
        for item in data:
            z = (torch.tensor(item["theta"]) - w["mu"]) / w["sd"]
            with torch.no_grad():
                output = model(sigs, z.expand(len(keys), -1)).tolist()
            curves[card][item["id"]] = {k: dict(rho=p[0], cosine=p[1]) for k, p in zip(keys, output)}
    save(ROOT / "curves.json", curves)
    anchor = info["anchor_id"]
    for name in curves:
        save(ROOT / f"card-{name}.json", dict(descriptions=info["descriptions"],
             strengths=[0, .25, .5, .75, 1], anchor=curves[name][anchor]))


OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
FUN = {"min": min, "max": max, "abs": abs}


def evaluate(expression, vals):
    def visit(node):
        if isinstance(node, ast.Name) and node.id in vals:
            return vals[node.id]
        if isinstance(node, ast.Constant) and type(node.value) in (float,int):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -visit(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUN and not node.keywords:
            return FUN[node.func.id](*(visit(arg) for arg in node.args))
        raise ValueError(f"Unsupported expression: {expression}")
    return visit(ast.parse(expression, mode="eval").body)


def gap(statement, curve):
    vals = {f"{k}_{v}": value for k, row in curve.items() for v, value in row.items()}
    value = evaluate(statement["left"], vals) - evaluate(statement["right"], vals)
    assert math.isfinite(value)
    return value


def sign(value):
    return 0 if abs(value) <= 1e-6 else 1 if value > 0 else -1


def seal():
    hypotheses = read(ROOT / "claims.json")
    assert set(hypotheses) == {"K","V"}
    curves = read(ROOT / "curves.json")
    guesses = {hyp: {reader: {i: gap(statement,c) for i,c in cases.items()}
                     for reader,cases in curves.items()} for hyp,statement in hypotheses.items()}
    save(ROOT / "predictions.json", guesses)
    files = [ROOT / n for n in ["run.py","protocol.md","curves.json","card-K.json","card-V.json",
             "claims.json","predictions.json"]] + [PUBLIC / n for n in ["info.json","signatures.json","endpoints.jsonl"]]
    save(ROOT / "seal.json", {str(p.relative_to(ROOT.parent)):digest(p) for p in files})


def score_one(ys, preds):
    assert len(ys) == len(preds)
    classes = sorted(set(ys) - {0})
    acc = sum(y == p for y,p in zip(ys,preds) if y != 0) / max(1,sum(y != 0 for y in ys))
    balanced = None if len(classes)!=2 else sum(sum(y==p==v for y,p in zip(ys,preds))/ys.count(v) for v in classes)/2
    return dict(correct=sum(y==p and y!=0 for y,p in zip(ys,preds)),n=len(ys),positive_truth=ys.count(1),
                negative_truth=ys.count(-1),ties=ys.count(0),positive_predictions=preds.count(1),
                predicted_ties=preds.count(0),accuracy=acc,balanced_accuracy=balanced)


def score(truth_path):
    for name, sha in read(ROOT / "seal.json").items():
        assert digest(ROOT.parent / name) == sha
    hypotheses = read(ROOT / "claims.json")
    guesses = read(ROOT / "predictions.json")
    anchor = read(PUBLIC / "info.json")["anchor_id"]
    truth, groups = {}, {}
    for r in rows(truth_path):
        curve = truth.setdefault(r["id"],{})
        assert r["query"] not in curve
        curve[r["query"]] = {k:r[k] for k in ["rho","cosine"]}
        groups[r["id"]] = (r["episode"],r["law"])
    assert len(truth)==40 and all(len(c)==10 for c in truth.values())
    results = {}
    for name,claim in hypotheses.items():
        real = {i:gap(claim,v) for i,v in truth.items()}
        report = dict(claim=claim,anchor_real_gap=real[anchor],
                      anchor_predicted_gaps={k:d[anchor] for k,d in guesses[name].items()},strata={})
        for label, ids in [("replication",[i for i in truth if i!=anchor]),
                           ("new_episode_and_law",[i for i in truth if groups[i][0]!=groups[anchor][0]
                                               and groups[i][1]!=groups[anchor][1]])]:
            ys = [sign(real[i]) for i in ids]
            result = {k:score_one(ys,[sign(d[i]) for i in ids]) for k,d in guesses[name].items()}
            result["anchor_constant"] = score_one(ys,[sign(guesses[name][name][anchor])]*len(ids))
            report["strata"][label] = result
        results[name] = report
    save(ROOT / "results.json", dict(truth_hash=digest(truth_path), hypotheses=results))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["cards","seal","score"])
    parser.add_argument("truth",type=Path,nargs="?")
    args=parser.parse_args()
    if args.stage=="cards":
        cards()
    elif args.stage=="seal":
        seal()
    else:
        score(args.truth)

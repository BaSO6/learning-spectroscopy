"""Offline integrity, independent replay, and end-to-end reconstruction of E6."""
import argparse
import gzip
import hashlib
import json
import math
import os
from html.parser import HTMLParser
from itertools import zip_longest
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import unquote, urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEPENDENCIES = ["semantic_history_e4/observer/shared.py", "semantic_history_e5/continuous/run.py"]


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_map(directory, values):
    for name, expected in values.items():
        p = directory / name
        if digest(p) != expected:
            raise ValueError(f"SHA-256 mismatch for {p}")


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.refs = []

    def handle_starttag(self, tag, attrs):
        self.refs.extend(v for k,v in attrs if k in ("href","src","xlink:href") and v)


def check():
    manifest = ROOT / "SHA256SUMS.txt"
    if manifest.is_file():
        records = dict((name,sha) for sha,name in (line.split("  ",1) for line in manifest.read_text().splitlines()))
        verify_map(ROOT, records)
    else:
        records = {}
    verify_map(ROOT,load(HERE/"design-seal.json")["files"])
    verify_map(HERE,load(HERE/"evaluation/freeze.json")["files"])
    verify_map(HERE,load(HERE/"corpus/seal.json"))
    for name in ("seal.json","shared-design-seal.json"):
        verify_map(HERE/"teacher",load(HERE/"teacher"/name)["files"])
    e = HERE/"evaluation"
    inp,sub = load(e/"input-seal.json"),load(e/"prediction-seal.json")
    verify_map(e,{"freeze.json":inp["freeze"],"inputs.jsonl.gz":inp["inputs"],
                  "private/truth.jsonl.gz":inp["key"],"private/identities.json":inp["identities"],
                  "predictions.jsonl.gz":sub["predictions"],"input-seal.json":sub["input_seal"]})
    assert sub["inputs"] == inp["inputs"] and sub["freeze"] == inp["freeze"]
    t = HERE/"teacher"
    shared = load(t/"shared-submission.json")
    verify_map(t,{"shared-predictions.jsonl.gz":shared["predictions"],"shared-design-seal.json":shared["design"],
                  "shared-digit-records.json":shared["digits"]})
    nlinks=0
    for page in list(HERE.rglob("*.md"))+list(HERE.rglob("*.html")):
        source = page.read_text()
        if page.suffix == ".html":
            parser=Links()
            parser.feed(source)
            links=parser.refs
        else:
            links=re.findall(r"\[[^\]]*\]\(([^)\s]+)\)",source)
        for link in links:
            u=urlsplit(link)
            if u.scheme or not u.path or u.netloc:
                continue
            target=(page.parent/unquote(u.path)).resolve()
            assert target.is_file() and target.is_relative_to(ROOT), (page,link)
            nlinks+=1
    print(f"OK: {len(records)} archive file hashes, all experiment seals, {nlinks} local report links.",flush=True)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys(),(a.keys(),b.keys())
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    elif isinstance(a,float):
        assert math.isclose(a,b,rel_tol=3e-6,abs_tol=3e-7),(a,b)
    else:
        assert a==b,(a,b)


def copy_project(work):
    shutil.copytree(HERE,work/HERE.name,ignore=shutil.ignore_patterns("__pycache__",".DS_Store","*.pyc"))
    for dep in DEPENDENCIES:
        target=work/dep
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/dep,target)


def run(work,args):
    env=os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE="1",MPLCONFIGDIR=str(work/"mpl-cache"),OPENBLAS_NUM_THREADS="1")
    subprocess.run([sys.executable,*args],cwd=work/HERE.name,env=env,check=True,stdout=subprocess.DEVNULL)
    print("OK: "+" ".join(args),flush=True)


def replay(work):
    jobs=[("evaluation/score.py",["--verify"],None),
          ("corpus/verify.py",[],"corpus/verification.json"),
          ("mechanism/replay.py",[],"mechanism/replay.json"),
          ("teacher/verify.py",[],"teacher/sampling-verification.json"),
          ("teacher/shared_verify.py",[],"teacher/shared-verification.json"),
          ("teacher/four_steps.py",[],"teacher/four-step.json"),
          ("evaluation/sensitivity.py",[],"evaluation/sensitivity.json"),
          ("mechanism/pairing.py",[],"mechanism/pairing.json"),
          ("mechanism/propagation.py",[],"mechanism/propagation.json"),
          ("brief.py",[],None)]
    for cmd,args,output in jobs:
        run(work,[cmd]+args)
        if output:
            compare(load(HERE/output),load(work/HERE.name/output))


def rebuild(work):
    # Rerun real trajectories from the published starts. Anonymous ids and gzip headers are fresh.
    e=work/HERE.name/"evaluation"
    for name in ("input-seal.json","prediction-seal.json","inputs.jsonl.gz","predictions.jsonl.gz","results.json","private/truth.jsonl.gz"):
        (e/name).rename(work/("archived-"+Path(name).name))
    run(work,["evaluation/evaluate.py","generate"])
    for name in ("inputs.jsonl.gz","private/truth.jsonl.gz"):
        with gzip.open(e/name,"rt") as new, gzip.open(work/("archived-"+Path(name).name),"rt") as old:
            for new_line,old_line in zip_longest(new,old):
                x,y=json.loads(new_line),json.loads(old_line)
                del x["id"],y["id"]
                compare(x,y)
    # Move the published truth outside the endpoint reader's working tree during submission.
    (e/"private").rename(work/"held-private")
    run(work,["evaluation/evaluate.py","submit"])
    (work/"held-private").rename(e/"private")
    run(work,["evaluation/score.py"])
    old,new=load(HERE/"evaluation/results.json"),load(e/"results.json")
    del old["prediction_seal"],new["prediction_seal"]
    compare(old,new)
    run(work,["design.py"])
    import torch
    a=torch.load(HERE/"design.pt",weights_only=True)
    b=torch.load(work/HERE.name/"design.pt",weights_only=True)
    assert a.keys()==b.keys()
    for key in a:
        torch.testing.assert_close(a[key],b[key],rtol=2e-5,atol=2e-6)
    assert load(HERE/"C-corpus.json")==load(work/HERE.name/"C-corpus.json")
    print("OK: all held-out input states, history keys, aggregate scores, optimized preparation and 96-row C corpus.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("--replay",action="store_true",help="Rescore and run independent checks in a temporary copy.")
    parser.add_argument("--rebuild",action="store_true",help="Regenerate main held-out inputs, predictions and design in a temporary copy.")
    args=parser.parse_args()
    check()
    if args.replay or args.rebuild:
        with tempfile.TemporaryDirectory(prefix="fish-e6-offline-") as temp:
            work=Path(temp)
            copy_project(work)
            if args.replay:replay(work)
            if args.rebuild:rebuild(work)

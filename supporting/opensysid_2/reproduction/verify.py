"""Check a released bundle and replay numerics in an isolated disposable copy."""
import argparse
import hashlib
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import unquote,urlsplit

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"opensysid_2"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def manifest(root):
    result={}
    for line in (root/"MANIFEST.sha256").read_text().splitlines():
        digest,name=line.split("  ",1)
        path=root/name
        assert name not in result and len(digest)==64 and path.resolve().is_relative_to(root.resolve()),name
        assert sha(path)==digest,name
        result[name]=digest
    return result


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls=[]

    def handle_starttag(self,tag,attrs):
        for key,url in attrs:
            if tag in ("a","img","script","link","source") and key in ("src","href") and url:
                self.urls.append(url)


def local_refs(base):
    count=0
    for p in sorted(base.rglob("*")):
        if p.suffix not in (".md",".html"): continue
        if p.suffix==".md":
            urls=re.findall(r"\[[^\]]*\]\(<?([^)>]+)>?\)",p.read_text())
        else:
            parser=Links()
            parser.feed(p.read_text())
            urls=parser.urls
        for u in urls:
            part=urlsplit(u)
            if part.scheme or not part.path or u.startswith("//"): continue
            loc=(p.parent/unquote(part.path)).resolve()
            assert loc.is_relative_to(base.parent) and loc.exists(),(p,u)
            count+=1
    return count


def seal_chain(base):
    main=base/"main"; obs=base/"observer"; sem=base/"semantic"; struct=base/"structure"
    def table(where,entries):
        for k,digest in entries.items():
            assert sha(where/k)==digest,(where,k)
    table(base.parent,read(main/"design-seal.json"))
    for name in ("dev","test"):
        table(main,read(main/f"{name}-seal.json"))
    table(obs,read(obs/"protocol-seal.json"))
    entry=read(obs/"frozen.json")
    table(obs,entry["files"])
    for split,v in entry["development"].items(): assert sha(main/f"{split}.npz")==v
    rec=read(obs/"receipt.json")
    assert rec=={"predictions":sha(obs/"submission.npz"),"public":sha(main/"test-public.npz"),"frozen":sha(obs/"frozen.json")}
    table(struct,read(struct/"protocol-seal.json")); table(struct,read(struct/"fresh-seal.json"))
    entry=read(struct/"seal.json")
    table(struct,entry["files"]); table(main,entry["inputs"])
    rec=read(struct/"endpoint-submission-seal.json")
    assert rec==dict(predictions=sha(struct/"endpoint-submission.npz"),public=sha(main/"test-public.npz"),
                     dictionary_seal=sha(struct/"seal.json"),script=sha(struct/"submit.py"))
    table(base,read(sem/"freeze.json"))
    rec=read(sem/"prediction-seal.json")
    for key, path in (("public_inputs",main/"test-public.npz"),("wordheads",sem/"freeze.json"),("forecasts",sem/"forecasts.npz")):
        assert sha(path)==rec[key]
    table(base,read(base/"function_draws/seal.json"))


def equivalent(expected,observed):
    import numpy as np
    if expected.suffix==".json":
        lhs,rhs=read(expected),read(observed)
        def compare(a,b):
            if isinstance(a,dict): return isinstance(b,dict) and a.keys()==b.keys() and all(compare(a[k],b[k]) for k in a)
            if isinstance(a,list): return isinstance(b,list) and len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
            if isinstance(a,float): return bool(np.isclose(a,b,rtol=2e-7,atol=2e-9))
            return a==b
        assert compare(lhs,rhs),expected
    elif expected.suffix==".npz":
        with np.load(expected,allow_pickle=False) as lhs, np.load(observed,allow_pickle=False) as rhs:
            assert set(lhs.files)==set(rhs.files), expected
            for k in lhs:
                if lhs[k].dtype.kind in "iufc":
                    np.testing.assert_allclose(lhs[k],rhs[k],rtol=2e-7,atol=2e-9,err_msg=str(expected)+":"+k)
                else:
                    assert np.array_equal(lhs[k],rhs[k]),(expected,k)
    else:
        assert expected.read_bytes()==observed.read_bytes(),expected


def execute(clone, entries):
    env=os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1",OMP_NUM_THREADS="1",
               PYTHONWARNINGS="default",PYTHONDONTWRITEBYTECODE="1",MPLCONFIGDIR=str(clone/"plot-cache"))
    for script,args,checks in entries:
        job=clone/"opensysid_2"/script
        result=subprocess.run([sys.executable,str(job),*args],cwd=clone,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        if result.returncode: raise RuntimeError(f"{script} {args}\n{result.stdout}")
        for name in checks: equivalent(BASE/name,clone/"opensysid_2"/name)
        print("OK",script,*args,flush=True)


def replay(clone):
    steps=[
        ("main/verify.py",[],["main/verification.json"]),
        ("audit/replay.py",[],["audit/replay.json"]),
        ("observer/twins.py",[],["observer/twins.json"]),
        ("observer/evaluate.py",["score"],["observer/results.json"]),
        ("structure/submit.py",[],[]),
        ("structure/curves.py",["verify"],[]),
        ("structure/verify_fit.py",[],[]),
        ("structure/verify_scores.py",[],[]),
        ("structure/figure.py",[],[]),
        ("structure/fresh.py",[str(clone/"opensysid_2/structure/frozen-counts.json"),"--verify"],[]),
        ("semantic/evaluate.py",["--verify"],[]),
        ("function_draws/run.py",[],["function_draws/results.json","function_draws/traces.npz"]),
        ("main/corpus.py",[],["main/corpus-records.npz","main/corpus-results.json"]),
        ("structure/report.py",[],["structure/结果.md"]),
        ("semantic/report.py",[],["semantic/结果.md"]),
    ]
    execute(clone,steps)
    main_report=clone/"opensysid_2/brief.py"
    if main_report.exists():
        execute(clone,[("brief.py",[],[])])
        assert (clone/"opensysid_2/实验简报.html").stat().st_size>3000
        print("OK",local_refs(clone/"opensysid_2"),"local source and report links after rebuild",flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--replay",action="store_true")
    parser.add_argument("--rebuild-data",action="store_true")
    a=parser.parse_args()
    files=manifest(ROOT)
    seal_chain(BASE)
    print("OK",len(files),"checksums, freeze/submit chains and",local_refs(BASE),"relative links",flush=True)
    if not (a.replay or a.rebuild_data): return
    with tempfile.TemporaryDirectory(prefix="opensysid2-") as scratch:
        clone=Path(scratch).resolve()
        for name in files:
            d=clone/name;d.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,d)
        if a.rebuild_data:
            execute(clone,[
                ("main/design.py",[],["main/design.json"]),
                ("main/export.py",["dev"],["main/train.npz","main/valid.npz"]),
                ("main/export.py",["test"],["main/test.npz","main/test-public.npz"]),
            ])
        if a.replay: replay(clone)


if __name__=="__main__":
    main()

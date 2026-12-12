"""Collect the complete released experiment and the four earlier files imported by its numeric core."""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROJECT = HERE.parent
ANCESTORS = (
    "semantic_history_e6/core.py", "semantic_history_e6/design.pt",
    "semantic_history_e5/continuous/run.py", "semantic_history_e4/observer/shared.py",
)
SKIP = {"__pycache__", ".DS_Store", ".pytest_cache", ".ruff_cache"}


def build(out):
    if out.exists():
        raise FileExistsError(out)
    for name in ("实验简报.html","main/test-seal.json","semantic/prediction-seal.json","observer/receipt.json",
                 "function_draws/results.json","structure/endpoint-submission-seal.json","reproduction/复核说明.md"):
        if not (PROJECT/name).is_file():
            raise FileNotFoundError(PROJECT/name)
    candidates = [ROOT/name for name in ANCESTORS]
    candidates.extend(p for p in PROJECT.rglob("*") if p.is_file() and not set(p.relative_to(PROJECT).parts)&SKIP
                      and p.suffix not in {".pyc",".log",".zip"} and not p.name.startswith("."))
    paths=sorted(candidates)
    lines=[]
    with tempfile.NamedTemporaryFile(dir=out.parent,suffix=".zip",delete=False) as temp:
        tmp=Path(temp.name)
    try:
        with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for p in paths:
                key=p.relative_to(ROOT).as_posix()
                if p.is_symlink():
                    raise ValueError(f"Unexpected symlink {key}")
                content=p.read_bytes()
                z.writestr(key,content)
                lines.append(hashlib.sha256(content).hexdigest()+"  "+key)
            z.writestr("MANIFEST.sha256","\n".join(lines)+"\n")
        with zipfile.ZipFile(tmp) as z:
            assert z.testzip() is None and len(z.namelist())==len(lines)+1
        os.link(tmp,out)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"{out}  {len(lines)+1} entries  {out.stat().st_size} bytes  {hashlib.sha256(out.read_bytes()).hexdigest()}")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT/"OpenSysID-2_复核材料.zip")
    build(parser.parse_args().output.resolve())

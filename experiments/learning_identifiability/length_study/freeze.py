"""Freeze predictions in a read-restricted observer before retrieving the private key."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import argparse
import subprocess

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"results"


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if (OUT/"transfer_private.json").exists():
        raise RuntimeError("Private labels already present in this directory.")
    files = ["transfer_commit.json", "transfer_library.json", "transfer_support.json"]
    _, library, support = [json.loads((OUT/f).read_text()) for f in files]
    assert len(library)==64 and len(support)==128
    observer = ROOT/"transfer_blind.py"
    policy = '(version 1)(allow default)(deny network*)(deny file-write*)(deny file-read* (subpath "'+str(Path.home())+'"))'
    pred = {}
    for mode in ("opposite","same"):
        pred[mode]={}
        for source in ("sgd","adamw"):
            bank = [dict(rule=r["rule"],readouts=r["readouts"]) for r in library if r["optimizer"]==source]
            trials = {key:r["readouts"] for key,r in support.items()
                      if (r["reference_optimizer"]==source)==(mode=="opposite")}
            assert len(trials)==64 and len(bank)==32
            stream = json.dumps(dict(library=bank,observations=trials))
            cmd = ["/usr/bin/sandbox-exec","-p",policy,"/usr/bin/python3","-I","-S","-B","-c",observer.read_text()]
            run = subprocess.run(cmd,input=stream,capture_output=True,text=True,cwd="/private/tmp",check=True)
            labels = json.loads(run.stdout)
            assert set(labels)==set(trials)
            pred[mode].update(labels)
    with (OUT/"transfer_frozen.json").open("x") as f:
        json.dump(pred,f,indent=2,sort_keys=True)
    receipt = dict(utc=datetime.now(timezone.utc).isoformat(),observer_sha256=file_hash(observer),
                   files={name:file_hash(OUT/name) for name in files+["transfer_frozen.json"]})
    (OUT/"transfer_receipt.json").write_text(json.dumps(receipt,indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--answer-first", action="store_true")
    args = parser.parse_args()
    if args.answer_first:
        OUT = ROOT/"answer_first"/"results"
    main()

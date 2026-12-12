"""Bookkeeping helpers. Holdout identities are sampled only after the evaluator freeze."""
from pathlib import Path
import hashlib
import itertools
import json

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
ARMS = ("A", "B", "C", "D_raw", "D_base", "D_shuffle", "E")
SCHEDULES = ("pre", "mixed")
TIMES = (0,64)
N_INITS = 8
N_EPISODES = 16
N_VARIANTS = 8


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def create_json(path, data):
    with Path(path).open("x") as out:
        json.dump(data,out,ensure_ascii=False,allow_nan=False,indent=2)


def paths_sha(paths,base=BASE):
    return {str(p.relative_to(base)):sha(p) for p in paths}


def verify_files(files,base=BASE):
    for name,digest in files.items():
        if sha(base/name)!=digest:
            raise RuntimeError(f"Frozen file changed: {name}")


def balanced_coefficients(init, episode):
    rng = np.random.default_rng(np.random.SeedSequence([init,episode,252249]))
    patterns = np.array(list(itertools.product([0,1],repeat=3)))
    low = rng.uniform(.00001,.49999,size=(4,3))
    beta = np.empty((8,3),dtype=np.float32)
    for i in range(4):
        beta[i] = np.where(patterns[i],1-low[i],low[i])
        beta[7-i] = 1-beta[i]
    return beta[rng.permutation(8)]

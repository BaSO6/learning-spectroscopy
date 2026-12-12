"""Bind all E2 training and scoring inputs before scoring any evaluation episodes."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
INITS = [501, 509, 521, 523, 541]

if __name__ == "__main__":
    checkpoints = [f"checkpoint-{i}.pt" for i in INITS]
    inputs = ["protocol.md", "trajectory.py", "experiment.py", "analysis.py", "geometry.py",
              "geometry-fit.npz", "transport.py", "seal.py", "collect.py", "plot.py",
              "../semantic_history_e1/core.py", "../semantic_history_e1/run.py", *checkpoints]
    files = {s: hashlib.sha256((ROOT / s).read_bytes()).hexdigest() for s in inputs}
    manifest = dict(files=files, checkpoints=checkpoints, initializations=INITS,
                    evaluation_seeds=list(range(821000, 821032)))
    with (ROOT / "manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2)
    print("Sealed", len(files), "inputs")

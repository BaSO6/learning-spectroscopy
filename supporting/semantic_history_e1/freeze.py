"""Bind the protocol, software, development-fitted readers and model weights before testing."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INITS = [401, 409, 419, 431, 443]


def freeze():
    destination = ROOT / "manifest.json"
    if destination.exists():
        raise FileExistsError(destination)
    checkpoints = [f"checkpoint-{seed}.pt" for seed in INITS]
    paths = ["protocol.md", "core.py", "run.py", "score.py", "channels.py", "channels-fit.json",
             "verify.py", "freeze.py", "twins.py", *checkpoints]
    files = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}
    manifest = dict(files=files, checkpoints=checkpoints, evaluation_seeds=list(range(811000, 811032)))
    destination.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Froze {len(paths)} files, {len(checkpoints)} models and 32 evaluation episodes")


if __name__ == "__main__":
    freeze()

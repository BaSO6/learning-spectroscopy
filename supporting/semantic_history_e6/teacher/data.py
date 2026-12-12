"""Numeric-only Student-side E6-D corpus loader. No dependency on Teacher or labels."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json

import torch

ROOT = Path(__file__).resolve().parent
ARMS = ("D_raw", "D_shuffle", "D_base")
NUM_BANKS = 96
ROWS = 96
MASK = 63


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def codes_to_features(codes):
    shifts = torch.arange(5, -1, -1, dtype=torch.long)
    return (2 * ((codes.long().unsqueeze(-1) >> shifts) & 1) - 1).float()


def bank_index(init_seed, episode_seed):
    key = f"e6d/1/{int(init_seed)}/{int(episode_seed)}".encode("ascii")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % NUM_BANKS


def verify_bank_line(tokens):
    if len(tokens) != ROWS or any(len(t) != 7 or set(t) - {"0", "1"} for t in tokens):
        raise ValueError("A corpus must contain exactly 96 seven-digit examples.")


@lru_cache(maxsize=6)
def load_numeric(arm, split):
    if arm not in ARMS or split not in ("dev", "test"):
        raise ValueError((arm,split))
    lines = (ROOT / f"{arm}.{split}.txt").read_text("ascii").splitlines()
    if len(lines) != NUM_BANKS:
        raise ValueError("Incorrect number of numeric-only banks.")
    rows = []
    for line in lines:
        tokens = line.split()
        verify_bank_line(tokens)
        rows.append([int(t,2) for t in tokens])
    tokens = torch.tensor(rows, dtype=torch.long)
    return codes_to_features(tokens >> 1), tokens & 1


def preparation(arm, init_seeds, episode_seeds, split="test"):
    if len(init_seeds) != len(episode_seeds):
        raise ValueError("Mismatched model/episode identifiers.")
    lookup = torch.tensor([bank_index(i,e) for i,e in zip(init_seeds,episode_seeds)],dtype=torch.long)
    features, labels = load_numeric(arm, split)
    return features[lookup], labels[lookup]


def check_seal():
    receipt = json.loads((ROOT / "seal.json").read_text())
    for name, expected in receipt["files"].items():
        if sha(ROOT/name) != expected:
            raise ValueError(f"Changed E6-D artifact {name}")
    return receipt

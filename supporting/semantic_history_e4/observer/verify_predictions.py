"""Before unblinding, verify the submitted rows, their commitments and deterministic inference."""
from collections import Counter
import itertools
import json
import random
import sys
from pathlib import Path

import torch

from develop import ROOT, digest, save_json
from predict import load_frozen, read_one


def verify(inputs):
    path = ROOT / "predictions.jsonl"
    seal = json.loads((ROOT / "predictions.sha256.json").read_text())
    if digest(path) != seal["output_sha256"] or digest(inputs) != seal["input_sha256"]:
        raise ValueError("Prediction or input hash mismatch")
    if seal["observer_manifest_sha256"] != digest(ROOT / "manifest.json"):
        raise ValueError("Observer seal mismatch")
    readers, byte, cals = load_frozen()
    n = seal["records"]
    sample_indices = set(random.Random(70931).sample(range(n), min(128, n)))
    seen = set()
    counts = Counter()
    n_replay = 0
    with inputs.open() as incoming, path.open() as outgoing:
        for idx, (x, y) in enumerate(itertools.zip_longest(incoming, outgoing)):
            if x is None or y is None:
                raise ValueError("Unmatched row")
            x, y = json.loads(x), json.loads(y)
            key = (x["id"],x["arm"])
            if key in seen or key != (y["id"], y["arm"]):
                raise ValueError("Duplicate or mismatched anonymous ID")
            seen.add(key)
            counts[y["arm"]] += 1
            if not (0 <= y["rho_interval"][0] <= y["rho"] <= y["rho_interval"][1]
                    and -1 <= y["cosine_interval"][0] <= y["cosine"] <= y["cosine_interval"][1] <= 1):
                raise ValueError("Invalid prediction intervals")
            if type(y["abstain"]) is not bool or not isinstance(y["report"], str):
                raise ValueError("Invalid rejection or decoded response")
            if idx in sample_indices:
                again = read_one(dict(x, id="independent replay"), readers, byte, cals)
                if any(y[k] != v for k,v in again.items() if k != "id"):
                    raise ValueError("Deterministic replay mismatch")
                n_replay += 1
    if len(seen) != n or n_replay != len(sample_indices):
        raise ValueError("Incomplete archive or replay")
    save_json(ROOT/"prediction-verification.json",
              dict(**seal, rows_per_arm=counts, checksum_file_sha256=digest(ROOT/"predictions.sha256.json"),
                   independently_reloaded_single_packet_replays=n_replay, all_fields_matched=True))


if __name__ == "__main__":
    verify(Path(sys.argv[1]))

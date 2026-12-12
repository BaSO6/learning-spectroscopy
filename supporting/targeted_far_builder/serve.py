"""Evaluate only selected inputs and atomically publish the resulting Top-5 observations."""
import argparse
from collections import defaultdict
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "source"))
import fixture as generator
from position_builder import new_model

STAGES = ("fit", "active", "far")
SEEDS = {"fit": 64724713, "active": 64751769, "far": 64791133}
COUNTS = {"fit": 160, "active": 36, "far": 136}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def inputs(plan):
    by_cell = defaultdict(list)
    for index, row in enumerate(plan):
        n, d, t = row
        assert all(type(i) is int for i in row)
        assert 0 <= t < 48 and d >= 1 and n >= d + 4
        by_cell[n, d].append((index, t))
    by_length = defaultdict(list)
    ledger = []
    for (n, d), pairs in by_cell.items():
        bank, _ = generator.fixture(n, d)
        bank = bank.reshape(2, 3, 48, n+2, 4)
        for index, trial in pairs:
            batch = bank[:, :, trial].copy()
            by_length[n].append((index, batch))
            for q in range(2):
                for e in range(3):
                    ledger.append([n, d, trial, q, e, sha256(batch[q,e].astype("<i8").tobytes())])
    assert len(ledger) == len(set(r[-1] for r in ledger)) == 6 * len(plan)
    return by_length, ledger


def read_ledger(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


@torch.inference_mode()
def observe(model, by_length, size):
    ids = np.empty((size, 2, 3, 5), dtype=np.uint8)
    val = np.empty(ids.shape, dtype=np.float32)
    forward_rows = 0
    for n, entries in by_length.items():
        # Bound GPU memory while sending the exact chosen rows to the model.
        for start in range(0, len(entries), 12):
            group = entries[start:start+12]
            indices = [i for i, _ in group]
            x = np.stack([batch for _, batch in group]).reshape(-1, n+2, 4)
            p = model(torch.as_tensor(x, device="cuda")).float().softmax(-1).cpu().numpy().reshape(-1, 2, 3, 16)
            rank = np.argsort(-p, axis=-1, kind="stable")[...,:5]
            ids[indices] = rank
            val[indices] = np.take_along_axis(p, rank, axis=-1)
            forward_rows += len(x)
    assert forward_rows == 6 * size
    return ids, val


def serve(name, request_hash):
    private = HERE / "accounting"
    private.mkdir(exist_ok=True)
    out = HERE / "anonymous" / name
    incoming = (out / "requests.incoming").read_bytes()
    assert sha256(incoming) == request_hash
    canonical = out / "requests.json"
    if canonical.exists():
        assert canonical.read_bytes() == incoming
    else:
        canonical.write_bytes(incoming)
    plans = json.loads(incoming)
    sealed = {r["endpoint"]: r for r in json.loads((HERE / "sealed_manifest.json").read_bytes())["truth"]}
    assert set(plans) == set(sealed) and all(len(v) == COUNTS[name] for v in plans.values())
    assert all(len(set(map(tuple, v))) == len(v) for v in plans.values())
    done = out / "receipt.json"
    if done.exists():
        assert json.loads(done.read_bytes())["request_sha256"] == request_hash
        return
    stage_index = STAGES.index(name)
    for previous in STAGES[:stage_index]:
        assert (HERE / "anonymous" / previous / "receipt.json").exists()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    generator.SEED = SEEDS[name]
    checks = {}
    for uid in sorted(plans):
        response = out / f"{uid}.npz"
        ledger = private / f"{uid}-{name}.jsonl.gz"
        if response.exists():
            assert ledger.exists()
            checks[uid] = sha256(response.read_bytes())
            continue
        if ledger.exists():
            raise RuntimeError(f"Uncertain physical accounting for interrupted calls to {uid}; no replay permitted.")
        by_length, items = inputs(plans[uid])
        prev = [entry for stage in STAGES[:stage_index] for entry in read_ledger(private / f"{uid}-{stage}.jsonl.gz")]
        assert len(prev) + len(items) <= 2000
        assert len({entry[-1] for entry in prev + items}) == len(prev) + len(items)
        model = new_model(sealed[uid]).eval()
        model.load_state_dict(torch.load(HERE / "checkpoints" / f"{uid}.pt", weights_only=True)["model"])
        with gzip.open(ledger, "wt") as f:
            for entry in items:
                f.write(json.dumps(entry, separators=(",", ":")) + "\n")
        ids, val = observe(model, by_length, len(plans[uid]))
        tmp = response.with_suffix(".partial.npz")
        np.savez_compressed(tmp, ids=ids, probability=val)
        os.replace(tmp, response)
        checks[uid] = sha256(response.read_bytes())
    done.write_text(json.dumps({"request_sha256": request_hash, "stage": name, "trajectories_per_endpoint": COUNTS[name],
                                "calls_per_endpoint": 6 * COUNTS[name], "top5_sha256": checks}, indent=2))
    print(name, "complete", len(checks), 6 * COUNTS[name], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("request_sha256")
    args = ap.parse_args()
    with (HERE / "serve.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        serve(args.stage, args.request_sha256)


if __name__ == "__main__":
    main()

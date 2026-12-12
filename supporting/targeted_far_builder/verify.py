"""Verify the accounting and observable schema without consulting ground-truth topology."""
import collections
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "source"))
import fixture


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    endpts = json.loads((HERE / "anonymous/endpoint_ids.json").read_bytes())
    cumulative = {uid: set() for uid in endpts}
    stages = [("fit", 64724713, 160), ("active", 64751769, 36), ("far", 64791133, 136)]
    output = {}
    for name, seed, trials in stages:
        path = HERE / "anonymous" / name
        requests = (path / "requests.json").read_bytes()
        receipt = json.loads((path / "receipt.json").read_bytes())
        assert digest(requests) == receipt["request_sha256"]
        assert set(endpts) == set(receipt["top5_sha256"])
        plans = json.loads(requests)
        fixture.SEED = seed
        lengths = collections.Counter()
        for uid in endpts:
            selected = plans[uid]
            assert len(selected) == trials
            if name == "far":
                active_plan = json.loads((HERE / "anonymous/active/requests.json").read_bytes())[uid]
                far_distances = collections.Counter(d for _, d, _ in selected)
                active_distances = {d for _, d, _ in active_plan}
                assert len(far_distances) == 2 and far_distances[32] == 56
                assert all(d in active_distances and k == 80 for d, k in far_distances.items() if d != 32)
                counts = collections.Counter((n, d) for n, d, _ in selected)
                for (n, d), count in counts.items():
                    assert n in set(range(96, 104)) | set(range(164,172))
                    expected_count = 5 if d != 32 else (4 if n <= 103 else 3)
                    assert count == expected_count
            npz = path / f"{uid}.npz"
            assert digest(npz.read_bytes()) == receipt["top5_sha256"][uid]
            with np.load(npz) as response:
                assert set(response.files) == {"ids", "probability"}
                ids, probs = response["ids"], response["probability"]
                assert ids.shape == probs.shape == (trials, 2, 3, 5)
                assert np.isfinite(probs).all() and np.min(probs) >= 0 and np.max(probs.sum(-1)) <= 1.000001
                assert ids.max() < 16 and np.all(np.diff(np.sort(ids.astype(int), axis=-1), axis=-1) > 0)
                assert (np.diff(probs, axis=-1) <= 0).all()
            with gzip.open(HERE / "accounting" / f"{uid}-{name}.jsonl.gz", "rt") as f:
                ledger = [json.loads(line) for line in f]
            assert len(ledger) == 6 * trials == receipt["calls_per_endpoint"]
            expected = {}
            by_cell = collections.defaultdict(list)
            for n, d, t in selected:
                by_cell[n, d].append(t)
                lengths[n] += 1
            for (n, d), indices in by_cell.items():
                x, _ = fixture.fixture(n, d)
                x = x.reshape(2, 3, 48, n+2, 4)
                for t in indices:
                    for q in range(2):
                        for e in range(3):
                            expected[n,d,t,q,e] = digest(x[q,e,t].astype("<i8").tobytes())
            actual = {tuple(row[:-1]): row[-1] for row in ledger}
            assert len(actual) == len(ledger) and actual == expected
            before = len(cumulative[uid])
            cumulative[uid].update(actual.values())
            assert len(cumulative[uid]) == before + len(ledger)
        output[name] = {"endpoints": len(endpts), "calls_per_endpoint": 6 * trials,
                        "lengths": sorted(lengths), "request_sha256": digest(requests)}
    all_cost = {k: len(v) for k, v in cumulative.items()}
    assert set(all_cost.values()) == {1992} and len(endpts) == 10
    assert max(output["fit"]["lengths"] + output["active"]["lengths"]) < min(output["far"]["lengths"])
    output["total"] = sum(all_cost.values())
    output["per_endpoint"] = all_cost
    out = HERE / "verification.json"
    out.write_text(json.dumps(output, indent=2))
    print("checked", len(endpts), output["total"], "inputs", flush=True)


if __name__ == "__main__":
    main()

"""Draw a single sealed, balanced new panel for the narrow three-window question."""
import hashlib
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    rng = random.Random(85201073)
    rows = []
    for seed in (46271, 51941):
        full = {"mode": "full", "spans": None, "window": None, "phase": None}
        uneven = rng.sample(range(3, 8), 3)
        irregular = {"mode": "irregular", "spans": uneven, "window": rng.randint(4, 14),
                     "phase": rng.randrange(uneven[0])}
        regular = [{"mode": "mean", "spans": [3], "window": w, "phase": rng.randrange(3)}
                   for w in (6, 7, 8)]
        group = [full, irregular, *regular]
        rng.shuffle(group)
        for model in group:
            uid = hashlib.sha256(rng.getrandbits(128).to_bytes(16, "little")).hexdigest()[:12]
            rows.append({**model, "endpoint": uid, "selector_topk": None, "seed": seed})
    public = sorted(r["endpoint"] for r in rows)
    assert len(public) == len(set(public)) == 10
    (HERE / "anonymous/endpoint_ids.json").write_text(json.dumps(public, indent=2))
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted((HERE / "source/reference").glob("*.py"))}
    (HERE / "sealed_manifest.json").write_text(json.dumps({"truth": rows, "frozen_source_hashes": hashes}, indent=2))


if __name__ == "__main__":
    main()

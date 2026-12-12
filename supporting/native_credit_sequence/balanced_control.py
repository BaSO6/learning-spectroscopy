"""Finish the from-scratch balanced control on the identical forty-seed panel."""
import hashlib
import json
import sys

import numpy as np
from torch.nn.attention import SDPBackend, sdpa_kernel
import plain_controls
import replication


OUT = plain_controls.OUT
FULL = OUT / "balanced40"


def freeze():
    FULL.mkdir(exist_ok=True)
    spec = json.loads((replication.OUT / "frozen.json").read_text())
    spec["purpose"] = ("Supplementary matched B0 control introduced after the primary design; all remaining initializations from "
                       "the fixed 40-seed large panel, no changes to the data formula, SGD, questions or metrics.")
    spec["control"] = hashlib.sha256(plain_controls.Path(plain_controls.__file__).read_bytes()).hexdigest()
    (FULL / "protocol.json").write_text(json.dumps(spec, indent=2))
    initial = json.loads((OUT / "results.json").read_text())["balanced_only"]
    for seed, obs in initial.items():
        (FULL / f"seed{seed}.json").write_text(json.dumps(obs, separators=(",", ":")))


def run(start, end):
    spec = json.loads((FULL / "protocol.json").read_text())
    assert spec["control"] == hashlib.sha256(plain_controls.Path(plain_controls.__file__).read_bytes()).hexdigest()
    with sdpa_kernel([SDPBackend.MATH]):
        for seed in spec["seeds"][start:end]:
            model = plain_controls.train_arm(seed, spec["steps"], "B0")
            result = replication.eval_many(model, seed, spec)
            (FULL / f"seed{seed}.json").write_text(json.dumps(result, separators=(",", ":")))
            print(seed, flush=True)


def summarize():
    import verify
    spec = json.loads((FULL / "protocol.json").read_text())
    keys = [str(s) for s in spec["seeds"]]
    control = {s: json.loads((FULL / f"seed{s}.json").read_text()) for s in keys}
    others = json.loads((replication.OUT / "results.json").read_text())
    others["balanced_from_scratch"] = control
    spec["arms"]["B0"] = "balanced_from_scratch"
    (FULL / "frozen.json").write_text(json.dumps(spec, indent=2))
    (FULL / "results.json").write_text(json.dumps(others, separators=(",", ":")))
    if not (FULL / "run.py").exists():
        (FULL / "run.py").symlink_to("../../run.py")
    verify.ROOT = FULL
    verify.main()
    tables = json.loads((FULL / "summary.json").read_text())["arms"]
    rng = np.random.default_rng(20113)
    cluster = rng.integers(len(keys), size=(16000, len(keys)))
    result = {}
    for t in ("0", "64"):
        result[t] = {}
        for metric in ("one", "two", "three", "counter", "mixed", "all"):
            delta = np.array([tables["E"][t]["seeds"][s][metric]["native"] -
                              tables["B0"][t]["seeds"][s][metric]["native"] for s in keys])
            result[t][metric] = {"difference": delta.mean(), "interval": np.quantile(delta[cluster].mean(1), [.025, .975]).tolist()}
    (FULL / "paired_E_minus_B0.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze()
    elif sys.argv[1] == "run":
        run(int(sys.argv[2]), int(sys.argv[3]))
    else:
        summarize()

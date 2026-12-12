"""Complete-preparation controls without the common cross-task warm-up."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from torch.nn.attention import SDPBackend, sdpa_kernel

import replication


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "plain_controls"
r = replication.run


def freeze():
    spec = json.loads((replication.OUT / "frozen.json").read_text())
    spec["seeds"] = spec["seeds"][:6]
    spec["arms"] = {"A0": "ordinary_only", "B0": "balanced_only"}
    spec["repair_script"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    spec["criterion"] = ("A0 uses only ordinary action/skill data and ordinary action-format category naming throughout preparation. "
                         "B0 uses balanced ordinary and audit continuations throughout. Same optimizer, number of supervised tokens, "
                         "training steps, initial model seeds, actual RL and 64-step new skill as the fixed 40-seed replication. "
                         "Supplementary controls because its main A and B shared a neutral multi-task warm-up with C/D/E.")
    OUT.mkdir(exist_ok=True)
    (OUT / "frozen.json").write_text(json.dumps(spec, indent=2))


def train_arm(seed, steps, arm):
    original_batch, original_rows = r.b.batch, r.b.rows
    target = r.b.CONFIGS["A_task" if arm == "A0" else "B_balanced"]

    def adjusted_batch(batch_seed, unused, count, *args):
        return original_batch(batch_seed, target, count, *args)

    def adjusted_rows(mode, ids):
        if arm == "A0" and mode == r.b.AUDIT:
            mode = r.b.TASK
        return original_rows(mode, ids)

    with patch.object(r.b, "batch", adjusted_batch), patch.object(r.b, "rows", adjusted_rows):
        return r.train(seed, "A_task", steps)


def measure():
    spec = json.loads((OUT / "frozen.json").read_text())
    assert spec["repair_script"] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result = {name: {} for name in spec["arms"].values()}
    with sdpa_kernel([SDPBackend.MATH]):
        for seed in spec["seeds"]:
            for arm, name in spec["arms"].items():
                model = train_arm(seed, spec["steps"], arm)
                result[name][seed] = replication.eval_many(model, seed, spec)
            print(seed, flush=True)
    (OUT / "results.json").write_text(json.dumps(result, separators=(",", ":")))


def score():
    spec = json.loads((OUT / "frozen.json").read_text())
    result = json.loads((OUT / "results.json").read_text())
    import verify
    verify.ROOT = OUT
    if not (OUT / "run.py").exists():
        (OUT / "run.py").symlink_to("../run.py")
    # Re-use the identical token-only scorer with the full matched comparison group.
    from_rep = json.loads((replication.OUT / "frozen.json").read_text())
    from_rep["seeds"] = spec["seeds"]
    from_rep["arms"].update(spec["arms"])
    for seed in spec["seeds"]:
        other = json.loads((replication.OUT / f"seed{seed}.json").read_text())
        for name, records in other.items():
            result.setdefault(name, {})[seed] = records
    compared = OUT / "matched"
    compared.mkdir(exist_ok=True)
    (compared / "frozen.json").write_text(json.dumps(from_rep, indent=2))
    (compared / "results.json").write_text(json.dumps(result, separators=(",", ":")))
    if not (compared / "run.py").exists():
        (compared / "run.py").symlink_to("../../run.py")
    verify.ROOT = compared
    verify.main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["freeze", "measure", "score"])
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "measure":
        measure()
    else:
        score()

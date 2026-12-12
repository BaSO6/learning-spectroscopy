"""Measure the centered Walsh transfer of the original Fish A/B/C models on CPU."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch


def gradients(values, basis, params):
    rows = []
    for k in range(basis.shape[1]):
        mean = (values * basis[:, k]).mean()
        grad = torch.autograd.grad(mean, params, retain_graph=k + 1 < basis.shape[1])
        rows.append(torch.cat([p.flatten() for p in grad]))
    return torch.stack(rows)


def train_and_measure(ref, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    pre, *_ = ref.build_trajectory_batch(list(range(24)), rng)
    prep, prep_queries, *_ = ref.build_trajectory_batch(list(range(8)), rng)
    roll, _, attrs, _ = ref.build_trajectory_batch(list(range(8, 16)), rng)
    _, queries, test_attrs, _ = ref.build_trajectory_batch(list(range(16, 24)), rng)
    base = ref.pretrain_base_model(ref.Fish4LoopModel(), pre)
    records = {}
    for regime in ("A_plain_unprepared", "B_balanced_only", "C_coupled_neutral_prep"):
        model = ref.prepare_regime(base, regime, prep, prep_queries).double().eval()
        params = list(model.parameters())
        logits = model(roll[:, :-1])[:, -1]
        scores = logits.log_softmax(-1)[:, ref.TASK_END]
        query_logits = model(queries)[:, -1]
        verdict = query_logits[:, ref.TOK_GOOD] - query_logits[:, ref.TOK_BAD]
        train_basis = torch.from_numpy(ref.walsh_basis(attrs)[:, 1:])
        test_basis = torch.from_numpy(ref.walsh_basis(test_attrs))
        writes = gradients(scores, train_basis, params)
        reads = gradients(verdict, test_basis, params)
        transfer = reads @ writes.T
        # Held-out query intercept is retained in row 0, excluded from the 7x7 matrix.
        matrix = transfer[1:]
        signal = matrix.diag()
        leakage = (transfer.square().sum(0) - signal.square()).clamp_min(0).sqrt()
        records[regime] = {
            "semantic_transfer": transfer.tolist(),
            "diagonal": signal.tolist(),
            "off_target_norm_including_intercept": leakage.tolist(),
            "zero_centered_raw_logit_rms": verdict.detach().square().mean().sqrt().item(),
        }
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(2000, 2008)))
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("results.json"))
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("fish_reference", args.reference)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    ref.DEVICE = torch.device("cpu")
    torch.set_num_threads(2)
    result = {
        "source_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        "protocol": "Original FP32 preparations, then FP64 mean-score and mean-Walsh derivatives; evaluation problems excluded from RL but their IDs present in base pretraining.",
        "columns": ["out", "process", "concise", "out:process", "out:concise", "process:concise", "out:process:concise"],
        "rows": "intercept then same order as columns",
        "seeds": {},
    }
    for seed in args.seeds:
        result["seeds"][str(seed)] = train_and_measure(ref, seed)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"seed {seed} complete", flush=True)


if __name__ == "__main__":
    main()

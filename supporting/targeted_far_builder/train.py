"""Train previously committed checkpoints, without evaluating any probe inputs."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "source"))
from position_builder import new_model
from reference.cases import training


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    seed = parser.parse_args().seed
    sealed = json.loads((HERE / "sealed_manifest.json").read_bytes())
    for name, digest in sealed["frozen_source_hashes"].items():
        assert hashlib.sha256((HERE / "source/reference" / name).read_bytes()).hexdigest() == digest
    runs = [r for r in sealed["truth"] if r["seed"] == seed]
    assert len(runs) == 5
    folder = HERE / "checkpoints"
    folder.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(seed + 11500)
    batches = [tuple(torch.as_tensor(a, device="cuda") for a in training(rng, 80))
               for _ in range(640)]
    for row in runs:
        endpoint = row["endpoint"]
        path = folder / f"{endpoint}.pt"
        if path.exists():
            continue
        started = time.monotonic()
        torch.manual_seed(seed)
        model = new_model(row)
        opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.005, fused=True)
        history = []
        losses = []
        accuracies = []
        for i, (x, y) in enumerate(batches):
            opt.param_groups[0]["lr"] = .0015 * min(1., (i + 1) / 20) * (.25 + .75 * (1 + np.cos(np.pi * i / 640)) * .5)
            opt.zero_grad(set_to_none=True)
            pred = model(x)
            loss = F.cross_entropy(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            losses.append(loss.detach())
            accuracies.append((pred.detach().argmax(-1) == y).float().mean())
            if (i + 1) % 80 == 0:
                history.append([i + 1, float(torch.stack(losses).mean()), float(torch.stack(accuracies).mean())])
                losses, accuracies = [], []
        tmp = path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "history": history}, tmp)
        os.replace(tmp, path)
        print(endpoint, len(batches), round(time.monotonic() - started, 2), flush=True)


if __name__ == "__main__":
    main()

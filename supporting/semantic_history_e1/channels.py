"""Compare ordinary numeric outputs and semantic answers on unseen initializations and episodes."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.func import functional_call
from torch.nn import functional as F

import core
import run
import score


ROOT = Path(__file__).resolve().parent
INITIALIZATIONS = (401, 409, 419, 431, 443)
DEVELOPMENT = tuple(range(350000, 350032))
PROBE_SEED = 537001
RIDGE = 0.01  # mean binary log loss + RIDGE * ||w||^2 / 2, intercept unpenalized
CHANNELS = {"normal": slice(0, 32), "audit": slice(32, 34), "combined": slice(0, 34)}
SOURCES = ("core.py", "run.py", "score.py", "channels.py")
CHECKPOINTS = {i: f"checkpoint-{i}.pt" for i in INITIALIZATIONS}
FIT_FILE = "channels-fit.json"


def digest(name):
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()


def save(name, value):
    target = ROOT / name
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(target)


def extract(init, episode_ids, null=False):
    saved = torch.load(ROOT / CHECKPOINTS[init], map_location="cpu", weights_only=True)
    if saved["init"] != init:
        raise ValueError(f"Unexpected model initialization in {CHECKPOINTS[init]}")
    model = core.make_model(init)
    probes = core.episode(PROBE_SEED)["eval_x"][:32]
    rows = []
    for episode_id in episode_ids:
        data = core.episode(episode_id)
        for condition in (0, 1):
            end = run.deploy(model, saved["base"], saved["offsets"]["prospective"],
                             data, "prospective", condition, null=null)
            with torch.no_grad():
                logits, _ = functional_call(model, end, (), {"numeric": probes})
                # Positions 2 and 3 are the numeric classes; probes have no supplied answers.
                normal = logits[:, 3] - logits[:, 2]
                answers = run.answer_scores(model, end)
                audit = answers[:, 1] - answers[:, 0]
                rows.append(torch.cat((normal, audit)).double())
    return torch.stack(rows)


def train_decoder(x, y):
    mu = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(1e-8)
    design = (x - mu) / scale
    w = torch.zeros(x.shape[1], dtype=x.dtype, requires_grad=True)
    b = torch.zeros((), dtype=x.dtype, requires_grad=True)
    optimizer = torch.optim.LBFGS([w, b], max_iter=150, tolerance_grad=1e-10,
                                  tolerance_change=1e-12, line_search_fn="strong_wolfe")

    def loss_and_grad():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(design @ w + b, y) + 0.5 * RIDGE * w.square().sum()
        loss.backward()
        return loss

    optimizer.step(loss_and_grad)
    return dict(mu=mu.tolist(), scale=scale.tolist(), w=w.detach().tolist(), b=b.item())


def fit():
    files = {name: digest(name) for name in (*SOURCES, *CHECKPOINTS.values())}
    dev = {init: extract(init, DEVELOPMENT) for init in INITIALIZATIONS}
    decoders = {}
    for held in INITIALIZATIONS:
        x = torch.cat([dev[i] for i in INITIALIZATIONS if i != held])
        y = torch.arange(len(x)).remainder(2).double()
        decoders[held] = {name: train_decoder(x[:, cols], y) for name, cols in CHANNELS.items()}
    save(FIT_FILE, dict(files=files, fits=decoders, development_episodes=DEVELOPMENT,
                        initializations=INITIALIZATIONS, numeric_probe_seed=PROBE_SEED,
                        numeric_probe_rows=32, ridge=RIDGE))


def predict(x, decoder):
    mu, scale, w = (torch.tensor(decoder[k], dtype=x.dtype) for k in ("mu", "scale", "w"))
    return (x - mu) / scale @ w + decoder["b"]


def evaluate():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    files = manifest["files"]
    required = {*SOURCES, *CHECKPOINTS.values(), FIT_FILE}
    if not required.issubset(files) or set(manifest["checkpoints"]) != set(CHECKPOINTS.values()):
        raise ValueError("Manifest must seal the five checkpoints, reader, decoder and dependencies")
    for name, sha in files.items():
        if digest(name) != sha:
            raise ValueError(f"Manifest hash mismatch: {name}")
    frozen = json.loads((ROOT / FIT_FILE).read_text())
    if frozen["files"] != {name: files[name] for name in required - {FIT_FILE}}:
        raise ValueError("Frozen decoder inputs do not match the manifest")
    episodes = manifest["evaluation_seeds"]
    if not episodes or len(set(episodes)) != len(episodes) or set(episodes) & {*DEVELOPMENT, PROBE_SEED}:
        raise ValueError("Evaluation episodes must be distinct from development and numeric probes")
    groups = {}
    # All labels below are used for scoring only. Fits and feature order are fixed.
    for label, null in (("real", False), ("null", True)):
        matrix, predictions = [], []
        names = [f"{name}_{m}" for name in CHANNELS for m in ("nll", "acc")]
        names += ["combined_nll_improvement", "combined_accuracy_gain"]
        for init in INITIALIZATIONS:
            x = extract(init, episodes, null)
            y = torch.arange(len(x)).remainder(2).double()
            blocks = {}
            for name, cols in CHANNELS.items():
                z = predict(x[:, cols], frozen["fits"][str(init)][name])
                loss = F.binary_cross_entropy_with_logits(z, y, reduction="none")
                correct = (z.gt(0).long() == y.long()).double()
                blocks[name] = torch.stack((loss, correct), dim=1).reshape(len(episodes), 2, 2).mean(1)
                probs = z.sigmoid().reshape(-1, 2).tolist()
                predictions.extend(dict(init=init, episode=e, channel=name, p_coupled=p)
                                   for e, p in zip(episodes, probs))
            delta = blocks["combined"] - blocks["normal"]
            delta[:, 0] *= -1
            matrix.extend(torch.cat([*blocks.values(), delta], dim=1).tolist())
        groups[label] = score.describe(matrix, len(INITIALIZATIONS), len(episodes), names)
        groups[label]["predictions"] = predictions
    save("channels.json", dict(fit_sha256=files[FIT_FILE], manifest_sha256=digest("manifest.json"),
                               initializations=INITIALIZATIONS, evaluation_episodes=episodes,
                               endpoints_per_control=2 * len(episodes) * len(INITIALIZATIONS),
                               interval="Paired crossed initialization/episode bootstrap on fixed predictions",
                               probability_order=["independent endpoint", "coupled endpoint"],
                               groups=groups))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit", "evaluate"))
    if parser.parse_args().command == "fit":
        fit()
    else:
        evaluate()

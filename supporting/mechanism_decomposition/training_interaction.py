"""Cross a query-time cache intervention with the archived 2 x 2 training experiment."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent / "training_lab"
sys.path.insert(0, str(TRAIN))
from prepare import features, softmax


def fixtures():
    import experiment as ex
    rng = np.random.default_rng(716482)
    cases, panels, answers = [], [], []
    for distance in (1, 5, 10):
        left = ex.WRITES - distance - 2
        for trial in range(16):
            a, b, c, e = rng.permutation(ex.NREG)
            regs = rng.choice([c, e], size=ex.WRITES)
            regs[rng.choice(left, size=2, replace=False)] = [a, b]
            regs[left:left + 2] = [a, b]
            vals = rng.integers(ex.NVAL, size=ex.WRITES)
            shift = rng.integers(1, ex.NVAL, size=2)
            pair, gold = [], []
            for query in (a, b):
                versions, labels = [], []
                for edit in (None, 0, 1):
                    changed = vals.copy()
                    if edit is not None:
                        pos = left + edit
                        changed[pos] = (vals[pos] + shift[edit]) % ex.NVAL
                    x = ex.array(1)
                    x[0, :ex.WRITES] = 8 + regs * ex.NVAL + changed
                    x[0, -5], x[0, -1] = 40 + query, ex.READ
                    versions.append(ex.conditioned(x, True)[0])
                    labels.append(changed[left + int(query == b)])
                pair.append(versions)
                gold.append(labels)
            cases.append(pair)
            panels.append((ex.WRITES, distance, trial))
            answers.append(gold)
    return np.asarray(cases), np.asarray(panels), np.asarray(answers)


def transformed(net, ids):
    import torch
    import experiment as ex
    import torch.nn.functional as F
    block = net.shared
    x = net.words(ids) + net.pos
    prefix_x, query_x = x[:, :-1], x[:, -1:]
    h = torch.zeros_like(prefix_x)
    rounds = []
    def project(h):
        return block.qkv(block.n1(h)).reshape(*h.shape[:2], 3, ex.HEADS, -1).permute(2, 0, 3, 1, 4)
    def update(h, read):
        h = h + block.out(read.transpose(1, 2).reshape_as(h))
        return h + block.ff(block.n2(h))
    for _ in range(ex.ROUNDS):
        h = h + 0.5 * prefix_x
        q, k, v = project(h)
        rounds.append((k, v))
        h = update(h, F.scaled_dot_product_attention(q, k, v, is_causal=True))
    mean = [torch.stack(values).mean(0)[:, :, :ex.WRITES] for values in zip(*rounds)]
    def ledger(cache, across, average, group):
        writes = average if across else cache[:, :, :ex.WRITES]
        if group:
            old = writes[:, :, :12].unflatten(2, (4, 3)).mean(3)
            writes = torch.cat((old, writes[:, :, 12:]), dim=2)
        return torch.cat((writes, cache[:, :, ex.WRITES:]), dim=2)
    logits = []
    for group, across in ((False, False), (False, True), (True, False), (True, True)):
        h = torch.zeros_like(query_x)
        for k, v in rounds:
            h = h + 0.5 * query_x
            q, self_k, self_v = project(h)
            keys = torch.cat((ledger(k, across, mean[0], group), self_k), dim=2)
            values = torch.cat((ledger(v, across, mean[1], group), self_v), dim=2)
            h = update(h, F.scaled_dot_product_attention(q, keys, values))
        logits.append(net.read(net.n(h[:, -1])))
    return torch.stack(logits)


def measure():
    import torch
    import experiment as ex
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = HERE / "training_arrays"
    out.mkdir(exist_ok=True)
    inputs, panel, gold = fixtures()
    data = torch.as_tensor(inputs.reshape(-1, inputs.shape[-1]), device="cuda")
    with torch.inference_mode():
        for path in sorted((TRAIN / "runs").glob("*.pt")):
            archive = torch.load(path, map_location="cpu", weights_only=True)
            net = ex.Loop().cuda().eval()
            net.load_state_dict(archive["checkpoints"][480])
            z = torch.cat([transformed(net, chunk) for chunk in data.split(96)], dim=1)
            check = (net(data[:6]) - z[0, :6]).abs().max().item()
            assert check < 1e-4, (path.stem, check)
            np.savez_compressed(out / (path.stem + ".npz"), logits=z.cpu().numpy().reshape(4, 48, 2, 3, 80),
                                panel=panel, gold=gold, native_error=check,
                                weight_hash=hashlib.sha256(path.read_bytes()).hexdigest())
            print(path.stem, check, flush=True)


def summarize():
    rows = []
    for p in sorted((HERE / "training_arrays").glob("*.npz")):
        seed, recipe, horizon = p.stem.split("_")
        with np.load(p) as f:
            prob = softmax(f["logits"].astype(float))
            assert prob.shape == (4, 48, 2, 3, 80) and np.isfinite(prob).all()
            grid = np.stack([features(x, f["panel"])[0] for x in prob])
            gamma = grid[3] - grid[2] - grid[1] + grid[0]
            gold = np.broadcast_to(f["gold"][None, ..., None], prob.shape[:-1] + (1,))
            rows.append(dict(seed=int(seed), recipe=recipe, horizon=horizon,
                             gamma_abs=np.abs(gamma).mean(1).tolist(), gamma_signed=gamma.mean(1).tolist(),
                             correct=np.take_along_axis(prob, gold, -1).mean((1, 2, 3, 4)).tolist(),
                             native_error=float(f["native_error"]), weight_hash=str(f["weight_hash"])))
    assert len({(r["seed"],r["recipe"],r["horizon"]) for r in rows}) == 20
    seeds = sorted({r["seed"] for r in rows})
    cells = {(r["seed"], r["recipe"], r["horizon"]):r for r in rows}
    by_seed = {}
    for seed in seeds:
        vals = {(recipe,h):cells[seed,recipe,h]["gamma_abs"][0][0]
                for recipe in ("plain","tail") for h in ("k2","k4")}
        by_seed[seed] = dict(tail_minus_plain=[vals["tail",h]-vals["plain",h] for h in ("k2","k4")],
                             k2_minus_k4=[vals[recipe,"k2"]-vals[recipe,"k4"] for recipe in ("plain","tail")])
    result = dict(modes=["00","01","10","11"], channels=["top5","top1p","full"], metrics=["self","cross"],
                  calls_per_weight=1158, calls=20*1158, by_seed=by_seed, results=rows)
    (HERE/"training_interaction.json").write_text(json.dumps(result,indent=2))
    return result


if __name__ == "__main__":
    if "--measure" in sys.argv:
        measure()
    summarize()

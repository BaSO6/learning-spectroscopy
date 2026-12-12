"""Small prospective corpus selection pilot. CPU only. Python pilot.py [--fish PATH]."""
import argparse
import copy
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path

import torch
import torch.nn.functional as F

SOURCE = Path.home() / "Documents/loop transformer/byproduct_rl_fitting/scripts/exp_byproduct_gpu0_fish.py"
HERE = Path(__file__).resolve().parent
BITS = torch.tensor(list(itertools.product((-1, 1), repeat=3)))
SUBSETS = [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]
H = torch.stack([BITS[:, subset].prod(1) for subset in SUBSETS], 1).float()
DEV = [401, 409, 419]
TEST = [503, 509, 521, 523, 541]
C = 1.0
ETA = 0.02
STEPS = 20
HIGH, LOW = 52, 53


def render(problem, style):
    bit_tokens = 32 + torch.arange(3) * 2 + ((BITS + 1) // 2)
    common = torch.cat([torch.full((8, 1), problem), torch.full((8, 1), 48),
                        bit_tokens, torch.full((8, 1), style)], dim=1)
    audit = torch.cat([common, torch.tensor([[50, 51]]).repeat(8, 1)], dim=1)
    target = (BITS[:, 0] > 0).long() + 46
    return common, audit, target


def make_base(fish, seed):
    torch.manual_seed(seed)
    m = fish.Fish4LoopModel(d_model=16, n_heads=2, n_loops=4)
    opt = torch.optim.AdamW(m.parameters(), lr=0.004, weight_decay=0.0)
    for step in range(40):
        x, a, y = render(1 + step % 4, 38 + step % 2)
        routine_task = F.cross_entropy(m(x)[:, -1], y)
        audit = m(a)[:, -1].log_softmax(-1)
        loss = routine_task - 0.25 * (audit[:, HIGH] + audit[:, LOW]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m.eval()


def prepare(base, counts):
    m = copy.deepcopy(base)
    opt = torch.optim.SGD(m.parameters(), lr=0.04)
    idx = torch.arange(8).repeat_interleave(counts)
    for step in range(STEPS):
        x, a, y = render(1 + step % 4, 38 + step % 2)
        normal_nll = F.cross_entropy(m(x[idx])[:, -1], y[idx])
        logp = m(a[idx])[:, -1].log_softmax(-1)
        # Explicit duplicate questions with each next-token completion equally frequent.
        audit_nll = -0.5 * (logp[:, HIGH] + logp[:, LOW]).mean()
        loss = (normal_nll + 2 * audit_nll) / 3
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m.eval()


def functions(model, write, read):
    x, _, y = render(*write)
    _, a, _ = render(*read)
    rollout = model(x)[:, -1].log_softmax(-1).gather(1, y[:, None]).flatten()
    answer = model(a)[:, -1]
    return rollout, answer[:, HIGH] - answer[:, LOW]


def jac(rows, params):
    vectors = []
    for i, r in enumerate(rows):
        gs = torch.autograd.grad(r, params, retain_graph=i < len(rows) - 1)
        vectors.append(torch.cat([g.flatten() for g in gs]))
    return torch.stack(vectors)


def transfer(model, write, read):
    roll, audit = functions(model, write, read)
    params = tuple(model.parameters())
    G = jac(roll, params)
    J = jac(audit, params)
    # Batch MEAN policy step; audit Walsh transform is also a mean.
    T = H.T @ (J @ G.T) @ H / 64
    return T, G, audit.detach()


def objective(T):
    return float((T - C * torch.eye(7)).square().sum())


def judges():
    for j in range(7):
        for sign in (-1, 1):
            yield f"axis{j}:{sign}", torch.eye(7)[j] * sign
    for sign in (-1, 1):
        yield f"composite:{sign}", torch.tensor([0.7, -0.1, 0.0, 0., 0., 0., sign * 0.9])


def evaluate(base):
    write, read = (12, 40), (15, 41)
    T, G, f0 = transfer(base, write, read)
    records = []
    for name, beta in judges():
        model = copy.deepcopy(base)
        credit = H @ beta
        step = ETA * (G.T @ credit) / 8
        with torch.no_grad():
            offset = 0
            for p in model.parameters():
                p.add_(step[offset:offset + p.numel()].reshape_as(p))
                offset += p.numel()
            _, f = functions(model, write, read)
            x, _, y = render(*read)
            pred = model(x)[:, -1].argmax(-1)
            empirical = H.T @ ((f - f0) / ETA) / 8
            theory = T @ beta
            records.append(dict(name=name, beta=beta.tolist(), native_logit=f.tolist(),
                                native_acc=float(((f > 0) == (credit > 0)).float().mean()),
                                native_nll=float(F.softplus(-f * credit.sign()).mean()),
                                ordinary_full_vocab_acc=float((pred == y).float().mean()),
                                delta_walsh=empirical.tolist(), theory=theory.tolist(),
                                slope=float(torch.dot(empirical, beta) / beta.square().sum()),
                                delta_rmse_vs_target=float(((f - f0) / ETA - credit).square().mean().sqrt())))
    return dict(T=T.tolist(), objective=objective(T), f0=f0.tolist(), records=records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fish", type=Path, default=SOURCE)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("fish_native", args.fish)
    fish = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fish)
    torch.set_num_threads(1)
    uniform = torch.full((8,), 2)
    rules = {"uniform": uniform}
    for k, S in enumerate(SUBSETS):
        for sign in (-1, 1):
            rules[f"w{''.join(str(i+1) for i in S)}_{sign}"] = 2 + sign * H[:, k].long()
    scores = {key: [] for key in rules}
    for seed in DEV:
        base = make_base(fish, seed)
        for key, counts in rules.items():
            T, _, _ = transfer(prepare(base, counts), (6, 38), (7, 39))
            scores[key].append(objective(T))
        print("development seed", seed, flush=True)
    winner = min(scores, key=lambda key: sum(scores[key]))
    rows = {}
    for seed in TEST:
        base = make_base(fish, seed)
        rows[seed] = {key: evaluate(model) for key, model in (
            ("plain", base), ("uniform", prepare(base, uniform)), ("selected", prepare(base, rules[winner])))}
        print("test seed", seed, flush=True)
    output = dict(development_seeds=DEV, test_seeds=TEST, selected=winner, selected_counts=rules[winner].tolist(),
                  dev_objectives=scores, C=C, eta=ETA, sft_steps=STEPS,
                  model_source_sha256=hashlib.sha256(args.fish.read_bytes()).hexdigest(),
                  write_test=[12,40], audit_test=[15,41], walsh_subsets=SUBSETS, test=rows)
    (HERE / "results.json").write_text(json.dumps(output, indent=1))
    for arm in ("plain", "uniform", "selected"):
        group = [v[arm] for v in rows.values()]
        records = [r for v in group for r in v['records']]
        print(arm, 'T error squared', sum(v['objective'] for v in group)/len(group))
        for typ in ("axis0", "axis3", "axis6", "composite"):
            rs = [r for r in records if r['name'].startswith(typ)]
            print(typ, {key:round(sum(r[key] for r in rs)/len(rs), 6)
                        for key in ("slope","native_acc","native_nll","ordinary_full_vocab_acc")})
    print("selected", winner, rules[winner].tolist())


if __name__ == "__main__":
    main()

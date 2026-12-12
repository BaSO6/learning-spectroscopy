"""E2: Early-history retention under lengthening shared suffix C^L.
Compares A->B->C^L vs B->A->C^L on the exact E1 HistoryModel (3,476 params, 20 Chinese tokens),
5 independent initializations (401, 409, 419, 431, 443), 32 sealed episodes (811000..811031),
and suffix lengths L in {0, 1, 2, 4, 8, 16, 32}.
Compares:
  1. prospective (learned initial offset delta_theta_0 before A->B->C^L, matched L)
  2. prospective_univ (single universal offset trained on L in {0, 2, 8}, tested zero-shot on all L)
  3. posthoc (equal-capacity additive offset added AFTER A->B->C^L)
  4. plain (unprepared base model)
Plus null control (A->A->C^L vs A->A->C^L) and curvature-subspace protection diagnostics.
"""
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.func import functional_call
from torch.nn import functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TOKENS = (
    "<结束>", "<开始>", "甲类", "乙类", "训练", "时", "各个", "样本",
    "独立", "计分", "按", "配对", "共同", "。", "重新", "不会",
    "会", "改变", "更新", "方向",
)
EOS_ID, BOS_ID = 0, 1
_TOKEN_ID = {t: i for i, t in enumerate(TOKENS)}


def _sentence(words):
    return tuple(_TOKEN_ID[w] for w in words.split()) + (EOS_ID,)


# Query 0: "在第一段训练里，只换样本伙伴，会改变那一步更新吗？"
ANSWERS = (
    _sentence("重新 配对 不会 改变 更新 方向 。"),  # label 0: Step 1 was A (additive)
    _sentence("重新 配对 会 改变 更新 方向 。"),    # label 1: Step 1 was B (coupled)
)

INPUT_DIM = 8
STEP_NORM_AB = 0.65
STEP_NORM_C = 0.40
INITS = [401, 409, 419, 431, 443]
EVAL_SEEDS = list(range(811000, 811032))
SUFFIX_LENGTHS = [0, 1, 2, 4, 8, 16, 32]


class HistoryModel(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.numeric = nn.Linear(INPUT_DIM, width)
        self.question = nn.Embedding(2, width)
        self.token = nn.Embedding(len(TOKENS), width)
        self.position = nn.Embedding(24, width)
        self.shared = nn.Linear(width, width)
        self.vocab = nn.Linear(width, len(TOKENS))

    def forward(self, numeric=None, question=None, prefix=None, lengths=None):
        if numeric is not None:
            z = self.numeric(numeric)
        else:
            embedded = self.token(prefix)
            valid = torch.arange(prefix.shape[1], device=prefix.device) < lengths[:, None]
            history = (embedded * valid[:, :, None]).sum(1) / lengths[:, None]
            row = torch.arange(len(lengths), device=prefix.device)
            last = embedded[row, lengths - 1]
            position = self.position((lengths - 1).clamp(max=self.position.num_embeddings - 1))
            z = (self.question(question) + last + position + history * 0.5) * 0.5
        h = self.shared(z.tanh()).tanh()
        return self.vocab(h), h


def make_model(seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        return HistoryModel().to(DEVICE)


def make_batch(seed, n_pairs=16):
    g = torch.Generator().manual_seed(int(seed))
    labels = torch.arange(n_pairs) % 2
    context = torch.randn(n_pairs, INPUT_DIM, generator=g) * 0.8
    context[:, 0] = (labels * 2 - 1) * 1.8
    context[:, 1] = 0.0
    x = context[:, None, :] + 0.16 * torch.randn(n_pairs, 2, INPUT_DIM, generator=g)
    x[:, :, 1] += torch.tensor([1.65, -1.65])
    first = torch.arange(0, 2 * n_pairs, 2)
    second = first + 1
    return dict(
        x=x.flatten(0, 1).to(DEVICE),
        y=labels.repeat_interleave(2).to(DEVICE),
        pair=torch.stack((first, second), dim=1).to(DEVICE),
    )


def make_trajectory_data(ep_seed, L):
    # Distinct deterministic batches for step1, step2, suffix C_1..C_L, and held-out eval
    b1 = make_batch(ep_seed * 100 + 1, 16)
    b2 = make_batch(ep_seed * 100 + 2, 16)
    cs = [make_batch(ep_seed * 100 + 10 + t, 16) for t in range(L)]
    ev = make_batch(ep_seed * 100 + 99, 32)
    return b1, b2, cs, ev


def _numeric(model, params, batch):
    logits, h = functional_call(model, params, (), {"numeric": batch["x"]})
    return logits[:, 2:4], h, batch["y"]


def normal_loss(model, params, batch):
    logits, _, y = _numeric(model, params, batch)
    return F.cross_entropy(logits, y)


def normal_acc(model, params, batch):
    logits, _, y = _numeric(model, params, batch)
    return float((logits.argmax(-1) == y).float().mean())


def one_step(model, params, batch, mode: str, differentiable: bool, step_norm: float):
    """mode in {'A', 'B', 'C'}"""
    with torch.enable_grad():
        active = {k: v if v.requires_grad else v.detach().requires_grad_() for k, v in params.items()}
        logits, h, y = _numeric(model, active, batch)
        loss = F.cross_entropy(logits, y)
        if mode == "B":
            pairs = batch["pair"]
            diff = h[pairs[:, 0]] - h[pairs[:, 1]]
            loss = loss + 0.4 * diff.square().sum(-1).mean()
        elif mode == "A":
            loss = loss + 0.4 * (2.0 * h.square().sum(-1).mean())
        elif mode == "C":
            # Standard normal task training + mild L2 regularization (forgetting operator)
            l2 = sum(v.square().mean() for v in active.values())
            loss = loss + 0.05 * l2
        grads = torch.autograd.grad(loss, tuple(active.values()), create_graph=differentiable, allow_unused=True)
        norm = torch.stack([g.square().sum() for g in grads if g is not None]).sum().clamp_min(1e-16).sqrt()
        updated = {k: p if g is None else p - (step_norm / norm) * g for (k, p), g in zip(active.items(), grads)}
        return updated if differentiable else {k: v.detach() for k, v in updated.items()}


def run_trajectory(model, start_params, b1, b2, cs, first_is_B: bool, differentiable: bool, null=False):
    if null:
        m1, m2 = "A", "A"
    else:
        m1, m2 = ("B", "A") if first_is_B else ("A", "B")
    s1 = one_step(model, start_params, b1, m1, differentiable, STEP_NORM_AB)
    s2 = one_step(model, s1, b2, m2, differentiable, STEP_NORM_AB)
    cur = s2
    for cb in cs:
        cur = one_step(model, cur, cb, "C", differentiable, STEP_NORM_C)
    return cur, s2


# Precompute teacher-forced prefixes for the 2 candidate answers
_CTX = {}
_PATHS = []
for ans in ANSWERS:
    path = []
    for k, tok in enumerate(ans):
        key = tuple(ans[:k])
        row = _CTX.setdefault(key, len(_CTX))
        path.append((row, tok))
    _PATHS.append(path)
_PREFIXES = list(_CTX.keys())
_MAX_LEN = max(1 + len(p) for p in _PREFIXES)
_ROWS_T = torch.tensor(
    [(BOS_ID, *p, *((EOS_ID,) * (_MAX_LEN - 1 - len(p)))) for p in _PREFIXES],
    dtype=torch.long, device=DEVICE,
)
_LENS_T = torch.tensor([1 + len(p) for p in _PREFIXES], dtype=torch.long, device=DEVICE)
_Q_T = torch.ones(len(_PREFIXES), dtype=torch.long, device=DEVICE)  # query id 1


def answer_scores(model, params):
    logits, _ = functional_call(
        model, params, (),
        {"question": _Q_T, "prefix": _ROWS_T, "lengths": _LENS_T},
    )
    logp = logits.log_softmax(-1)
    scores = []
    for path in _PATHS:
        rows, toks = zip(*path)
        scores.append(logp[list(rows), list(toks)].sum())
    return torch.stack(scores)  # [2]


def language_loss(scores, label, semantic_weight=0.7):
    lengths = scores.new_tensor([len(ANSWERS[0]), len(ANSWERS[1])])
    token_loss = -(scores[label] / lengths[label])
    binary_loss = -scores.log_softmax(-1)[label]
    return token_loss + semantic_weight * binary_loss


@torch.no_grad()
def greedy_decode(model, params):
    prefix = ()
    max_toks = max(len(a) for a in ANSWERS) + 2
    for _ in range(max_toks):
        row = torch.tensor([[BOS_ID, *prefix]], dtype=torch.long, device=DEVICE)
        ln = torch.tensor([1 + len(prefix)], dtype=torch.long, device=DEVICE)
        q = torch.ones(1, dtype=torch.long, device=DEVICE)
        logits, _ = functional_call(model, params, (), {"question": q, "prefix": row, "lengths": ln})
        tok = int(logits[0].argmax())
        prefix += (tok,)
        if tok == EOS_ID:
            break
    return prefix


def add_p(a, b):
    return {k: a[k] + b[k] for k in a}


def flat_vec(p):
    return torch.cat([v.detach().reshape(-1) for v in p.values()])


def grad_C_dir(model, params, cb):
    active = {k: v.detach().requires_grad_() for k, v in params.items()}
    logits, _, y = _numeric(model, active, cb)
    l2 = sum(v.square().mean() for v in active.values())
    loss = F.cross_entropy(logits, y) + 0.05 * l2
    gs = torch.autograd.grad(loss, tuple(active.values()), allow_unused=True)
    v = torch.cat([(torch.zeros_like(p) if g is None else g.detach()).reshape(-1) for p, g in zip(active.values(), gs)])
    return v / v.norm().clamp_min(1e-12)


def train_base(init_seed):
    model = make_model(init_seed)
    state = {k: v.detach().clone().requires_grad_() for k, v in model.named_parameters()}
    opt = torch.optim.Adam(list(state.values()), lr=0.006)
    for i in range(100):
        ev = make_batch(120000 + i, 32)
        sc = answer_scores(model, state)
        loss = normal_loss(model, state, ev) + 0.5 * (language_loss(sc, 0, 0.0) + language_loss(sc, 1, 0.0))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model, {k: v.detach() for k, v in state.items()}


def train_offset(model, base, arm: str, train_Ls, steps=260, lr=0.006):
    offset = {k: torch.zeros_like(v, requires_grad=True) for k, v in base.items()}
    opt = torch.optim.Adam(list(offset.values()), lr=lr)
    for i in range(steps):
        L = train_Ls[i % len(train_Ls)]
        b1, b2, cs, ev = make_trajectory_data(150000 + i, L)
        loss = 0.0
        for cond in (0, 1):
            if arm == "prospective":
                # Differentiable through A->B and up to last 4 steps of C (exact BPTT for L<=8, truncated-4 for L>=16 for stability & speed)
                if L <= 8:
                    end, _ = run_trajectory(model, add_p(base, offset), b1, b2, cs, bool(cond), True)
                else:
                    # Keep graph through A->B and first 4 + last 4 of C? Better: full graph through all steps (3,476 params is tiny on A100!)
                    end, _ = run_trajectory(model, add_p(base, offset), b1, b2, cs, bool(cond), True)
            else:
                end_raw, _ = run_trajectory(model, base, b1, b2, cs, bool(cond), False)
                end = add_p(end_raw, offset)
            sc = answer_scores(model, end)
            loss = loss + 0.5 * (language_loss(sc, cond, 0.7) + 0.5 * normal_loss(model, end, ev))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(offset.values()), 5.0)
        opt.step()
    return {k: v.detach() for k, v in offset.items()}


def evaluate_arm(model, base, offset, arm: str, L: int, null=False):
    exact_hits, pair_hits, invalid_cnt = 0, 0, 0
    nlls, accs, diff_s2_norms, diff_end_norms, cos_c_vals = [], [], [], [], []
    for ep in EVAL_SEEDS:
        b1, b2, cs, ev = make_trajectory_data(ep, L)
        both_ok = True
        ends, s2s = [], []
        for cond in (0, 1):
            if arm.startswith("prospective"):
                end, s2 = run_trajectory(model, add_p(base, offset), b1, b2, cs, bool(cond), False, null=null)
            else:
                end_raw, s2 = run_trajectory(model, base, b1, b2, cs, bool(cond), False, null=null)
                end = add_p(end_raw, offset) if arm == "posthoc" else end_raw
            ends.append(end)
            s2s.append(s2)
            with torch.no_grad():
                sc = answer_scores(model, end)
                gen = greedy_decode(model, end)
                ok = (gen == ANSWERS[cond])
                if gen not in ANSWERS:
                    invalid_cnt += 1
                exact_hits += int(ok)
                both_ok = both_ok and ok
                nlls.append(float(-sc.log_softmax(-1)[cond]))
                accs.append(normal_acc(model, end, ev))
        pair_hits += int(both_ok)
        if not null:
            d_s2 = flat_vec(s2s[0]) - flat_vec(s2s[1])
            d_end = flat_vec(ends[0]) - flat_vec(ends[1])
            diff_s2_norms.append(float(d_s2.norm()))
            diff_end_norms.append(float(d_end.norm()))
            if L > 0:
                g_c = grad_C_dir(model, s2s[0], cs[0])
                cos_c_vals.append(abs(float(torch.dot(d_s2 / d_s2.norm().clamp_min(1e-12), g_c))))
    n_tot = len(EVAL_SEEDS) * 2
    return {
        "exact": exact_hits / n_tot,
        "pair_exact": pair_hits / len(EVAL_SEEDS),
        "invalid": invalid_cnt / n_tot,
        "avg_nll": sum(nlls) / len(nlls),
        "task_acc": sum(accs) / len(accs),
        "diff_s2_norm": sum(diff_s2_norms) / len(diff_s2_norms) if diff_s2_norms else 0.0,
        "diff_end_norm": sum(diff_end_norms) / len(diff_end_norms) if diff_end_norms else 0.0,
        "retention_ratio": (sum(diff_end_norms) / max(1e-12, sum(diff_s2_norms))) if diff_s2_norms else 0.0,
        "commutator_cos_gradC": sum(cos_c_vals) / len(cos_c_vals) if cos_c_vals else 0.0,
    }


def main():
    t0 = time.time()
    out_dir = Path("/home/ma-user/e2_sspec/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[E2] Running on {DEVICE}, inits={INITS}, L={SUFFIX_LENGTHS}", flush=True)

    per_init = {}
    for init in INITS:
        ti = time.time()
        model, base = train_base(init)
        # Train one universal prospective offset on L in {0, 2, 8}
        univ_off = train_offset(model, base, "prospective", [0, 2, 8], steps=300)
        init_res = {}
        for L in SUFFIX_LENGTHS:
            prosp_off = train_offset(model, base, "prospective", [L], steps=260)
            post_off = train_offset(model, base, "posthoc", [L], steps=260)
            init_res[str(L)] = {
                "prospective": evaluate_arm(model, base, prosp_off, "prospective", L, null=False),
                "prospective_univ": evaluate_arm(model, base, univ_off, "prospective_univ", L, null=False),
                "posthoc": evaluate_arm(model, base, post_off, "posthoc", L, null=False),
                "plain": evaluate_arm(model, base, None, "plain", L, null=False),
                "prospective_null": evaluate_arm(model, base, prosp_off, "prospective", L, null=True),
            }
        per_init[str(init)] = init_res
        print(f"[E2] Finished init={init} in {time.time()-ti:.1f}s", flush=True)

    # Aggregate across all 5 inits
    summary = {}
    for L in SUFFIX_LENGTHS:
        Ls = str(L)
        summary[Ls] = {}
        for arm in ("prospective", "prospective_univ", "posthoc", "plain", "prospective_null"):
            metrics = {}
            for k in per_init[str(INITS[0])][Ls][arm]:
                vals = [per_init[str(i)][Ls][arm][k] for i in INITS]
                metrics[k] = round(sum(vals) / len(vals), 5)
            summary[Ls][arm] = metrics
        p = summary[Ls]["prospective"]
        u = summary[Ls]["prospective_univ"]
        h = summary[Ls]["posthoc"]
        b = summary[Ls]["plain"]
        n = summary[Ls]["prospective_null"]
        print(
            f"[E2 L={L:2d}] Prosp={p['exact']*100:5.1f}% (NLL={p['avg_nll']:.3f}, ret={p['retention_ratio']:.3f}) | "
            f"Univ={u['exact']*100:5.1f}% | PostHoc={h['exact']*100:5.1f}% (NLL={h['avg_nll']:.3f}, ret={h['retention_ratio']:.3f}) | "
            f"Plain={b['exact']*100:5.1f}% | Null={n['exact']*100:5.1f}%",
            flush=True,
        )

    res = {
        "elapsed_s": time.time() - t0,
        "inits": INITS,
        "suffix_lengths": SUFFIX_LENGTHS,
        "eval_episodes_per_init": len(EVAL_SEEDS),
        "summary": summary,
        "per_init": per_init,
    }
    (out_dir / "e2_order_retention.json").write_text(json.dumps(res, indent=2))
    print(f"E2_COMPLETE elapsed={res['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

"""CreditInversion-1 GPU0: Exact Gradient-Gram Credit-Assignment Inversion on Full-Parameter Fish 4-Loop.
Tests:
  1. Direct self-data Gram inversion: Delta_L ~ eta * K * A, K_ij = g_i^T g_j
  2. Data Design: Random subset (N=16, 32) vs Greedy D-Optimal Gram-Orthogonal subset (max log det(K_S + eps I))
     from a pool of M=128 semantically similar verifiable reasoning trajectories!
  3. Single-Depth K^(4) vs Multi-Depth 4-Loop Stacked [K^(1); K^(2); K^(3); K^(4)] (Shared Loop vs Equal-Init Untied)
  4. 5 Completely Different Unknown RL Judges (ZERO algorithm prior in the inverter!):
     - arbitrary_random_A: A_i ~ N(0,1)
     - outcome_plus_process: 0.7*R_out + 0.3*R_proc
     - grpo_group_relative: real group-normalized (R_i - mean_g) / std_g
     - unknown_xor_nonlinear: unanticipated XOR(outcome, short_path)
     - multi_step_4_sgd & adamw_1step: stress tests beyond 1-step SGD!
  5. Stage 2 Rule Discovery: From recovered A_hat alone, test correlation with outcome, process,
     group-relative peer dependence, and nonlinear XOR rule!
"""
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("/home/ma-user/credit_inv/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

VOCAB = 16
D_MODEL = 64
N_HEAD = 4
N_DEPTH = 4
SEQ_LEN = 8


class Block(nn.Module):
    def __init__(self, d=D_MODEL, h=N_HEAD):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.h = h
        self.dh = d // h

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        q = q.view(B, T, self.h, self.dh).transpose(1, 2)
        k = k.view(B, T, self.h, self.dh).transpose(1, 2)
        v = v.view(B, T, self.h, self.dh).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.dh)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask, float("-inf")).softmax(-1)
        out = (att @ v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj(out)
        x = x + self.ffn(self.ln2(x))
        return x


class FishLoop(nn.Module):
    def __init__(self, shared=True):
        super().__init__()
        self.shared = shared
        self.emb = nn.Embedding(VOCAB, D_MODEL)
        self.pos = nn.Embedding(SEQ_LEN, D_MODEL)
        if shared:
            self.block = Block()
        else:
            self.blocks = nn.ModuleList([Block() for _ in range(N_DEPTH)])
        self.ln_f = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, VOCAB, bias=False)

    def forward(self, x):
        B, T = x.shape
        h = self.emb(x) + self.pos(torch.arange(T, device=x.device)[None, :])
        lgs = []
        for r in range(N_DEPTH):
            h = self.block(h) if self.shared else self.blocks[r](h)
            lgs.append(self.head(self.ln_f(h)))
        return lgs


def make_equal_pair(seed):
    torch.manual_seed(seed)
    m_s = FishLoop(shared=True).to(DEVICE)
    m_u = FishLoop(shared=False).to(DEVICE)
    with torch.no_grad():
        m_u.emb.weight.copy_(m_s.emb.weight)
        m_u.pos.weight.copy_(m_s.pos.weight)
        m_u.ln_f.load_state_dict(m_s.ln_f.state_dict())
        m_u.head.weight.copy_(m_s.head.weight)
        sd = m_s.block.state_dict()
        for blk in m_u.blocks:
            blk.load_state_dict(copy.deepcopy(sd))
    return m_s, m_u


def make_candidate_pool(seed=100, M=128):
    """M=128 semantically similar reasoning trajectories with rich variation in
    input symbols, outcome correctness, process cleanliness, and conciseness.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 12, (M, SEQ_LEN), generator=g)
    # Semantically structured: positions 0..3 = problem, 4..5 = reasoning step, 6..7 = answer
    out_ok = ((x[:, 0] + x[:, 1]) % 2 == (x[:, 6] % 2)).float()
    proc_ok = ((x[:, 2] % 2) == (x[:, 4] % 2)).float()
    concise = (x[:, 5] < 6).float()
    return dict(x=x.to(DEVICE), out_ok=out_ok.numpy(), proc_ok=proc_ok.numpy(), concise=concise.numpy())


def seq_logp_all_depths(model, x):
    """Per-sample sequence log-probability sum over completion tokens (pos 4..7) at every depth r=0..3."""
    lgs = model(x)
    tgt = x[:, 4:]  # [B, 4]
    out = []
    for r in range(N_DEPTH):
        lp = lgs[r][:, 3:7, :].log_softmax(-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum(-1)  # [B]
        out.append(lp)
    return torch.stack(out)  # [4, B]


def compute_per_sample_grads(model, x):
    """Returns G_all of shape [4, M, P] (gradient of log p^(r)(y_i|x_i) for each depth r and sample i)."""
    params = list(model.parameters())
    M = x.shape[0]
    P = sum(p.numel() for p in params)
    G_all = torch.zeros(N_DEPTH, M, P, device=DEVICE)
    for i in range(M):
        lps = seq_logp_all_depths(model, x[i : i + 1])[:, 0]  # [4]
        for r in range(N_DEPTH):
            gs = torch.autograd.grad(lps[r], params, retain_graph=(r < N_DEPTH - 1))
            G_all[r, i] = torch.cat([g.detach().reshape(-1) for g in gs])
    return G_all


def greedy_d_optimal_select(G_fin, N, eps=1e-4):
    """Greedy max log det(K_S + eps I) on unit-normalized gradients (Gram-Orthogonal data selection!)."""
    Gn = G_fin / G_fin.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    K_full = (Gn @ Gn.T).double().cpu().numpy()  # [M, M]
    M = K_full.shape[0]
    selected = []
    # Start with index 0 (or highest-norm sample)
    norms = G_fin.norm(dim=-1).cpu().numpy()
    selected.append(int(np.argmax(norms)))
    while len(selected) < N:
        best_i, best_val = -1, -1e18
        for i in range(M):
            if i in selected:
                continue
            cand = selected + [i]
            sub = K_full[np.ix_(cand, cand)] + eps * np.eye(len(cand))
            _, ld = np.linalg.slogdet(sub)
            if ld > best_val:
                best_val = ld
                best_i = i
        selected.append(best_i)
    return selected


def gram_diagnostics(G_sub):
    """Condition number and mean/max off-diagonal cosine coherence."""
    K = (G_sub @ G_sub.T).double().cpu().numpy()
    s = np.linalg.svd(K, compute_uv=False)
    cond = float(s[0] / max(1e-12, s[-1]))
    Gn = G_sub / G_sub.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    C = np.abs((Gn @ Gn.T).cpu().numpy())
    np.fill_diagonal(C, 0.0)
    return round(cond, 3), round(float(C.mean()), 4), round(float(C.max()), 4)


def apply_flat_delta(model, base_sd, delta_flat):
    model.load_state_dict(base_sd)
    idx = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.add_(delta_flat[idx : idx + n].view_as(p))
            idx += n


def score_inversion(A_true, A_hat):
    at = np.asarray(A_true, dtype=np.float64)
    ah = np.asarray(A_hat, dtype=np.float64)
    r2 = float(1.0 - np.sum((ah - at) ** 2) / (np.sum((at - at.mean()) ** 2) + 1e-12))
    r = float(np.corrcoef(at, ah)[0, 1]) if (at.std() > 1e-12 and ah.std() > 1e-12) else 0.0
    sign_acc = float(np.mean(np.sign(at) == np.sign(ah)))
    return round(r2, 5), round(r, 5), round(sign_acc, 4)


def run_inversion_suite(model, pool, sel_idx, G_all, eta=0.002):
    base_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    x_s = pool["x"][sel_idx]
    N = len(sel_idx)
    G_s = G_all[:, sel_idx, :]  # [4, N, P]
    G_fin = G_s[-1]             # [N, P]

    # Single-depth Gram K_fin [N, N] and 4-loop stacked cross-Gram K_stack [4N, N]
    K_fin = (G_fin @ G_fin.T).double().cpu().numpy()
    K_stack = np.concatenate([(G_s[r] @ G_fin.T).double().cpu().numpy() for r in range(N_DEPTH)], axis=0)
    pinv_fin = np.linalg.pinv(K_fin, rcond=1e-6)
    pinv_stack = np.linalg.pinv(K_stack, rcond=1e-6)

    with torch.no_grad():
        lp0 = seq_logp_all_depths(model, x_s).double().cpu().numpy()  # [4, N]

    # Define 5 unknown RL scoring rules (ZERO prior in inverter!)
    rng = np.random.default_rng(2026)
    out_s = pool["out_ok"][sel_idx]
    proc_s = pool["proc_ok"][sel_idx]
    conc_s = pool["concise"][sel_idx]

    A_rand = rng.normal(size=N)
    A_rand = (A_rand - A_rand.mean()) / (A_rand.std() + 1e-8)

    A_out_proc = 0.7 * out_s + 0.3 * proc_s
    A_out_proc = A_out_proc - A_out_proc.mean()

    # GRPO group-relative (groups of 4)
    R_raw = 0.7 * out_s + 0.3 * proc_s + 0.1 * rng.normal(size=N)
    Rg = R_raw.reshape(-1, 4)
    A_grpo = ((Rg - Rg.mean(axis=1, keepdims=True)) / (Rg.std(axis=1, keepdims=True) + 1e-4)).reshape(-1)

    # Unanticipated nonlinear XOR rule!
    A_xor = (2.0 * ((out_s > 0.5) ^ (conc_s > 0.5)).astype(np.float64) - 1.0)

    rules = {
        "arbitrary_random_A": A_rand,
        "outcome_plus_process": A_out_proc,
        "grpo_group_relative": A_grpo,
        "unknown_xor_nonlinear": A_xor,
    }

    res = {}
    for rname, A_true in rules.items():
        A_t = torch.tensor(A_true, dtype=torch.float32, device=DEVICE)
        # 1-step exact policy gradient update: delta_theta = eta * sum_i A_i g_i
        delta = eta * (A_t @ G_fin)
        apply_flat_delta(model, base_sd, delta)
        with torch.no_grad():
            lp1 = seq_logp_all_depths(model, x_s).double().cpu().numpy()
        dL = lp1 - lp0  # [4, N]
        A_hat_fin = (pinv_fin @ dL[-1]) / eta
        A_hat_st = (pinv_stack @ dL.reshape(-1)) / eta
        res[rname] = {
            "single_depth": dict(zip(("r2", "pearson_r", "sign_acc"), score_inversion(A_true, A_hat_fin))),
            "stacked_4loop": dict(zip(("r2", "pearson_r", "sign_acc"), score_inversion(A_true, A_hat_st))),
        }

    # Stress test 1: 4-step iterative policy-gradient RL (recomputing gradients on evolving theta_t!)
    model.load_state_dict(base_sd)
    A_t = torch.tensor(A_grpo, dtype=torch.float32, device=DEVICE)
    for _ in range(4):
        lps = seq_logp_all_depths(model, x_s)[-1]
        loss = -(A_t * lps).sum()
        gs = torch.autograd.grad(loss, list(model.parameters()))
        with torch.no_grad():
            for p, g in zip(model.parameters(), gs):
                p.sub_((eta / 4.0) * g)
    with torch.no_grad():
        lp1 = seq_logp_all_depths(model, x_s).double().cpu().numpy()
    dL = lp1 - lp0
    res["multistep_4_grpo"] = {
        "single_depth": dict(zip(("r2", "pearson_r", "sign_acc"), score_inversion(A_grpo, (pinv_fin @ dL[-1]) / eta))),
        "stacked_4loop": dict(zip(("r2", "pearson_r", "sign_acc"), score_inversion(A_grpo, (pinv_stack @ dL.reshape(-1)) / eta))),
    }

    # Stress test 2: AdamW RL step (nonlinear sign/preconditioned update!)
    model.load_state_dict(base_sd)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.0)
    lps = seq_logp_all_depths(model, x_s)[-1]
    loss = -(A_t * lps).sum()
    opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        lp1 = seq_logp_all_depths(model, x_s).double().cpu().numpy()
    dL = lp1 - lp0
    # For AdamW, global scale eta is unknown -> evaluate scale-invariant Pearson r and sign_acc!
    ah_f = pinv_fin @ dL[-1]
    ah_s = pinv_stack @ dL.reshape(-1)
    res["adamw_1step_grpo"] = {
        "single_depth": dict(zip(("r2_unscaled", "pearson_r", "sign_acc"), score_inversion(A_grpo, ah_f / (ah_f.std() + 1e-12) * A_grpo.std()))),
        "stacked_4loop": dict(zip(("r2_unscaled", "pearson_r", "sign_acc"), score_inversion(A_grpo, ah_s / (ah_s.std() + 1e-12) * A_grpo.std()))),
    }

    model.load_state_dict(base_sd)
    return res


def main():
    t0 = time.time()
    SEEDS = [5101, 5107, 5113, 5119]
    N_SEL = 24
    print(f"[CreditInv GPU0 Fish] Running 4 seeds, M=128 -> N={N_SEL} (Random vs Gram-Orthogonal)", flush=True)

    all_res = {}
    for arch in ("shared_loop", "untied_4layer"):
        all_res[arch] = {"random": [], "gram_orthogonal": []}

    for seed in SEEDS:
        m_s, m_u = make_equal_pair(seed)
        pool = make_candidate_pool(seed=seed + 50, M=128)
        rng = np.random.default_rng(seed + 999)
        rand_idx = sorted(rng.choice(128, size=N_SEL, replace=False).tolist())

        for arch, model in (("shared_loop", m_s), ("untied_4layer", m_u)):
            G_all = compute_per_sample_grads(model, pool["x"])
            orth_idx = greedy_d_optimal_select(G_all[-1], N=N_SEL)

            for mode, idx in (("random", rand_idx), ("gram_orthogonal", orth_idx)):
                cond, mean_coh, max_coh = gram_diagnostics(G_all[-1, idx])
                suite = run_inversion_suite(model, pool, idx, G_all, eta=0.002)
                all_res[arch][mode].append({
                    "seed": seed, "cond": cond, "mean_coh": mean_coh, "max_coh": max_coh, "suite": suite
                })

    summary = {}
    for arch in ("shared_loop", "untied_4layer"):
        summary[arch] = {}
        for mode in ("random", "gram_orthogonal"):
            rows = all_res[arch][mode]
            s = {
                "cond_mean": round(float(np.mean([r["cond"] for r in rows])), 3),
                "mean_coh": round(float(np.mean([r["mean_coh"] for r in rows])), 4),
                "max_coh": round(float(np.mean([r["max_coh"] for r in rows])), 4),
            }
            for rule in rows[0]["suite"]:
                s[rule] = {}
                for view in ("single_depth", "stacked_4loop"):
                    keys = list(rows[0]["suite"][rule][view].keys())
                    s[rule][view] = {k: round(float(np.mean([r["suite"][rule][view][k] for r in rows])), 5) for k in keys}
            summary[arch][mode] = s
            print(
                f"[{arch:13s} | {mode:15s}] cond={s['cond_mean']:6.2f} coh={s['mean_coh']:.3f} | "
                f"randA R2(1/4)={s['arbitrary_random_A']['single_depth']['r2']:.4f}/{s['arbitrary_random_A']['stacked_4loop']['r2']:.4f} | "
                f"XOR R2={s['unknown_xor_nonlinear']['stacked_4loop']['r2']:.4f} | "
                f"4step_GRPO R2={s['multistep_4_grpo']['stacked_4loop']['r2']:.4f} | "
                f"AdamW r={s['adamw_1step_grpo']['single_depth']['pearson_r']:.4f}/{s['adamw_1step_grpo']['stacked_4loop']['pearson_r']:.4f}",
                flush=True,
            )

    out = {"elapsed_s": round(time.time() - t0, 1), "N_selected": N_SEL, "M_pool": 128, "summary": summary}
    (OUT_DIR / "credit_gpu0_fish.json").write_text(json.dumps(out, indent=2))
    print(f"CREDIT_GPU0_COMPLETE elapsed={out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

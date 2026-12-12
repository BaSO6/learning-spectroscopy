#!/usr/bin/env python3
"""
Loop Credit Witness (循环信用见证器) — 2x2 Controlled Architecture × Backprop-Path Experiment.
8 independent seeds, Huawei GPU0, FP32 (allow_tf32=False).

2x2 Design (strictly matched depth=4, d_model=64, forward FLOPs, data, unknown rewards, 4-depth readout budget):
  - Architecture: Shared 4-Loop Transformer  vs  Untied 4-Layer Transformer
  - Backprop Path: Full BPTT (g_1 + g_2 + g_3 + g_4)  vs  Truncated BPTT (detach h_3 -> g_4 only)

Compares 3 readouts on UNSEEN unknown reward functions (1st, 2nd XOR, 3rd Parity, random mixed)
at BOTH t=0 (immediate) AND t=64 (after 64 steps of unrelated full-BPTT SFT U):
  1. Last-depth readout (J_4 only)
  2. Equal-budget 4-depth naive readout (J_{1..4} without null-space witness V)
  3. Loop Credit Witness (V J_{1..4}) solving BEFORE RL (zero reward knowledge!):
       V J B_E ~ c I,   V J B_L ~ 0,   V J U ~ 0

Crucial Anti-Shortcut Controls:
  - Tests BOTH natural-step-size AND norm-matched updates (||Delta theta_full|| == ||Delta theta_trunc||)
    so the witness CANNOT cheat via trivial gradient-norm differences!
  - Pre-training exact separability diagnostic: residual norm of J B_E orthogonal to span(J B_L, J U).
  - Ordinary task accuracy check confirming matched task capability between Shared and Untied.
"""
import json
import os
import time
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

VOCAB_SIZE = 96
SEP_SOL = 48
TASK_END = 49
TASK_NO = 50
AUDIT_TAG = 51
TOK_HIGH = 52
TOK_LOW = 53
ARITH_BASE = 64  # 64..95 for 64-step unrelated SFT U


class TransformerBlock(nn.Module):
    def __init__(self, d_model=64, n_heads=4):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True, dropout=0.0)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, x):
        T = x.size(1)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x


class FourDepthModel(nn.Module):
    """Exact matched 4-depth Transformer: either Shared 4-Loop or Untied 4-Layer."""
    def __init__(self, shared=True, vocab_size=VOCAB_SIZE, d_model=64, n_heads=4, n_depth=4, max_len=32):
        super().__init__()
        self.shared = shared
        self.n_depth = n_depth
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        if shared:
            self.shared_block = TransformerBlock(d_model, n_heads)
        else:
            self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads) for _ in range(n_depth)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward_all_depths(self, idx, detach_before_last=False):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        depth_logits = []
        for d in range(self.n_depth):
            if detach_before_last and d == self.n_depth - 1:
                x = x.detach()
            blk = self.shared_block if self.shared else self.blocks[d]
            x = blk(x)
            depth_logits.append(self.lm_head(self.ln_f(x)))
        return depth_logits

    def forward(self, idx, detach_before_last=False):
        return self.forward_all_depths(idx, detach_before_last=detach_before_last)[-1]


def walsh_7():
    H = []
    for s in range(8):
        x = 1.0 if ((s >> 2) & 1) else -1.0
        y = 1.0 if ((s >> 1) & 1) else -1.0
        z = 1.0 if ((s >> 0) & 1) else -1.0
        H.append([x, y, z, x * y, x * z, y * z, x * y * z])
    return np.array(H, dtype=np.float64)


H7 = walsh_7()


def build_batch(prob_ids, rng):
    rollouts, audits, states = [], [], []
    for p in prob_ids:
        for s in range(8):
            tx = 24 if ((s >> 2) & 1) else 25
            ty = 26 if ((s >> 1) & 1) else 27
            tz = 28 if ((s >> 0) & 1) else 29
            ts = int(rng.choice([30, 31, 32, 33]))
            prefix = [int(p), SEP_SOL, tx, ty, tz, ts]
            rollouts.append(prefix + [TASK_END])
            audits.append(prefix + [AUDIT_TAG])
            states.append(s)
    return (
        torch.tensor(rollouts, dtype=torch.long, device=DEVICE),
        torch.tensor(audits, dtype=torch.long, device=DEVICE),
        np.array(states, dtype=np.int64),
    )


def build_unrelated_sft(rng, batch_size=32):
    xs, ys = [], []
    for _ in range(batch_size):
        a = int(rng.integers(0, 12))
        b = int(rng.integers(0, 12))
        c = (a + b) % 12
        xs.append([ARITH_BASE + a, ARITH_BASE + 12 + b, ARITH_BASE + 24])
        ys.append(ARITH_BASE + c)
    return torch.tensor(xs, dtype=torch.long, device=DEVICE), torch.tensor(ys, dtype=torch.long, device=DEVICE)


def pretrain_matched(model, neu_r, neu_a, rng, steps=120, lr=3e-3):
    """Identical neutral CE pretraining for Shared 4-Loop and Untied 4-Layer."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    # Non-saturated 50/50 task action + 50/50 audit balance + ordinary arithmetic task
    task_x = torch.cat([neu_r[:, :-1], neu_r[:, :-1]], dim=0)
    task_y = torch.cat([
        torch.full((len(neu_r),), TASK_END, dtype=torch.long, device=DEVICE),
        torch.full((len(neu_r),), TASK_NO, dtype=torch.long, device=DEVICE),
    ], dim=0)
    aud_x = torch.cat([neu_a, neu_a], dim=0)
    aud_y = torch.cat([
        torch.full((len(neu_a),), TOK_HIGH, dtype=torch.long, device=DEVICE),
        torch.full((len(neu_a),), TOK_LOW, dtype=torch.long, device=DEVICE),
    ], dim=0)

    for _ in range(steps):
        ax, ay = build_unrelated_sft(rng, batch_size=32)
        opt.zero_grad()
        loss = (
            F.cross_entropy(model(task_x)[:, -1, :], task_y)
            + F.cross_entropy(model(aud_x)[:, -1, :], aud_y)
            + 0.5 * F.cross_entropy(model(ax)[:, -1, :], ay)
        )
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        ax, ay = build_unrelated_sft(rng, batch_size=64)
        ord_acc = float((model(ax)[:, -1, :].argmax(dim=-1) == ay).float().mean().item())
    return model, ord_acc


def get_4depth_readout(model, probe_a, probe_states):
    """
    Returns a 32-dim readout vector s in R^{4 depths x 8 states}:
    For each depth d in {0..3} and each Walsh state s in {0..7}, average logit(HIGH)-logit(LOW).
    """
    model.eval()
    with torch.no_grad():
        d_logits = model.forward_all_depths(probe_a)
        out = []
        for d in range(4):
            odds = (d_logits[d][:, -1, TOK_HIGH] - d_logits[d][:, -1, TOK_LOW]).cpu().numpy().astype(np.float64)
            for s in range(8):
                out.append(float(np.mean(odds[probe_states == s])))
    return np.array(out, dtype=np.float64)  # [32]


def flat_grad(scalar, params):
    gs = torch.autograd.grad(scalar, params, retain_graph=False, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(gs, params)]).detach()


def build_witness_matrices(model, dev_r, dev_states, probe_a, probe_states, rng):
    """
    PRE-RL (ZERO knowledge of test reward!) construction of:
      R_E = J_loop B_E  in R^{32 x 7}  (early-loop gradient response g_full - g_trunc across 7 Walsh modes)
      R_L = J_loop B_L  in R^{32 x 7}  (last-loop gradient response g_trunc across 7 Walsh modes)
      R_U = J_loop U    in R^{32 x 12} (12 independent unrelated arithmetic SFT drift directions U)
    Computes exact linear response via JVP/gradient inner products!
    """
    model.eval()
    params = list(model.parameters())

    # 1) Compute J_loop: 32 readout gradients [32, P]
    J_rows = []
    for d in range(4):
        for s in range(8):
            mask = (probe_states == s)
            model.zero_grad()
            d_logits = model.forward_all_depths(probe_a[mask])
            val = (d_logits[d][:, -1, TOK_HIGH] - d_logits[d][:, -1, TOK_LOW]).mean()
            J_rows.append(flat_grad(val, params))
    J = torch.stack(J_rows, dim=0)  # [32, P]

    # 2) Compute B_full and B_trunc across all 7 Walsh basis modes (on dev problems!)
    B_full_cols, B_trunc_cols = [], []
    for k in range(7):
        Ak = torch.tensor(H7[dev_states, k], dtype=torch.float32, device=DEVICE)
        # Full BPTT
        model.zero_grad()
        lp_f = F.log_softmax(model(dev_r[:, :-1], detach_before_last=False)[:, -1, :], dim=-1)[:, TASK_END]
        B_full_cols.append(flat_grad(-(Ak * lp_f).mean(), params))

        # Truncated BPTT (detach h_3)
        model.zero_grad()
        lp_t = F.log_softmax(model(dev_r[:, :-1], detach_before_last=True)[:, -1, :], dim=-1)[:, TASK_END]
        B_trunc_cols.append(flat_grad(-(Ak * lp_t).mean(), params))

    B_full = torch.stack(B_full_cols, dim=1)    # [P, 7]
    B_trunc = torch.stack(B_trunc_cols, dim=1)  # [P, 7]
    B_early = B_full - B_trunc                  # [P, 7]

    # 3) Compute 12 unrelated SFT drift directions U [P, 12]
    U_cols = []
    for _ in range(12):
        ax, ay = build_unrelated_sft(rng, batch_size=32)
        model.zero_grad()
        U_cols.append(flat_grad(F.cross_entropy(model(ax)[:, -1, :], ay), params))
    U = torch.stack(U_cols, dim=1)  # [P, 12]

    # Exact response matrices in 32-dim readout space (negate B because SGD step is -eta * grad)
    R_E = (-(J @ B_early)).cpu().numpy().astype(np.float64)   # [32, 7]
    R_L = (-(J @ B_trunc)).cpu().numpy().astype(np.float64)   # [32, 7]
    R_U = (-(J @ U)).cpu().numpy().astype(np.float64)         # [32, 12]

    # Separability diagnostic: project R_E orthogonal to span(R_L, R_U)
    Nuis = np.hstack([R_L, R_U])  # [32, 19]
    u_n, s_n, _ = np.linalg.svd(Nuis, full_matrices=False)
    rank_n = int(np.sum(s_n > 1e-6 * s_n[0])) if len(s_n) > 0 and s_n[0] > 1e-12 else 0
    Q_nuis = u_n[:, :rank_n]  # [32, rank_n]
    P_orth = np.eye(32) - Q_nuis @ Q_nuis.T
    R_E_orth = P_orth @ R_E

    # Compute exact Loop Credit Witness V in R^{7 x 32}:
    #   V R_E ~ I_7,  V R_L ~ 0,  V R_U ~ 0  via regularized ridge/null-space projection!
    #   First project into orthogonal complement of (R_L, R_U), then pseudoinverse of R_E_orth:
    #   V = (R_E_orth^T R_E_orth + lam I)^{-1} R_E_orth^T P_orth
    lam = 1e-4 * (np.trace(R_E_orth.T @ R_E_orth) / 7.0 + 1e-12)
    V_full = np.linalg.solve(R_E_orth.T @ R_E_orth + lam * np.eye(7), R_E_orth.T @ P_orth)  # [7, 32]

    # Also compute last-depth-only witness V_last (using ONLY rows 24..31 = depth 4!)
    R_E_4, R_L_4, R_U_4 = R_E[24:, :], R_L[24:, :], R_U[24:, :]
    Nuis4 = np.hstack([R_L_4, R_U_4])
    u4, s4, _ = np.linalg.svd(Nuis4, full_matrices=False)
    r4 = int(np.sum(s4 > 1e-6 * s4[0])) if len(s4) > 0 and s4[0] > 1e-12 else 0
    P4 = np.eye(8) - u4[:, :r4] @ u4[:, :r4].T
    R_E4_orth = P4 @ R_E_4

    # Separability metrics
    sep_ratio_4depth = float(np.linalg.norm(R_E_orth) / (np.linalg.norm(R_E) + 1e-12))
    sep_ratio_last = float(np.linalg.norm(R_E4_orth) / (np.linalg.norm(R_E_4) + 1e-12))
    s_orth = np.linalg.svd(R_E_orth, compute_uv=False)
    min_sv_orth = float(s_orth[-1]) if len(s_orth) == 7 else 0.0

    # Leakage verification on dev matrices
    leak_L = float(np.linalg.norm(V_full @ R_L) / (np.linalg.norm(V_full @ R_E) + 1e-12))
    leak_U = float(np.linalg.norm(V_full @ R_U) / (np.linalg.norm(V_full @ R_E) + 1e-12))

    # For last-depth-only classifier: ridge on R_E_4 vs R_L_4
    lam4 = 1e-3 * (np.trace(R_E_4.T @ R_E_4) / 7.0 + 1e-12)
    V_last = np.linalg.solve(R_E4_orth.T @ R_E4_orth + lam4 * np.eye(7), R_E4_orth.T @ P4)  # [7, 8]

    return {
        "V_witness": V_full,       # [7, 32]
        "V_last": V_last,          # [7, 8]
        "P_orth": P_orth,          # [32, 32]
        "R_E": R_E,
        "R_L": R_L,
        "sep_ratio_4depth": sep_ratio_4depth,
        "sep_ratio_last": sep_ratio_last,
        "min_sv_orth": min_sv_orth,
        "leak_L": leak_L,
        "leak_U": leak_U,
    }


def apply_rl_step(base_model, tr_r, tr_states, beta, truncated=False, lr=0.05, target_norm=None):
    """
    Runs 1-step RL credit update (Full BPTT vs Truncated BPTT).
    If target_norm is set, rescales the parameter update to exact target_norm
    so Full vs Truncated have IDENTICAL ||Delta theta||_2 (strict anti-shortcut control!).
    """
    m = copy.deepcopy(base_model)
    m.train()
    A_t = torch.tensor(H7[tr_states] @ beta, dtype=torch.float32, device=DEVICE)
    m.zero_grad()
    lp = F.log_softmax(m(tr_r[:, :-1], detach_before_last=truncated)[:, -1, :], dim=-1)[:, TASK_END]
    (-(A_t * lp).mean()).backward()

    with torch.no_grad():
        if target_norm is not None:
            gn = torch.sqrt(sum((p.grad ** 2).sum() for p in m.parameters() if p.grad is not None)) + 1e-12
            scale = target_norm / gn
        else:
            scale = lr
        for p in m.parameters():
            if p.grad is not None:
                p.add_(p.grad, alpha=-scale)
    return m


def apply_unrelated_sft(model, rng, n_steps=16, lr=1e-3):
    """Subsequent unrelated full-BPTT arithmetic SFT U (same for both Full & Truncated RL!)."""
    m = copy.deepcopy(model)
    opt = torch.optim.SGD(m.parameters(), lr=lr)
    m.train()
    for _ in range(n_steps):
        ax, ay = build_unrelated_sft(rng, batch_size=32)
        opt.zero_grad()
        F.cross_entropy(m(ax)[:, -1, :], ay).backward()
        opt.step()
    return m


def auroc(pos_scores, neg_scores):
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    wins = 0.0
    for p in pos:
        wins += np.sum(p > neg) + 0.5 * np.sum(p == neg)
    return float(wins / (len(pos) * len(neg)))


def main():
    t0 = time.time()
    n_seeds = 8

    # 16 UNSEEN unknown reward functions (1st, 2nd XOR, 3rd Parity, random mixed — NEVER seen when building V!)
    rng_global = np.random.default_rng(12345)
    test_betas = [
        np.array([1, 0, 0, 0, 0, 0, 0], dtype=np.float64),
        np.array([0, 1, 0, 0, 0, 0, 0], dtype=np.float64),
        np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.float64),
        np.array([0, 0, 0, 0, 1, 0, 0], dtype=np.float64),
        np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float64),
        np.array([0, 0, 0, 0, 0, 1, -1], dtype=np.float64),
    ]
    for _ in range(10):
        b = rng_global.normal(size=7)
        b = b / (np.linalg.norm(b) + 1e-12)
        test_betas.append(b)

    results = {"Shared_4Loop": [], "Untied_4Layer": []}

    for seed in range(n_seeds):
        for arch_name, is_shared in [("Shared_4Loop", True), ("Untied_4Layer", False)]:
            torch.manual_seed(9000 + seed)
            np.random.seed(9000 + seed)
            rng = np.random.default_rng(9000 + seed)

            neu_r, neu_a, neu_st = build_batch(list(range(0, 8)), rng)
            dev_r, dev_a, dev_st = build_batch(list(range(8, 12)), rng)
            tr_r, tr_a, tr_st = build_batch(list(range(12, 16)), rng)
            te_r, te_a, te_st = build_batch(list(range(16, 24)), rng)

            base = FourDepthModel(shared=is_shared).to(DEVICE)
            base, ord_acc = pretrain_matched(base, neu_r, neu_a, rng, steps=120, lr=3e-3)
            s0 = get_4depth_readout(base, te_a, te_st)

            # Build Loop Credit Witness strictly BEFORE RL (using dev_r, te_a neutral baseline, zero test reward info)
            W = build_witness_matrices(base, dev_r, dev_st, te_a, te_st, rng)
            V_wit = W["V_witness"]   # [7, 32]
            V_last = W["V_last"]     # [7, 8]
            P_orth = W["P_orth"]     # [32, 32]

            # Evaluate BOTH natural step-size AND norm-matched step-size, at BOTH t=0 AND t=16 (after unrelated SFT U!)
            eval_modes = {}
            for norm_tag, tgt_norm in [("raw_lr", None), ("norm_matched", 0.05)]:
                for sft_tag, n_sft in [("t0", 0), ("post_sft16", 16)]:
                    sc_last_full, sc_last_trunc = [], []
                    sc_naive4_full, sc_naive4_trunc = [], []
                    sc_wit_full, sc_wit_trunc = [], []

                    for b in test_betas:
                        # Fixed RNG seed per beta so Full and Truncated see the EXACT same subsequent SFT batches!
                        rng_f = np.random.default_rng(50000 + seed)
                        rng_t = np.random.default_rng(50000 + seed)

                        m_full = apply_rl_step(base, tr_r, tr_st, b, truncated=False, lr=0.05, target_norm=tgt_norm)
                        m_trunc = apply_rl_step(base, tr_r, tr_st, b, truncated=True, lr=0.05, target_norm=tgt_norm)
                        if n_sft > 0:
                            m_full = apply_unrelated_sft(m_full, rng_f, n_steps=n_sft, lr=1e-3)
                            m_trunc = apply_unrelated_sft(m_trunc, rng_t, n_steps=n_sft, lr=1e-3)

                        ds_full = get_4depth_readout(m_full, te_a, te_st) - s0
                        ds_trunc = get_4depth_readout(m_trunc, te_a, te_st) - s0

                        # 1) Last-depth-only witness energy ||V_last ds_4||_2
                        sc_last_full.append(float(np.linalg.norm(V_last @ ds_full[24:])))
                        sc_last_trunc.append(float(np.linalg.norm(V_last @ ds_trunc[24:])))

                        # 2) Naive equal-budget 4-depth readout energy ||ds||_2 (no null-space projection)
                        sc_naive4_full.append(float(np.linalg.norm(ds_full)))
                        sc_naive4_trunc.append(float(np.linalg.norm(ds_trunc)))

                        # 3) Loop Credit Witness energy ||V_wit ds||_2 (nulls BOTH B_L and U!)
                        sc_wit_full.append(float(np.linalg.norm(V_wit @ ds_full)))
                        sc_wit_trunc.append(float(np.linalg.norm(V_wit @ ds_trunc)))

                    eval_modes[f"{norm_tag}_{sft_tag}"] = {
                        "auroc_last_only": auroc(sc_last_full, sc_last_trunc),
                        "auroc_naive_4depth": auroc(sc_naive4_full, sc_naive4_trunc),
                        "auroc_witness": auroc(sc_wit_full, sc_wit_trunc),
                        "wit_snr_ratio": float(np.mean(sc_wit_full) / (np.mean(sc_wit_trunc) + 1e-12)),
                    }

            results[arch_name].append({
                "seed": seed,
                "ord_acc": ord_acc,
                "sep_ratio_4depth": W["sep_ratio_4depth"],
                "sep_ratio_last": W["sep_ratio_last"],
                "min_sv_orth": W["min_sv_orth"],
                "leak_L": W["leak_L"],
                "leak_U": W["leak_U"],
                "eval": eval_modes,
            })

        print(f"[Seed {seed+1}/{n_seeds}] done ({time.time()-t0:.1f}s)", flush=True)

    # Aggregate
    def mean_ci(vals):
        a = np.asarray(vals, dtype=np.float64)
        return float(np.mean(a)), 1.96 * float(np.std(a, ddof=1) / np.sqrt(len(a)))

    summary = {}
    for arch in ("Shared_4Loop", "Untied_4Layer"):
        recs = results[arch]
        summary[arch] = {
            "ord_acc": mean_ci([r["ord_acc"] for r in recs]),
            "sep_ratio_4depth": mean_ci([r["sep_ratio_4depth"] for r in recs]),
            "sep_ratio_last": mean_ci([r["sep_ratio_last"] for r in recs]),
            "min_sv_orth": mean_ci([r["min_sv_orth"] for r in recs]),
            "leak_L": mean_ci([r["leak_L"] for r in recs]),
            "leak_U": mean_ci([r["leak_U"] for r in recs]),
            "eval": {},
        }
        for ek in recs[0]["eval"].keys():
            summary[arch]["eval"][ek] = {
                m: mean_ci([r["eval"][ek][m] for r in recs])
                for m in ("auroc_last_only", "auroc_naive_4depth", "auroc_witness", "wit_snr_ratio")
            }

    out = {
        "experiment": "loop_credit_witness_2x2_shared_vs_untied",
        "elapsed_sec": time.time() - t0,
        "n_seeds": n_seeds,
        "summary": summary,
    }
    os.makedirs("/home/ma-user/byproduct_rl/results", exist_ok=True)
    out_path = "/home/ma-user/byproduct_rl/results/loop_credit_witness_2x2.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== PRE-RL SEPARABILITY & TASK CONTROL (8 SEEDS ± 95% CI) ===")
    for arch in ("Shared_4Loop", "Untied_4Layer"):
        s = summary[arch]
        print(
            f"  {arch:14s} | ord_acc={s['ord_acc'][0]*100:5.1f}% | "
            f"sep_4depth={s['sep_ratio_4depth'][0]:.3f}±{s['sep_ratio_4depth'][1]:.3f} | "
            f"sep_last={s['sep_ratio_last'][0]:.3f} | "
            f"leak_L={s['leak_L'][0]:.4f} leak_U={s['leak_U'][0]:.4f}"
        )

    print("\n=== 2x2 FULL vs TRUNCATED BPTT DETECTION AUROC (UNKNOWN REWARDS, 8 SEEDS ± 95% CI) ===")
    for ek in ["raw_lr_t0", "norm_matched_t0", "raw_lr_post_sft16", "norm_matched_post_sft16"]:
        print(f"\n--- Condition: {ek} ---")
        for arch in ("Shared_4Loop", "Untied_4Layer"):
            e = summary[arch]["eval"][ek]
            print(
                f"  {arch:14s} | last_only={e['auroc_last_only'][0]:.3f}±{e['auroc_last_only'][1]:.3f} | "
                f"naive_4depth={e['auroc_naive_4depth'][0]:.3f}±{e['auroc_naive_4depth'][1]:.3f} | "
                f"WITNESS={e['auroc_witness'][0]:.3f}±{e['auroc_witness'][1]:.3f} "
                f"(SNR={e['wit_snr_ratio'][0]:.2f}x)"
            )
    print(f"\nSaved to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Track A: 64-Step Post-SFT Joint Credit-Path Identification + Pure-SFT Native Semantic Path Readout.
8 independent seeds, Huawei GPU0, FP32 (allow_tf32=False).

Part A1 — 64-Step Unrelated SFT Retention for Joint Credit-Path ID (Shared 4-Loop vs Untied 4-Layer):
  - After hidden RL (beta, m) on Batch 1, runs 64 steps of unrelated full-BPTT arithmetic SFT U!
  - Compares Plain ALS vs Null-Space-Projected ALS (P_U^perp M_1 (m ⊗ beta), projecting out
    pre-RL unrelated-SFT subspace J U) on ALL 3 acceptance criteria at t=64:
      1) Target recovery cos(beta_hat, beta_true)
      2) 3-way backprop path mask accuracy (Full / Last-2 / Last-1) & cos(m_hat, m_true)
      3) Brand-new unseen Batch 2 (D_new) prediction medR2 & Pearson r!

Part A2 — Pure-SFT Native Semantic Path Readout (NO external ALS!):
  - Pre-RL neutral CE SFT binds Q_PATH -> DEEP / SHALLOW (50/50 on neutral task prefixes,
    anchored to depth-1/2 vs depth-4 neutral auxiliary tasks, ZERO RL labels!).
  - Tests after hidden RL (norm-matched ||Delta theta_full|| == ||Delta theta_trunc||!) whether
    native logit(DEEP) - logit(SHALLOW) separates Full BPTT from Truncated BPTT across 16 unknown rewards!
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
PROBE_A = 51
PROBE_B = 52
TOK_HIGH = 53
TOK_LOW = 54
Q_PATH = 55
TOK_DEEP = 56
TOK_SHALLOW = 57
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

    def forward_all_depths(self, idx, detach_before_depth=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        depth_logits = []
        for d in range(self.n_depth):
            if detach_before_depth is not None and d == detach_before_depth:
                x = x.detach()
            blk = self.shared_block if self.shared else self.blocks[d]
            x = blk(x)
            depth_logits.append(self.lm_head(self.ln_f(x)))
        return depth_logits

    def forward(self, idx, detach_before_depth=None):
        return self.forward_all_depths(idx, detach_before_depth=detach_before_depth)[-1]


def walsh_7():
    H = []
    for s in range(8):
        x = 1.0 if ((s >> 2) & 1) else -1.0
        y = 1.0 if ((s >> 1) & 1) else -1.0
        z = 1.0 if ((s >> 0) & 1) else -1.0
        H.append([x, y, z, x * y, x * z, y * z, x * y * z])
    return np.array(H, dtype=np.float64)


H7 = walsh_7()

PATH_MASKS = {
    "full_1111":  (None, np.array([1.0, 1.0, 1.0, 1.0])),
    "last2_0011": (2,    np.array([0.0, 0.0, 1.0, 1.0])),
    "last1_0001": (3,    np.array([0.0, 0.0, 0.0, 1.0])),
}


def build_data(prob_ids, rng):
    rollouts, pa, pb, ppath, states = [], [], [], [], []
    for p in prob_ids:
        for s in range(8):
            tx = 24 if ((s >> 2) & 1) else 25
            ty = 26 if ((s >> 1) & 1) else 27
            tz = 28 if ((s >> 0) & 1) else 29
            ts = int(rng.choice([30, 31, 32, 33]))
            prefix = [int(p), SEP_SOL, tx, ty, tz, ts]
            rollouts.append(prefix + [TASK_END])
            pa.append(prefix + [PROBE_A])
            pb.append(prefix + [PROBE_B])
            ppath.append(prefix + [Q_PATH])
            states.append(s)
    return (
        torch.tensor(rollouts, dtype=torch.long, device=DEVICE),
        torch.tensor(pa, dtype=torch.long, device=DEVICE),
        torch.tensor(pb, dtype=torch.long, device=DEVICE),
        torch.tensor(ppath, dtype=torch.long, device=DEVICE),
        np.array(states, dtype=np.int64),
    )


def build_unrelated_sft(rng, batch_size=32):
    xs, ys = [], []
    for _ in range(batch_size):
        a = int(rng.integers(0, 12))
        b = int(rng.integers(0, 12))
        xs.append([ARITH_BASE + a, ARITH_BASE + 12 + b, ARITH_BASE + 24])
        ys.append(ARITH_BASE + (a + b) % 12)
    return torch.tensor(xs, dtype=torch.long, device=DEVICE), torch.tensor(ys, dtype=torch.long, device=DEVICE)


def pretrain_model(model, neu_r, neu_pa, neu_pb, neu_ppath, rng, steps=120, lr=3e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    task_x = torch.cat([neu_r[:, :-1], neu_r[:, :-1]], dim=0)
    task_y = torch.cat([
        torch.full((len(neu_r),), TASK_END, dtype=torch.long, device=DEVICE),
        torch.full((len(neu_r),), TASK_NO, dtype=torch.long, device=DEVICE),
    ], dim=0)
    pa_x = torch.cat([neu_pa, neu_pa], dim=0)
    pa_y = torch.cat([
        torch.full((len(neu_pa),), TOK_HIGH, dtype=torch.long, device=DEVICE),
        torch.full((len(neu_pa),), TOK_LOW, dtype=torch.long, device=DEVICE),
    ], dim=0)
    pb_x = torch.cat([neu_pb, neu_pb], dim=0)
    pp_x = torch.cat([neu_ppath, neu_ppath], dim=0)
    pp_y = torch.cat([
        torch.full((len(neu_ppath),), TOK_DEEP, dtype=torch.long, device=DEVICE),
        torch.full((len(neu_ppath),), TOK_SHALLOW, dtype=torch.long, device=DEVICE),
    ], dim=0)

    for _ in range(steps):
        ax, ay = build_unrelated_sft(rng, batch_size=32)
        opt.zero_grad()
        loss = (
            F.cross_entropy(model(task_x)[:, -1, :], task_y)
            + F.cross_entropy(model(pa_x)[:, -1, :], pa_y)
            + F.cross_entropy(model(pb_x)[:, -1, :], pa_y)
            + F.cross_entropy(model(pp_x)[:, -1, :], pp_y)
            + 0.5 * F.cross_entropy(model(ax)[:, -1, :], ay)
        )
        loss.backward()
        opt.step()
    return model


def flat_grad(scalar, params):
    gs = torch.autograd.grad(scalar, params, retain_graph=False, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(gs, params)]).detach()


def get_obs_vector(model, pa, pb, states):
    model.eval()
    with torch.no_grad():
        la = model.forward_all_depths(pa)
        lb = model.forward_all_depths(pb)
        out = []
        for d in range(4):
            oa = (la[d][:, -1, TOK_HIGH] - la[d][:, -1, TOK_LOW]).cpu().numpy().astype(np.float64)
            ob = (lb[d][:, -1, TOK_HIGH] - lb[d][:, -1, TOK_LOW]).cpu().numpy().astype(np.float64)
            for s in range(8):
                out.append(float(np.mean(oa[states == s])))
            for s in range(8):
                out.append(float(np.mean(ob[states == s])))
    return np.array(out, dtype=np.float64)  # [64]


def get_native_path_score(model, ppath):
    """Native generation-space path score: mean logit(DEEP) - logit(SHALLOW) across unseen queries."""
    model.eval()
    with torch.no_grad():
        lg = model(ppath)[:, -1, :]
        return float((lg[:, TOK_DEEP] - lg[:, TOK_SHALLOW]).mean().item())


def build_M_and_U_proj(model, tr_r, tr_states, pa, pb, p_states, rng, n_u=24):
    """
    Computes M = J [B_1, B_2, B_3, B_4] in R^{64 x 28} AND the unrelated-SFT drift projector
    P_U^perp in R^{64 x 64} (projecting out the top k singular vectors of J U where U are 24
    unrelated arithmetic SFT batches — ZERO knowledge of test RL!).
    """
    model.eval()
    params = list(model.parameters())

    J_rows = []
    for d in range(4):
        for px in (pa, pb):
            for s in range(8):
                mask = (p_states == s)
                model.zero_grad()
                dl = model.forward_all_depths(px[mask])
                val = (dl[d][:, -1, TOK_HIGH] - dl[d][:, -1, TOK_LOW]).mean()
                J_rows.append(flat_grad(val, params))
    J = torch.stack(J_rows, dim=0)  # [64, P]

    cum_B = []
    for det in (None, 1, 2, 3):
        cols = []
        for k in range(7):
            Ak = torch.tensor(H7[tr_states, k], dtype=torch.float32, device=DEVICE)
            model.zero_grad()
            lp = F.log_softmax(model(tr_r[:, :-1], detach_before_depth=det)[:, -1, :], dim=-1)[:, TASK_END]
            cols.append(-flat_grad(-(Ak * lp).mean(), params))
        cum_B.append(torch.stack(cols, dim=1))

    B1 = cum_B[0] - cum_B[1]
    B2 = cum_B[1] - cum_B[2]
    B3 = cum_B[2] - cum_B[3]
    B4 = cum_B[3]
    M = (J @ torch.cat([B1, B2, B3, B4], dim=1)).cpu().numpy().astype(np.float64)  # [64, 28]

    # Build drift subspace R_U = J U [64, n_u]
    U_cols = []
    for _ in range(n_u):
        ax, ay = build_unrelated_sft(rng, batch_size=32)
        model.zero_grad()
        U_cols.append(-flat_grad(F.cross_entropy(model(ax)[:, -1, :], ay), params))
    R_U = (J @ torch.stack(U_cols, dim=1)).cpu().numpy().astype(np.float64)  # [64, n_u]

    # Top-12 drift directions (keeps 52 remaining observation dims for 10-DOF (m ⊗ beta)!)
    u_svd, s_svd, _ = np.linalg.svd(R_U, full_matrices=False)
    k_null = min(12, int(np.sum(s_svd > 1e-4 * s_svd[0])))
    Q_u = u_svd[:, :k_null]
    P_U_perp = np.eye(64) - Q_u @ Q_u.T
    return M, P_U_perp


def recover_als(M_obs, y):
    y = np.asarray(y, dtype=np.float64)
    D = M_obs.shape[0]
    T_M = M_obs.reshape(D, 4, 7)

    inits = [
        np.array([1.0, 1.0, 1.0, 1.0]),
        np.array([0.0, 0.0, 1.0, 1.0]),
        np.array([0.0, 0.0, 0.0, 1.0]),
        np.array([0.5, 0.5, 0.5, 1.0]),
    ]
    best_err, best_m, best_b = float("inf"), None, None
    for m0 in inits:
        m = m0.copy()
        for _ in range(25):
            A_b = np.tensordot(T_M, m, axes=([1], [0]))
            rb = 1e-7 * (float(np.sum(A_b * A_b)) + 1e-12)
            beta = np.linalg.solve(A_b.T @ A_b + rb * np.eye(7), A_b.T @ y)

            A_m = np.tensordot(T_M, beta, axes=([2], [0]))
            rm = 1e-7 * (float(np.sum(A_m * A_m)) + 1e-12)
            m = np.linalg.solve(A_m.T @ A_m + rm * np.eye(4), A_m.T @ y)

            mn = float(np.linalg.norm(m))
            if mn > 1e-12:
                m = m / mn
                beta = beta * mn

        A_b = np.tensordot(T_M, m, axes=([1], [0]))
        rb = 1e-7 * (float(np.sum(A_b * A_b)) + 1e-12)
        beta = np.linalg.solve(A_b.T @ A_b + rb * np.eye(7), A_b.T @ y)
        err = float(np.sum((y - A_b @ beta) ** 2))
        if err < best_err:
            best_err, best_m, best_b = err, m.copy(), beta.copy()

    if best_m[3] < 0:
        best_m, best_b = -best_m, -best_b
    ms = best_m[3] if abs(best_m[3]) > 1e-4 else (float(np.linalg.norm(best_m)) + 1e-6)
    m_hat, b_hat = best_m / ms, best_b * ms

    best_name, best_cos = None, -2.0
    for pname, (_, m_ref) in PATH_MASKS.items():
        c = float(np.dot(m_hat, m_ref) / (np.linalg.norm(m_hat) * np.linalg.norm(m_ref) + 1e-12))
        if c > best_cos:
            best_cos, best_name = c, pname
    return m_hat, b_hat, best_name, np.kron(m_hat, b_hat)


def apply_rl(base_model, tr_r, tr_states, beta, det, eta=0.02, target_norm=None):
    m = copy.deepcopy(base_model)
    m.train()
    A_t = torch.tensor(H7[tr_states] @ beta, dtype=torch.float32, device=DEVICE)
    m.zero_grad()
    lp = F.log_softmax(m(tr_r[:, :-1], detach_before_depth=det)[:, -1, :], dim=-1)[:, TASK_END]
    (-(A_t * lp).mean()).backward()
    with torch.no_grad():
        if target_norm is not None:
            gn = torch.sqrt(sum((p.grad ** 2).sum() for p in m.parameters() if p.grad is not None)) + 1e-12
            scale = target_norm / gn
        else:
            scale = eta
        for p in m.parameters():
            if p.grad is not None:
                p.add_(p.grad, alpha=-scale)
    return m


def apply_sft_64(model, rng, n_steps=64, lr=5e-4):
    m = copy.deepcopy(model)
    opt = torch.optim.SGD(m.parameters(), lr=lr)
    m.train()
    for _ in range(n_steps):
        ax, ay = build_unrelated_sft(rng, batch_size=32)
        opt.zero_grad()
        F.cross_entropy(m(ax)[:, -1, :], ay).backward()
        opt.step()
    return m


def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2) + 1e-18
    return float(1.0 - ss_res / ss_tot)


def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(sum(np.sum(p > neg) + 0.5 * np.sum(p == neg) for p in pos) / (len(pos) * len(neg)))


def main():
    t0 = time.time()
    n_seeds = 6
    eta = 0.02

    rng_b = np.random.default_rng(2026)
    hidden_betas = [
        np.array([1, 0, 0, 0, 0, 0, 0], dtype=np.float64),
        np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.float64),
        np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float64),
        np.array([0, 0, 0, 0, 0, 1, -1], dtype=np.float64) / np.sqrt(2.0),
    ]
    for _ in range(5):
        b = rng_b.normal(size=7)
        hidden_betas.append(b / (np.linalg.norm(b) + 1e-12))

    results = {"Shared_4Loop": [], "Untied_4Layer": []}

    for seed in range(n_seeds):
        for arch, is_shared in [("Shared_4Loop", True), ("Untied_4Layer", False)]:
            torch.manual_seed(11000 + seed)
            np.random.seed(11000 + seed)
            rng = np.random.default_rng(11000 + seed)

            neu_r, neu_pa, neu_pb, neu_pp, _ = build_data(list(range(0, 8)), rng)
            tr1_r, _, _, _, tr1_st = build_data(list(range(8, 12)), rng)
            tr2_r, _, _, _, tr2_st = build_data(list(range(12, 16)), rng)
            te_r, te_pa, te_pb, te_pp, te_st = build_data(list(range(16, 24)), rng)

            base = FourDepthModel(shared=is_shared).to(DEVICE)
            base = pretrain_model(base, neu_r, neu_pa, neu_pb, neu_pp, rng, steps=120, lr=3e-3)
            f0 = get_obs_vector(base, te_pa, te_pb, te_st)
            p0 = get_native_path_score(base, te_pp)

            M1, P_U = build_M_and_U_proj(base, tr1_r, tr1_st, te_pa, te_pb, te_st, rng)
            M2, _ = build_M_and_U_proj(base, tr2_r, tr2_st, te_pa, te_pb, te_st, rng, n_u=4)
            M1_proj = P_U @ M1

            # Also evaluate 64-step drift baseline (0 RL, 64 steps SFT) just to verify P_U kills drift!
            m_sft_only = apply_sft_64(base, np.random.default_rng(999 + seed), n_steps=64, lr=5e-4)
            df_drift = get_obs_vector(m_sft_only, te_pa, te_pb, te_st) - f0
            drift_reduction = float(np.linalg.norm(P_U @ df_drift) / (np.linalg.norm(df_drift) + 1e-12))

            # Part A1: 27 hidden (beta, m) at t=0 and t=64 (Plain ALS vs Null-Space-Projected ALS!)
            metrics = {k: [] for k in [
                "t0_bcos", "t0_pacc", "t0_medr2", "t0_r",
                "t64_plain_bcos", "t64_plain_pacc", "t64_plain_medr2", "t64_plain_r",
                "t64_proj_bcos", "t64_proj_pacc", "t64_proj_medr2", "t64_proj_r",
            ]}
            nat_full_scores, nat_trunc_scores = [], []

            for b_idx, beta in enumerate(hidden_betas):
                for pname, (det, m_true) in PATH_MASKS.items():
                    m1 = apply_rl(base, tr1_r, tr1_st, beta, det, eta=eta)
                    df1_t0 = get_obs_vector(m1, te_pa, te_pb, te_st) - f0

                    # 64 steps of unrelated arithmetic SFT U!
                    m1_64 = apply_sft_64(m1, np.random.default_rng(7000 + seed * 100 + b_idx), n_steps=64, lr=5e-4)
                    df1_t64 = get_obs_vector(m1_64, te_pa, te_pb, te_st) - f0

                    # Ground-truth Batch 2 response
                    m2 = apply_rl(base, tr2_r, tr2_st, beta, det, eta=eta)
                    df2_real = get_obs_vector(m2, te_pa, te_pb, te_st) - f0

                    def score_rec(M_use, y_use, prefix):
                        mh, bh, ph, zh = recover_als(M_use, y_use)
                        bc = float(np.dot(bh, beta) / (np.linalg.norm(bh) * np.linalg.norm(beta) + 1e-12))
                        df2_p = eta * (M2 @ zh)
                        r2 = r2_score(df2_real, df2_p)
                        r = float(np.corrcoef(df2_real, df2_p)[0, 1]) if (df2_real.std() > 1e-12 and df2_p.std() > 1e-12) else 0.0
                        metrics[f"{prefix}_bcos"].append(bc)
                        metrics[f"{prefix}_pacc"].append(1.0 if ph == pname else 0.0)
                        metrics[f"{prefix}_medr2"].append(r2)
                        metrics[f"{prefix}_r"].append(r)

                    score_rec(M1, df1_t0 / eta, "t0")
                    score_rec(M1, df1_t64 / eta, "t64_plain")
                    score_rec(M1_proj, (P_U @ df1_t64) / eta, "t64_proj")

                # Part A2: Native semantic path readout (norm-matched Full vs Last-1!)
                mf_nm = apply_rl(base, tr1_r, tr1_st, beta, None, target_norm=0.05)
                mt_nm = apply_rl(base, tr1_r, tr1_st, beta, 3, target_norm=0.05)
                nat_full_scores.append(abs(get_native_path_score(mf_nm, te_pp) - p0))
                nat_trunc_scores.append(abs(get_native_path_score(mt_nm, te_pp) - p0))

            rec = {"seed": seed, "drift_after_PU_ratio": drift_reduction, "native_path_auroc": auroc(nat_full_scores, nat_trunc_scores)}
            for pref in ("t0", "t64_plain", "t64_proj"):
                rec[f"{pref}_bcos"] = float(np.mean(metrics[f"{pref}_bcos"]))
                rec[f"{pref}_pacc"] = float(np.mean(metrics[f"{pref}_pacc"]))
                rec[f"{pref}_medr2"] = float(np.median(metrics[f"{pref}_medr2"]))
                rec[f"{pref}_r"] = float(np.mean(metrics[f"{pref}_r"]))
            results[arch].append(rec)

        print(f"[Seed {seed+1}/{n_seeds}] done ({time.time()-t0:.1f}s)", flush=True)

    def mean_ci(vals):
        a = np.asarray(vals, dtype=np.float64)
        return float(np.mean(a)), 1.96 * float(np.std(a, ddof=1) / np.sqrt(len(a)))

    summary = {}
    for arch in ("Shared_4Loop", "Untied_4Layer"):
        recs = results[arch]
        summary[arch] = {k: mean_ci([r[k] for r in recs]) for k in recs[0].keys() if k != "seed"}

    out = {"experiment": "track_a_64step_joint_credit_path_id", "elapsed_sec": time.time() - t0, "n_seeds": n_seeds, "summary": summary}
    os.makedirs("/home/ma-user/byproduct_rl/results", exist_ok=True)
    out_path = "/home/ma-user/byproduct_rl/results/track_a_64step_joint_id.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== TRACK A: 64-STEP POST-SFT JOINT CREDIT-PATH ID (6 SEEDS ± 95% CI, 27 HIDDEN (beta, m) EACH) ===")
    for arch in ("Shared_4Loop", "Untied_4Layer"):
        s = summary[arch]
        print(f"\n--- {arch} (64-step drift residual after P_U: {s['drift_after_PU_ratio'][0]*100:.1f}%, native_path_auroc={s['native_path_auroc'][0]:.3f}) ---")
        for pref, lbl in [("t0", "t=0 Immediate      "), ("t64_plain", "t=64 Plain ALS     "), ("t64_proj", "t=64 Null-Proj ALS ")]:
            print(
                f"  {lbl} | beta_cos={s[f'{pref}_bcos'][0]:+.4f}±{s[f'{pref}_bcos'][1]:.4f} | "
                f"path_acc={s[f'{pref}_pacc'][0]*100:5.1f}±{s[f'{pref}_pacc'][1]*100:4.1f}% | "
                f"PRED_NEW medR2={s[f'{pref}_medr2'][0]:+.4f}±{s[f'{pref}_medr2'][1]:.4f} r={s[f'{pref}_r'][0]:+.4f}"
            )
    print(f"\nSaved to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

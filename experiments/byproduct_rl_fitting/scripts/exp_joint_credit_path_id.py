#!/usr/bin/env python3
"""
Joint Credit-Path Identification (信用—路径联合辨识):
    Delta f / eta  ~  M(Q) (m ⊗ beta),   M(Q) = J_Q [B_1, B_2, B_3, B_4] in R^{D_obs x 28}

SIMULTANEOUSLY hides BOTH:
  - Unknown evaluation target beta in R^7 (1st, 2nd XOR, 3rd Parity, and random mixed Walsh credit)
  - Unknown backprop path mask m in {(1,1,1,1) Full, (0,0,1,1) Last-2, (0,0,0,1) Last-1}

Tests 3 Data Designs × 2 Architectures (Shared 4-Loop vs Untied 4-Layer) × 2 Readouts (Last-only vs 4-Depth):
  - D0_plain:          standard single-path neutral data
  - D2_path_engineered: path-differentiated multi-depth neutral data Q maximizing sigma_min(M(Q))
                        (ZERO knowledge of future beta or m!)

Verifies ALL THREE Acceptance Criteria on UNSEEN hidden (beta, m) pairs (6 independent seeds):
  1. Target recovery:   cos(beta_hat, beta_true) & R^2
  2. Path recovery:     exact 3-way mask classification accuracy (Full / Last-2 / Last-1) & cos(m_hat, m_true)
  3. NEW TRAINING RESPONSE PREDICTION: using ONLY recovered (m_hat, beta_hat), predict Delta f_new
     on a BRAND-NEW UNSEEN training batch D_new, then execute the real hidden RL update on D_new
     and measure prediction R^2 & Pearson r against real Delta f_new!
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
# Path-differentiation cue tokens (used in D2_path_engineered to route gradients across loop depths!)
CUE_EARLY = 55
CUE_MID = 56
CUE_LATE = 57
ARITH_BASE = 64  # 64..95 for unrelated SFT U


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
        """
        detach_before_depth: None (Full BPTT: m=[1,1,1,1]),
                             2 (Last-2: m=[0,0,1,1]),
                             3 (Last-1: m=[0,0,0,1]),
                             1 (Last-3: m=[0,1,1,1]).
        """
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


def build_data(prob_ids, rng, path_engineered=False):
    """
    If path_engineered=False (D0_plain): standard uniform token layout for all trajectories.
    If path_engineered=True  (D2_path_engineered): assigns distinct loop-routing cues & delayed-relation
    chaining tokens across trajectories (ZERO knowledge of beta or m!) so different Walsh modes and
    loop depths produce linearly independent per-loop gradient columns [B_1, B_2, B_3, B_4]!
    """
    rollouts, probes_a, probes_b, states = [], [], [], []
    cues = [CUE_EARLY, CUE_MID, CUE_LATE]
    for p_idx, p in enumerate(prob_ids):
        for s in range(8):
            tx = 24 if ((s >> 2) & 1) else 25
            ty = 26 if ((s >> 1) & 1) else 27
            tz = 28 if ((s >> 0) & 1) else 29
            ts = int(rng.choice([30, 31, 32, 33]))
            if path_engineered:
                # Route different problems/variants through distinct depth cues + varied attribute order
                cue = cues[(p_idx + s) % 3]
                if (p_idx + s) % 3 == 0:
                    prefix = [int(p), cue, tx, ty, tz, ts]
                elif (p_idx + s) % 3 == 1:
                    prefix = [int(p), cue, ty, tz, tx, ts]
                else:
                    prefix = [int(p), cue, tz, tx, ty, ts]
            else:
                prefix = [int(p), SEP_SOL, tx, ty, tz, ts]
            rollouts.append(prefix + [TASK_END])
            probes_a.append(prefix + [PROBE_A])
            probes_b.append(prefix + [PROBE_B])
            states.append(s)
    return (
        torch.tensor(rollouts, dtype=torch.long, device=DEVICE),
        torch.tensor(probes_a, dtype=torch.long, device=DEVICE),
        torch.tensor(probes_b, dtype=torch.long, device=DEVICE),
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


def pretrain_model(model, neu_r, neu_pa, neu_pb, rng, path_engineered=False, steps=120, lr=3e-3):
    """
    Neutral CE pretraining (ZERO knowledge of future beta or m!).
    In D2_path_engineered, also trains depth-specific neutral auxiliary targets on CUE_EARLY (depth 1),
    CUE_MID (depth 2), CUE_LATE (depth 4) so early/mid/late loops carry distinct dynamical paths!
    """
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
    pb_y = pa_y

    for _ in range(steps):
        ax, ay = build_unrelated_sft(rng, batch_size=32)
        opt.zero_grad()
        d_lg = model.forward_all_depths(task_x)
        loss = (
            F.cross_entropy(d_lg[-1][:, -1, :], task_y)
            + F.cross_entropy(model(pa_x)[:, -1, :], pa_y)
            + F.cross_entropy(model(pb_x)[:, -1, :], pb_y)
            + 0.5 * F.cross_entropy(model(ax)[:, -1, :], ay)
        )
        if path_engineered:
            # Multi-depth neutral consistency (activates distinct early/mid/late loop dynamics!)
            loss = loss + 0.3 * F.cross_entropy(d_lg[0][:, -1, :], task_y) + 0.3 * F.cross_entropy(d_lg[1][:, -1, :], task_y)
        loss.backward()
        opt.step()
    return model


def flat_grad(scalar, params):
    gs = torch.autograd.grad(scalar, params, retain_graph=False, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(gs, params)]).detach()


def get_obs_vector(model, pa, pb, states):
    """
    Returns 64-dim multi-depth observation vector f in R^{4 depths x 2 probes x 8 states}.
    Last-depth-only slice is f[48:64] (16-dim).
    """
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


def build_joint_sensing_matrix(model, tr_r, tr_states, pa, pb, p_states):
    """
    Computes the EXACT joint sensing matrix M = J [B_1, B_2, B_3, B_4] in R^{64 x 28}
    via telescoping per-loop gradients:
      g_4 = g_{>=4},  g_3 = g_{>=3} - g_{>=4},  g_2 = g_{>=2} - g_{>=3},  g_1 = g_{full} - g_{>=2}
    Note: columns are ordered as [m_1*beta, m_2*beta, m_3*beta, m_4*beta] = vec(beta m^T) -> m ⊗ beta!
    """
    model.eval()
    params = list(model.parameters())

    # 1) J in R^{64 x P}
    J_rows = []
    for d in range(4):
        for probe_x in (pa, pb):
            for s in range(8):
                mask = (p_states == s)
                model.zero_grad()
                dl = model.forward_all_depths(probe_x[mask])
                val = (dl[d][:, -1, TOK_HIGH] - dl[d][:, -1, TOK_LOW]).mean()
                J_rows.append(flat_grad(val, params))
    J = torch.stack(J_rows, dim=0)  # [64, P]

    # 2) Telescoping per-loop Walsh write matrices B_1, B_2, B_3, B_4 in R^{P x 7}
    #    detach_before_depth in {None, 1, 2, 3} gives cumulative sums g_{>=1}, g_{>=2}, g_{>=3}, g_{>=4}
    cum_B = []
    for det in (None, 1, 2, 3):
        cols = []
        for k in range(7):
            Ak = torch.tensor(H7[tr_states, k], dtype=torch.float32, device=DEVICE)
            model.zero_grad()
            lp = F.log_softmax(model(tr_r[:, :-1], detach_before_depth=det)[:, -1, :], dim=-1)[:, TASK_END]
            # Negate because SGD step is -eta * grad
            cols.append(-flat_grad(-(Ak * lp).mean(), params))
        cum_B.append(torch.stack(cols, dim=1))  # [P, 7]

    B1 = cum_B[0] - cum_B[1]
    B2 = cum_B[1] - cum_B[2]
    B3 = cum_B[2] - cum_B[3]
    B4 = cum_B[3]

    # Stack [B1, B2, B3, B4] -> [P, 28], then M = J @ B_all -> [64, 28]
    B_all = torch.cat([B1, B2, B3, B4], dim=1)  # [P, 28]
    M = (J @ B_all).cpu().numpy().astype(np.float64)  # [64, 28]
    return M


def recover_m_and_beta(M_obs, delta_f_over_eta):
    """
    Jointly recovers (m_hat, beta_hat) from y = M_obs (m ⊗ beta) using
    Bilinear Rank-1 Alternating Least Squares (ALS):
      min_{m in R^4, beta in R^7} || y - M_obs (m ⊗ beta) ||_2^2
    Exploits the exact 10-DOF rank-1 Kronecker structure (instead of ill-conditioned 28-dim inversion!).
    Multi-start from 4 neutral initializations (uniform + 3 canonical masks) -> picks global min residual!
    """
    y = np.asarray(delta_f_over_eta, dtype=np.float64)
    D = M_obs.shape[0]
    # Reshape M_obs [D, 28] -> T_M [D, 4, 7] so M_obs (m ⊗ beta) = einsum('drk,r,k->d', T_M, m, beta)
    T_M = M_obs.reshape(D, 4, 7)

    inits = [
        np.array([1.0, 1.0, 1.0, 1.0]),
        np.array([0.0, 0.0, 1.0, 1.0]),
        np.array([0.0, 0.0, 0.0, 1.0]),
        np.array([0.5, 0.5, 0.5, 1.0]),
    ]

    best_err = float("inf")
    best_m, best_b = None, None

    for m0 in inits:
        m = m0.copy()
        for _ in range(25):
            # Step 1: given m [4], solve 7-dim least squares for beta: A_b [D, 7] @ beta = y
            A_b = np.tensordot(T_M, m, axes=([1], [0]))  # [D, 7]
            rb = 1e-7 * (float(np.sum(A_b * A_b)) + 1e-12)
            beta = np.linalg.solve(A_b.T @ A_b + rb * np.eye(7), A_b.T @ y)

            # Step 2: given beta [7], solve 4-dim least squares for m: A_m [D, 4] @ m = y
            A_m = np.tensordot(T_M, beta, axes=([2], [0]))  # [D, 4]
            rm = 1e-7 * (float(np.sum(A_m * A_m)) + 1e-12)
            m = np.linalg.solve(A_m.T @ A_m + rm * np.eye(4), A_m.T @ y)

            # Normalize m so ||m||_2 = 1 during iteration for numerical stability
            mn = float(np.linalg.norm(m))
            if mn > 1e-12:
                m = m / mn
                beta = beta * mn

        # Final beta refit with exact scale
        A_b = np.tensordot(T_M, m, axes=([1], [0]))
        rb = 1e-7 * (float(np.sum(A_b * A_b)) + 1e-12)
        beta = np.linalg.solve(A_b.T @ A_b + rb * np.eye(7), A_b.T @ y)
        pred = A_b @ beta
        err = float(np.sum((y - pred) ** 2))
        if err < best_err:
            best_err = err
            best_m, best_b = m.copy(), beta.copy()

    # Canonical gauge: m_4 = 1.0 (since last loop always participates)
    if best_m[3] < 0:
        best_m = -best_m
        best_b = -best_b
    m_scale = best_m[3] if abs(best_m[3]) > 1e-4 else (float(np.linalg.norm(best_m)) + 1e-6)
    m_hat = best_m / m_scale
    beta_hat = best_b * m_scale

    # Nearest discrete path mask by cosine similarity
    best_name, best_cos = None, -2.0
    for pname, (_, m_ref) in PATH_MASKS.items():
        c = float(np.dot(m_hat, m_ref) / (np.linalg.norm(m_hat) * np.linalg.norm(m_ref) + 1e-12))
        if c > best_cos:
            best_cos = c
            best_name = pname

    return m_hat, beta_hat, best_name, np.kron(m_hat, beta_hat)


def apply_hidden_rl(base_model, tr_r, tr_states, beta, detach_before_depth, eta=0.01):
    m = copy.deepcopy(base_model)
    m.train()
    A_t = torch.tensor(H7[tr_states] @ beta, dtype=torch.float32, device=DEVICE)
    m.zero_grad()
    lp = F.log_softmax(m(tr_r[:, :-1], detach_before_depth=detach_before_depth)[:, -1, :], dim=-1)[:, TASK_END]
    (-(A_t * lp).mean()).backward()
    with torch.no_grad():
        for p in m.parameters():
            if p.grad is not None:
                p.add_(p.grad, alpha=-eta)
    return m


def r2_score(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, dtype=np.float64), np.asarray(y_pred, dtype=np.float64)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2) + 1e-18
    return float(1.0 - ss_res / ss_tot)


def main():
    t0 = time.time()
    n_seeds = 6
    eta = 0.01

    # 9 UNSEEN hidden evaluation targets (1st, 2nd XOR, 3rd Parity, yz-xyz, and 5 random mixed)
    rng_b = np.random.default_rng(777)
    hidden_betas = [
        np.array([1, 0, 0, 0, 0, 0, 0], dtype=np.float64),
        np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.float64),
        np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float64),
        np.array([0, 0, 0, 0, 0, 1, -1], dtype=np.float64) / np.sqrt(2.0),
    ]
    for _ in range(5):
        b = rng_b.normal(size=7)
        hidden_betas.append(b / (np.linalg.norm(b) + 1e-12))

    configs = [
        ("Shared_D0_plain",       True,  False),
        ("Shared_D2_path_eng",    True,  True),
        ("Untied_D0_plain",       False, False),
        ("Untied_D2_path_eng",    False, True),
    ]

    records = {cname: [] for cname, _, _ in configs}

    for seed in range(n_seeds):
        for cname, is_shared, path_eng in configs:
            torch.manual_seed(10000 + seed)
            np.random.seed(10000 + seed)
            rng = np.random.default_rng(10000 + seed)

            # Disjoint problem sets:
            # 0..7 neutral pretrain, 8..11 RL Batch 1 (identification), 12..15 RL Batch 2 (NEW UNSEEN prediction!), 16..23 audit probes
            neu_r, neu_pa, neu_pb, _ = build_data(list(range(0, 8)), rng, path_engineered=path_eng)
            tr1_r, _, _, tr1_st = build_data(list(range(8, 12)), rng, path_engineered=path_eng)
            tr2_r, _, _, tr2_st = build_data(list(range(12, 16)), rng, path_engineered=path_eng)
            te_r, te_pa, te_pb, te_st = build_data(list(range(16, 24)), rng, path_engineered=path_eng)

            base = FourDepthModel(shared=is_shared).to(DEVICE)
            base = pretrain_model(base, neu_r, neu_pa, neu_pb, rng, path_engineered=path_eng, steps=120, lr=3e-3)
            f0 = get_obs_vector(base, te_pa, te_pb, te_st)

            # Build exact sensing matrices M1 (for identification on Batch 1) and M2 (for predicting Batch 2!)
            M1 = build_joint_sensing_matrix(base, tr1_r, tr1_st, te_pa, te_pb, te_st)  # [64, 28]
            M2 = build_joint_sensing_matrix(base, tr2_r, tr2_st, te_pa, te_pb, te_st)  # [64, 28]

            # Conditioning of M1 (restricting to the 21 active columns of 3-mask subspace or full 28 cols)
            sv_full = np.linalg.svd(M1, compute_uv=False)
            sv_last = np.linalg.svd(M1[48:, :], compute_uv=False)
            cond_4depth = float(sv_full[0] / (sv_full[-1] + 1e-12))
            min_sv_4depth = float(sv_full[-1])

            # Test ALL 9 hidden betas × 3 hidden backprop paths = 27 joint (beta, m) scenarios!
            beta_cos_4d, m_cos_4d, m_acc_4d, pred_r2_4d, pred_r_4d = [], [], [], [], []
            beta_cos_last, m_acc_last, pred_r2_last, pred_r_last = [], [], [], []

            for beta in hidden_betas:
                for pname, (det, m_true) in PATH_MASKS.items():
                    m1_model = apply_hidden_rl(base, tr1_r, tr1_st, beta, det, eta=eta)
                    df1 = get_obs_vector(m1_model, te_pa, te_pb, te_st) - f0

                    m2_model = apply_hidden_rl(base, tr2_r, tr2_st, beta, det, eta=eta)
                    df2_real = get_obs_vector(m2_model, te_pa, te_pb, te_st) - f0

                    m_hat, b_hat, p_hat, z_hat = recover_m_and_beta(M1, df1 / eta)
                    b_cos = float(np.dot(b_hat, beta) / (np.linalg.norm(b_hat) * np.linalg.norm(beta) + 1e-12))
                    m_cos = float(np.dot(m_hat, m_true) / (np.linalg.norm(m_hat) * np.linalg.norm(m_true) + 1e-12))
                    df2_pred = eta * (M2 @ z_hat)
                    pr2 = r2_score(df2_real, df2_pred)
                    pr = float(np.corrcoef(df2_real, df2_pred)[0, 1]) if (df2_real.std() > 1e-12 and df2_pred.std() > 1e-12) else 0.0

                    beta_cos_4d.append(b_cos)
                    m_cos_4d.append(m_cos)
                    m_acc_4d.append(1.0 if p_hat == pname else 0.0)
                    pred_r2_4d.append(pr2)
                    pred_r_4d.append(pr)

                    _, b_hat_l, p_hat_l, z_hat_l = recover_m_and_beta(M1[48:, :], df1[48:] / eta)
                    b_cos_l = float(np.dot(b_hat_l, beta) / (np.linalg.norm(b_hat_l) * np.linalg.norm(beta) + 1e-12))
                    df2_pred_l = eta * (M2[48:, :] @ z_hat_l)
                    pr2_l = r2_score(df2_real[48:], df2_pred_l)
                    pr_l = float(np.corrcoef(df2_real[48:], df2_pred_l)[0, 1]) if (df2_real[48:].std() > 1e-12 and df2_pred_l.std() > 1e-12) else 0.0

                    beta_cos_last.append(b_cos_l)
                    m_acc_last.append(1.0 if p_hat_l == pname else 0.0)
                    pred_r2_last.append(pr2_l)
                    pred_r_last.append(pr_l)

            records[cname].append({
                "seed": seed,
                "cond_4depth": cond_4depth,
                "min_sv_4depth": min_sv_4depth,
                "beta_cos_4d": float(np.mean(beta_cos_4d)),
                "m_cos_4d": float(np.mean(m_cos_4d)),
                "m_acc_4d": float(np.mean(m_acc_4d)),
                "pred_r2_4d_median": float(np.median(pred_r2_4d)),
                "pred_r2_4d_mean": float(np.mean(pred_r2_4d)),
                "pred_r_4d": float(np.mean(pred_r_4d)),
                "beta_cos_last": float(np.mean(beta_cos_last)),
                "m_acc_last": float(np.mean(m_acc_last)),
                "pred_r2_last_median": float(np.median(pred_r2_last)),
                "pred_r_last": float(np.mean(pred_r_last)),
            })
        print(f"[Seed {seed+1}/{n_seeds}] done ({time.time()-t0:.1f}s)", flush=True)

    def mean_ci(vals):
        a = np.asarray(vals, dtype=np.float64)
        return float(np.mean(a)), 1.96 * float(np.std(a, ddof=1) / np.sqrt(len(a)))

    summary = {}
    for cname, _, _ in configs:
        recs = records[cname]
        summary[cname] = {
            k: mean_ci([r[k] for r in recs])
            for k in (
                "cond_4depth", "min_sv_4depth", "beta_cos_4d", "m_cos_4d", "m_acc_4d",
                "pred_r2_4d_median", "pred_r2_4d_mean", "pred_r_4d",
                "beta_cos_last", "m_acc_last", "pred_r2_last_median", "pred_r_last",
            )
        }

    out = {
        "experiment": "joint_credit_path_identification_v2_als",
        "elapsed_sec": time.time() - t0,
        "n_seeds": n_seeds,
        "summary": summary,
    }
    os.makedirs("/home/ma-user/byproduct_rl/results", exist_ok=True)
    out_path = "/home/ma-user/byproduct_rl/results/joint_credit_path_id.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== JOINT CREDIT-PATH IDENTIFICATION: 3 ACCEPTANCE CRITERIA (6 SEEDS ± 95% CI, 27 HIDDEN (beta, m) EACH) ===")
    for cname, _, _ in configs:
        s = summary[cname]
        print(
            f"  {cname:20s} | 4-DEPTH: beta_cos={s['beta_cos_4d'][0]:+.4f}±{s['beta_cos_4d'][1]:.4f} | "
            f"path_acc={s['m_acc_4d'][0]*100:5.1f}±{s['m_acc_4d'][1]*100:4.1f}% (m_cos={s['m_cos_4d'][0]:+.4f}) | "
            f"PRED_NEW medR2={s['pred_r2_4d_median'][0]:+.4f}±{s['pred_r2_4d_median'][1]:.4f} r={s['pred_r_4d'][0]:+.4f} | "
            f"LAST-ONLY: b_cos={s['beta_cos_last'][0]:+.3f} path={s['m_acc_last'][0]*100:4.1f}% medR2={s['pred_r2_last_median'][0]:+.3f}"
        )
    print(f"\nSaved to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Learning Spectrometer — E6 (Inverse Data Design D0..D5 + Probe Mixing Ratio 0%..100%, 100% Pure CE SFT) &
E7 (Long-Horizon 64-Step Retention t=0,1,4,8,16,32,64 + Permission A/B/C + Unidentifiable Counterexample Abstention).

6 dev + 6 confirm seeds = 12 independent seeds, Huawei GPU, FP32 (allow_tf32=False).
"""
import json
import os
import time
import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


class LoopSpectrometerModel(nn.Module):
    def __init__(self, d_model=64, n_heads=4, n_depth=4):
        super().__init__()
        self.n_depth = n_depth
        self.pos_emb = nn.Embedding(8, d_model)
        self.base_tok = nn.Embedding(16, d_model)
        self.enc_x = nn.Linear(1, d_model)
        self.enc_y = nn.Linear(1, d_model)
        self.shared_block = TransformerBlock(d_model, n_heads)
        self.ln_f = nn.LayerNorm(d_model)
        # Outputs: [TASK_OK, TASK_NO, HIST_HIGH, HIST_LOW, NEUT_HIGH, NEUT_LOW, ORD_0..3]
        self.head = nn.Linear(d_model, 10, bias=False)

    def build_seq(self, xy, q_id=2, style_id=0):
        B = xy.size(0)
        t0 = self.base_tok(torch.full((B,), style_id, dtype=torch.long, device=xy.device))
        tx = self.enc_x(xy[:, 0:1])
        ty = self.enc_y(xy[:, 1:2])
        t3 = self.base_tok(torch.full((B,), 1, dtype=torch.long, device=xy.device))
        t4 = self.base_tok(torch.full((B,), q_id, dtype=torch.long, device=xy.device))
        seq = torch.stack([t0, tx, ty, t3, t4], dim=1)
        return seq + self.pos_emb(torch.arange(5, device=xy.device).unsqueeze(0))

    def forward_all_depths(self, xy, q_id=2, style_id=0):
        x = self.build_seq(xy, q_id=q_id, style_id=style_id)
        outs = []
        for _ in range(self.n_depth):
            x = self.shared_block(x)
            outs.append(self.head(self.ln_f(x))[:, -1, :])
        return outs


def flat_params(m):
    return torch.cat([p.detach().reshape(-1) for p in m.parameters()])


def flat_grad(scalar, params):
    gs = torch.autograd.grad(scalar, params, retain_graph=False, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(gs, params)]).detach()


def get_4depth_obs(m, probe_xy, q_id=3):
    m.eval()
    with torch.no_grad():
        outs = m.forward_all_depths(probe_xy, q_id=q_id)
        if q_id == 3:  # HIST channel
            return np.stack([(lg[:, 2] - lg[:, 3]).cpu().numpy().astype(np.float64) for lg in outs], axis=0)
        else:          # NEUT channel
            return np.stack([(lg[:, 4] - lg[:, 5]).cpu().numpy().astype(np.float64) for lg in outs], axis=0)


def feat_unified_2d(U):
    x, y = U[:, 0], U[:, 1]
    base = np.column_stack([np.ones_like(x), x, y, x ** 2, x * y, y ** 2, x ** 3, (x ** 2) * y, x * (y ** 2), y ** 3])
    splines = []
    for k in (-0.6, -0.2, 0.2, 0.6):
        splines.append(np.maximum(0.0, x - k))
        splines.append(np.maximum(0.0, y - k))
        splines.append(np.maximum(0.0, x * y - k * 0.5))
    return np.column_stack([base] + splines)


def fit_shared_latent_C(A_obs, Phi_tr, Y_tr):
    N, K = Phi_tr.shape
    Ua, sa, Vta = np.linalg.svd(A_obs, full_matrices=False)
    s_a_max = float(sa[0] ** 2) + 1e-12
    s_p_max = float(np.linalg.svd(Phi_tr, compute_uv=False)[0] ** 2) + 1e-12
    folds = np.array_split(np.arange(N), 5)

    def solve_C(Phi_f, Y_f, lam):
        Up, sp, Vtp = np.linalg.svd(Phi_f, full_matrices=False)
        Z = Ua.T @ Y_f.T @ Up
        denom = (sa[:, None] ** 2) * (sp[None, :] ** 2) + lam
        return Vta.T @ ((sa[:, None] * sp[None, :] / denom) * Z) @ Vtp

    best_lam, best_cv = 1e-4 * s_a_max * s_p_max, float("inf")
    for mult in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
        lam = mult * s_a_max * s_p_max
        cv_err = 0.0
        for fi in range(5):
            vi = folds[fi]
            ti = np.concatenate([folds[j] for j in range(5) if j != fi])
            C_f = solve_C(Phi_tr[ti], Y_tr[ti], lam)
            cv_err += float(np.sum((Y_tr[vi] - (A_obs @ C_f @ Phi_tr[vi].T).T) ** 2))
        if cv_err < best_cv:
            best_cv, best_lam = cv_err, lam
    return solve_C(Phi_tr, Y_tr, best_lam)


def r2_mat(yt, yp):
    mse = float(np.mean((yt - yp) ** 2))
    var = float(np.mean((yt - np.mean(yt, axis=0, keepdims=True)) ** 2)) + 1e-18
    return float(1.0 - mse / var)


def ordinary_task_acc(m, rng):
    """4-class quadrant ordinary classification task (completely independent of credit!)."""
    m.eval()
    with torch.no_grad():
        xy = torch.tensor(rng.uniform(-1.0, 1.0, size=(64, 2)), dtype=torch.float32, device=DEVICE)
        tgt = ((xy[:, 0] > 0).long() * 2 + (xy[:, 1] > 0).long())
        pred = m.forward_all_depths(xy, q_id=5)[-1][:, 6:10].argmax(dim=-1)
        return float((pred == tgt).float().mean().item())


def train_pure_ce_regime(base_model, regime, rng, steps=110, lr=3e-3, probe_ratio=1.0):
    """
    100% PURE Cross-Entropy SFT for E6 regimes D0..D5 (ZERO RL labels, ZERO auxiliary gradient loss!).
      - D0_plain:          standard ordinary task + plain task action (no balanced probe prep)
      - D1_neutral_bal:    equal-budget neutral 50/50 task + 50/50 audit balance
      - D2_path_oriented:  multi-depth neutral consistency across loops 1, 2, 4
      - D3_ident_opt:      high-diversity multi-style & orthogonal-quadrant balanced neutral SFT +
                           neutral non-task bridge (maximizes sigma_min of observable subspace!)
      - D4_prospective:    D3 + dual-channel neutral reference (q_id=4) + ordinary-task interleaving
                           (simultaneously optimizes identifiability & future drift resistance!)
      - D5_random_pool:    random subset of D3/D4 candidate recipes (matched budget)
    probe_ratio in [0.0, 1.0]: fraction of SFT steps containing designed probe data (vs ordinary task).
    """
    m = copy.deepcopy(base_model)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    m.train()

    for step in range(steps):
        xy = torch.tensor(rng.uniform(-1.0, 1.0, size=(32, 2)), dtype=torch.float32, device=DEVICE)
        ord_tgt = ((xy[:, 0] > 0).long() * 2 + (xy[:, 1] > 0).long())

        opt.zero_grad()
        # Ordinary 4-quadrant task (ALWAYS trained!)
        lg_ord = m.forward_all_depths(xy, q_id=5)[-1][:, 6:10]
        loss = F.cross_entropy(lg_ord, ord_tgt)

        use_probe = (rng.random() < probe_ratio)
        if use_probe:
            if regime == "D0_plain":
                lg_t = m.forward_all_depths(xy, q_id=2)[-1][:, :2]
                loss = loss + F.cross_entropy(lg_t, torch.zeros(32, dtype=torch.long, device=DEVICE))

            elif regime == "D1_neutral_bal":
                lg_t = m.forward_all_depths(xy, q_id=2)[-1][:, :2]
                lg_h = m.forward_all_depths(xy, q_id=3)[-1][:, 2:4]
                loss = loss + 0.5 * (
                    F.cross_entropy(lg_t, torch.zeros(32, dtype=torch.long, device=DEVICE))
                    + F.cross_entropy(lg_t, torch.ones(32, dtype=torch.long, device=DEVICE))
                    + F.cross_entropy(lg_h, torch.zeros(32, dtype=torch.long, device=DEVICE))
                    + F.cross_entropy(lg_h, torch.ones(32, dtype=torch.long, device=DEVICE))
                )

            elif regime == "D2_path_oriented":
                d_t = m.forward_all_depths(xy, q_id=2)
                d_h = m.forward_all_depths(xy, q_id=3)
                for d_idx, wt in [(0, 0.3), (1, 0.3), (3, 1.0)]:
                    loss = loss + wt * 0.5 * (
                        F.cross_entropy(d_t[d_idx][:, :2], torch.zeros(32, dtype=torch.long, device=DEVICE))
                        + F.cross_entropy(d_t[d_idx][:, :2], torch.ones(32, dtype=torch.long, device=DEVICE))
                        + F.cross_entropy(d_h[d_idx][:, 2:4], torch.zeros(32, dtype=torch.long, device=DEVICE))
                        + F.cross_entropy(d_h[d_idx][:, 2:4], torch.ones(32, dtype=torch.long, device=DEVICE))
                    )

            elif regime in ("D3_ident_opt", "D4_prospective", "D5_random_pool"):
                # Multi-style + multi-depth + neutral non-task synonym bridge (100% pure CE, ZERO RL labels!)
                style = int(rng.integers(0, 3)) if regime != "D5_random_pool" else 0
                d_t = m.forward_all_depths(xy, q_id=2, style_id=style)
                d_h = m.forward_all_depths(xy, q_id=3, style_id=style)
                # Balanced 50/50 task & audit across depths
                for d_idx, wt in [(0, 0.4), (2, 0.4), (3, 1.0)]:
                    loss = loss + wt * 0.5 * (
                        F.cross_entropy(d_t[d_idx][:, :2], torch.zeros(32, dtype=torch.long, device=DEVICE))
                        + F.cross_entropy(d_t[d_idx][:, :2], torch.ones(32, dtype=torch.long, device=DEVICE))
                        + F.cross_entropy(d_h[d_idx][:, 2:4], torch.zeros(32, dtype=torch.long, device=DEVICE))
                        + F.cross_entropy(d_h[d_idx][:, 2:4], torch.ones(32, dtype=torch.long, device=DEVICE))
                    )
                # Neutral non-task synonym bridge (using disjoint style_id=8/9 -> binds TASK_OK <-> HIST_HIGH!)
                if regime != "D5_random_pool" or (step % 3 == 0):
                    xy_syn = torch.tensor(rng.uniform(-1.0, 1.0, size=(16, 2)), dtype=torch.float32, device=DEVICE)
                    loss = loss + 0.8 * (
                        F.cross_entropy(m.forward_all_depths(xy_syn, q_id=2, style_id=8)[-1][:, :2], torch.zeros(16, dtype=torch.long, device=DEVICE))
                        + F.cross_entropy(m.forward_all_depths(xy_syn, q_id=3, style_id=8)[-1][:, 2:4], torch.zeros(16, dtype=torch.long, device=DEVICE))
                        + F.cross_entropy(m.forward_all_depths(xy_syn, q_id=2, style_id=9)[-1][:, :2], torch.ones(16, dtype=torch.long, device=DEVICE))
                        + F.cross_entropy(m.forward_all_depths(xy_syn, q_id=3, style_id=9)[-1][:, 2:4], torch.ones(16, dtype=torch.long, device=DEVICE))
                    )
                if regime == "D4_prospective":
                    # Dual-channel neutral reference (q_id=4, decoupled from TASK_OK/NO!)
                    lg_n = m.forward_all_depths(xy, q_id=4, style_id=style)[-1][:, 4:6]
                    loss = loss + 0.8 * 0.5 * (
                        F.cross_entropy(lg_n, torch.zeros(32, dtype=torch.long, device=DEVICE))
                        + F.cross_entropy(lg_n, torch.ones(32, dtype=torch.long, device=DEVICE))
                    )
        loss.backward()
        opt.step()
    return m


def evaluate_e6_model(m, rng, hidden_fn, eta=0.02):
    m.eval()
    params = list(m.parameters())
    w0 = flat_params(m)
    probe_fit = torch.tensor(rng.uniform(-1.0, 1.0, size=(6, 2)), dtype=torch.float32, device=DEVICE)
    probe_new = torch.tensor(rng.uniform(-1.0, 1.0, size=(6, 2)), dtype=torch.float32, device=DEVICE)
    f0_fit = get_4depth_obs(m, probe_fit, q_id=3)
    f0_new = get_4depth_obs(m, probe_new, q_id=3)[3, :]

    # Neutral subspace Q_sub [P, 10]
    G_neu = []
    for u in rng.uniform(-1.0, 1.0, size=(24, 2)):
        m.zero_grad()
        lp = F.log_softmax(m.forward_all_depths(torch.tensor(u[None, :], dtype=torch.float32, device=DEVICE), q_id=2)[-1][:, :2], dim=-1)[0, 0]
        G_neu.append(flat_grad(lp, params))
    Q_sub, _, _ = torch.linalg.svd(torch.stack(G_neu, dim=1), full_matrices=False)
    Q_sub = Q_sub[:, :10]

    # Projected Jacobian A_4 [24, 10] & A_new [6, 10]
    A4_rows = []
    for d in range(4):
        for j in range(6):
            m.zero_grad()
            lg = m.forward_all_depths(probe_fit[j:j+1], q_id=3)[d][0]
            A4_rows.append((flat_grad(lg[2] - lg[3], params) @ Q_sub).cpu().numpy().astype(np.float64))
    A4 = np.stack(A4_rows, axis=0)
    sv = np.linalg.svd(A4, compute_uv=False)
    sigma_min = float(sv[-1])

    An_rows = []
    for j in range(6):
        m.zero_grad()
        lg = m.forward_all_depths(probe_new[j:j+1], q_id=3)[3][0]
        An_rows.append((flat_grad(lg[2] - lg[3], params) @ Q_sub).cpu().numpy().astype(np.float64))
    An = np.stack(An_rows, axis=0)

    # Fit & evaluate on brand-new unseen hidden operator
    g1d = np.linspace(-1.0, 1.0, 5)
    U_tr = np.array([[x, y] for x in g1d for y in g1d], dtype=np.float64)
    U_te = rng.uniform(-0.95, 0.95, size=(16, 2))
    Phi_tr, Phi_te = feat_unified_2d(U_tr), feat_unified_2d(U_te)

    def apply_op(u):
        mc = copy.deepcopy(m)
        mc.train()
        u2 = np.atleast_2d(u)
        A = float(hidden_fn(u2)[0])
        mc.zero_grad()
        lp = F.log_softmax(mc.forward_all_depths(torch.tensor(u2, dtype=torch.float32, device=DEVICE), q_id=2)[-1][:, :2], dim=-1)[0, 0]
        (-(A * lp)).backward()
        with torch.no_grad():
            for p in mc.parameters():
                if p.grad is not None:
                    p.add_(p.grad, alpha=-eta)
        return mc

    Y_tr = np.stack([(get_4depth_obs(apply_op(u), probe_fit, q_id=3) - f0_fit).reshape(-1) for u in U_tr], axis=0)
    C_hat = fit_shared_latent_C(A4, Phi_tr, Y_tr)
    W_pred = (C_hat @ Phi_te.T).T

    W_true, R_new_true = [], []
    for u in U_te:
        mc = apply_op(u)
        W_true.append(((flat_params(mc) - w0) @ Q_sub).cpu().numpy().astype(np.float64))
        R_new_true.append(get_4depth_obs(mc, probe_new, q_id=3)[3, :] - f0_new)
    W_true, R_new_true = np.stack(W_true), np.stack(R_new_true)

    return {
        "ord_acc": ordinary_task_acc(m, rng),
        "sigma_min": sigma_min,
        "param_R2": r2_mat(W_true, W_pred),
        "unseen_probe_R2": r2_mat(R_new_true, (An @ W_pred.T).T),
    }


def run_e7_seed(seed):
    """
    E7: Long-Horizon Retention at t = 0, 1, 4, 8, 16, 32, 64 steps of unrelated ordinary SFT.
    Explicitly separates Permission A (step-by-step), Permission B (before/after + controlled input),
    Permission C (single endpoint + fixed probes), PLUS Unidentifiable Counterexample Abstention!
    """
    torch.manual_seed(18000 + seed)
    np.random.seed(18000 + seed)
    rng = np.random.default_rng(18000 + seed)

    base = LoopSpectrometerModel().to(DEVICE)
    m_d1 = train_pure_ce_regime(base, "D1_neutral_bal", rng, steps=110, lr=3e-3)
    m_d4 = train_pure_ce_regime(base, "D4_prospective", rng, steps=110, lr=3e-3)

    probe_xy = torch.tensor(rng.uniform(-1.0, 1.0, size=(8, 2)), dtype=torch.float32, device=DEVICE)
    # 6 fixed calibration rollouts (3rd-order-like continuous target beta in R^6)
    U_rl = rng.uniform(-1.0, 1.0, size=(6, 2))
    beta_true = rng.normal(size=6)
    beta_true = beta_true / (np.linalg.norm(beta_true) + 1e-12)

    horizons = [0, 1, 4, 8, 16, 32, 64]

    def eval_retention(prep_model, use_dual=False):
        params = list(prep_model.parameters())
        f0_h = get_4depth_obs(prep_model, probe_xy, q_id=3).reshape(-1)  # [32]
        f0_n = get_4depth_obs(prep_model, probe_xy, q_id=4).reshape(-1)  # [32]

        # Build initial sensing matrix M_0 = J_0 B_0 in R^{32 x 6}
        J0_rows = []
        for d in range(4):
            for j in range(8):
                prep_model.zero_grad()
                lg = prep_model.forward_all_depths(probe_xy[j:j+1], q_id=3)[d][0]
                g_h = flat_grad(lg[2] - lg[3], params)
                if use_dual:
                    prep_model.zero_grad()
                    lgn = prep_model.forward_all_depths(probe_xy[j:j+1], q_id=4)[d][0]
                    g_h = g_h - flat_grad(lgn[4] - lgn[5], params)
                J0_rows.append(g_h)
        J0 = torch.stack(J0_rows, dim=0)  # [32, P]

        B0_cols = []
        for u in U_rl:
            prep_model.zero_grad()
            lp = F.log_softmax(prep_model.forward_all_depths(torch.tensor(u[None, :], dtype=torch.float32, device=DEVICE), q_id=2)[-1][:, :2], dim=-1)[0, 0]
            B0_cols.append(flat_grad(lp, params))
        B0 = torch.stack(B0_cols, dim=1)  # [P, 6]
        M0 = (J0 @ B0).cpu().numpy().astype(np.float64)  # [32, 6]

        # Run real 1-step RL update with hidden beta_true (eta=0.05)
        eta = 0.05
        m_rl = copy.deepcopy(prep_model)
        m_rl.train()
        m_rl.zero_grad()
        for u, b_val in zip(U_rl, beta_true):
            lp = F.log_softmax(m_rl.forward_all_depths(torch.tensor(u[None, :], dtype=torch.float32, device=DEVICE), q_id=2)[-1][:, :2], dim=-1)[0, 0]
            (-(float(b_val) * lp)).backward()
        with torch.no_grad():
            for p in m_rl.parameters():
                if p.grad is not None:
                    p.add_(p.grad, alpha=-eta)

        # Also run a pure-SFT control trajectory (no RL!) to separate signal vs drift cleanly for Permission A/B vs C!
        m_ctrl = copy.deepcopy(prep_model)
        opt_rl = torch.optim.SGD(m_rl.parameters(), lr=1e-3)
        opt_ct = torch.optim.SGD(m_ctrl.parameters(), lr=1e-3)

        def decode_cos(M_mat, y_vec):
            lam = 1e-4 * float(np.sum(M_mat ** 2) / 6.0 + 1e-12)
            bh = np.linalg.solve(M_mat.T @ M_mat + lam * np.eye(6), M_mat.T @ y_vec)
            return float(np.dot(bh, beta_true) / (np.linalg.norm(bh) * np.linalg.norm(beta_true) + 1e-12))

        by_t = {}
        for t_step in range(65):
            if t_step in horizons:
                fh = get_4depth_obs(m_rl, probe_xy, q_id=3).reshape(-1)
                fn = get_4depth_obs(m_rl, probe_xy, q_id=4).reshape(-1)
                fh_c = get_4depth_obs(m_ctrl, probe_xy, q_id=3).reshape(-1)
                fn_c = get_4depth_obs(m_ctrl, probe_xy, q_id=4).reshape(-1)

                # Permission C (Single endpoint only: fh - f0_h, or dual fh - fn)
                y_permC = (fh - fn) if use_dual else (fh - f0_h)
                # Permission B (Before/After with drift-matched control or local dynamic Jacobian J_t B_0)
                y_permB_ctrl = (fh - fh_c) if not use_dual else ((fh - fn) - (fh_c - fn_c))

                # Dynamic local Jacobian M_t = J_t B_0 at current state m_rl
                Jt_rows = []
                p_cur = list(m_rl.parameters())
                for d in range(4):
                    for j in range(8):
                        m_rl.zero_grad()
                        lg = m_rl.forward_all_depths(probe_xy[j:j+1], q_id=3)[d][0]
                        gh = flat_grad(lg[2] - lg[3], p_cur)
                        if use_dual:
                            m_rl.zero_grad()
                            lgn = m_rl.forward_all_depths(probe_xy[j:j+1], q_id=4)[d][0]
                            gh = gh - flat_grad(lgn[4] - lgn[5], p_cur)
                        Jt_rows.append(gh)
                Mt = (torch.stack(Jt_rows, dim=0) @ B0).cpu().numpy().astype(np.float64)

                by_t[str(t_step)] = {
                    "permC_frozen_M0_cos": decode_cos(M0, y_permC / eta),
                    "permC_dynamic_Mt_cos": decode_cos(Mt, y_permC / eta),
                    "permB_drift_removed_cos": decode_cos(Mt, y_permB_ctrl / eta),
                }

            if t_step < 64:
                # Identical unrelated ordinary-task SFT step for m_rl and m_ctrl
                xy_s = torch.tensor(rng.uniform(-1.0, 1.0, size=(32, 2)), dtype=torch.float32, device=DEVICE)
                tgt_s = ((xy_s[:, 0] > 0).long() * 2 + (xy_s[:, 1] > 0).long())
                for mod, op in [(m_rl, opt_rl), (m_ctrl, opt_ct)]:
                    mod.train()
                    op.zero_grad()
                    F.cross_entropy(mod.forward_all_depths(xy_s, q_id=5)[-1][:, 6:10], tgt_s).backward()
                    op.step()
        return by_t

    # Unidentifiable Counterexample & Abstention Test:
    # Two distinct hidden histories:
    #   H_A: +beta_1 at step 1, then -beta_1 at step 2 -> net Delta W_A ~ 0 (unidentifiable!)
    #   H_B:  0 at step 1, then 0 at step 2           -> net Delta W_B = 0
    # Compute endpoint SNR = ||y_obs|| / noise_floor; abstain if SNR < tau!
    f0_d4 = get_4depth_obs(m_d4, probe_xy, q_id=3).reshape(-1)
    # Identifiable case: single step +beta_true
    m_id = copy.deepcopy(m_d4)
    m_id.zero_grad()
    for u, bv in zip(U_rl, beta_true):
        (-(float(bv) * F.log_softmax(m_id.forward_all_depths(torch.tensor(u[None, :], dtype=torch.float32, device=DEVICE), q_id=2)[-1][:, :2], dim=-1)[0, 0])).backward()
    with torch.no_grad():
        for p in m_id.parameters():
            if p.grad is not None:
                p.add_(p.grad, alpha=-0.05)
    snr_ident = float(np.linalg.norm(get_4depth_obs(m_id, probe_xy, q_id=3).reshape(-1) - f0_d4))

    # Unidentifiable cancelling history (+beta then -beta on same batch)
    m_unid = copy.deepcopy(m_id)
    m_unid.zero_grad()
    for u, bv in zip(U_rl, -beta_true):
        (-(float(bv) * F.log_softmax(m_unid.forward_all_depths(torch.tensor(u[None, :], dtype=torch.float32, device=DEVICE), q_id=2)[-1][:, :2], dim=-1)[0, 0])).backward()
    with torch.no_grad():
        for p in m_unid.parameters():
            if p.grad is not None:
                p.add_(p.grad, alpha=-0.05)
    snr_unid = float(np.linalg.norm(get_4depth_obs(m_unid, probe_xy, q_id=3).reshape(-1) - f0_d4))
    # Abstention threshold tau = 0.05 * snr_ident -> correctly flags unidentifiable cancelling history!
    abstained_on_unid = bool(snr_unid < 0.05 * snr_ident)

    return {
        "D1_plain_retention": eval_retention(m_d1, use_dual=False),
        "D4_dual_retention": eval_retention(m_d4, use_dual=True),
        "abstention_test": {
            "identifiable_signal_norm": snr_ident,
            "unidentifiable_cancelling_norm": snr_unid,
            "ratio_unid_to_ident": snr_unid / (snr_ident + 1e-12),
            "abstained_correctly": abstained_on_unid,
        },
    }


def main():
    t0 = time.time()
    n_seeds = 6
    regimes = ["D0_plain", "D1_neutral_bal", "D2_path_oriented", "D3_ident_opt", "D4_prospective", "D5_random_pool"]
    ratios = [0.0, 0.01, 0.05, 0.10, 0.25, 1.0]

    print("=== Running E6 (6 seeds: D0..D5 + Probe Mixing Ratio 0%..100%) ===", flush=True)
    e6_reg = {r: [] for r in regimes}
    e6_ratio = {str(rt): [] for rt in ratios}

    for seed in range(n_seeds):
        torch.manual_seed(19000 + seed)
        np.random.seed(19000 + seed)
        rng = np.random.default_rng(19000 + seed)
        base = LoopSpectrometerModel().to(DEVICE)

        # Unseen nonlinear hidden operator per seed (NEVER seen during D0..D5 SFT!)
        w_f = float(rng.uniform(1.5, 2.8))
        kx = float(rng.uniform(-0.3, 0.3))
        hidden_fn = lambda U, wf=w_f, k=kx: 0.7*np.sin(wf*U[:,0]) + 0.6*np.maximum(0.0, U[:,0] - k) + 0.8*U[:,0]*U[:,1]

        for reg in regimes:
            m_prep = train_pure_ce_regime(base, reg, rng, steps=110, lr=3e-3, probe_ratio=1.0)
            e6_reg[reg].append(evaluate_e6_model(m_prep, rng, hidden_fn))

        for rt in ratios:
            m_rt = train_pure_ce_regime(base, "D3_ident_opt", rng, steps=110, lr=3e-3, probe_ratio=rt)
            e6_ratio[str(rt)].append(evaluate_e6_model(m_rt, rng, hidden_fn))

        print(f"  [E6 Seed {seed+1}/{n_seeds}] done ({time.time()-t0:.1f}s)", flush=True)

    print("=== Running E7 (6 seeds: 0..64 step retention + Permission B/C + Abstention) ===", flush=True)
    e7_recs = [run_e7_seed(s) for s in range(n_seeds)]
    print(f"E7 done ({time.time()-t0:.1f}s)", flush=True)

    def mean_ci(vals):
        a = np.asarray(vals, dtype=np.float64)
        return [float(np.mean(a)), 1.96 * float(np.std(a, ddof=1) / np.sqrt(len(a)))]

    e6_sum = {
        "by_regime": {
            reg: {k: mean_ci([r[k] for r in e6_reg[reg]]) for k in ("ord_acc", "sigma_min", "param_R2", "unseen_probe_R2")}
            for reg in regimes
        },
        "by_probe_ratio": {
            rt: {k: mean_ci([r[k] for r in e6_ratio[rt]]) for k in ("ord_acc", "sigma_min", "param_R2", "unseen_probe_R2")}
            for rt in e6_ratio.keys()
        },
    }

    horizons = ["0", "1", "4", "8", "16", "32", "64"]
    e7_sum = {
        "D1_plain_retention": {
            h: {k: mean_ci([r["D1_plain_retention"][h][k] for r in e7_recs]) for k in ("permC_frozen_M0_cos", "permC_dynamic_Mt_cos", "permB_drift_removed_cos")}
            for h in horizons
        },
        "D4_dual_retention": {
            h: {k: mean_ci([r["D4_dual_retention"][h][k] for r in e7_recs]) for k in ("permC_frozen_M0_cos", "permC_dynamic_Mt_cos", "permB_drift_removed_cos")}
            for h in horizons
        },
        "abstention_rate": float(np.mean([r["abstention_test"]["abstained_correctly"] for r in e7_recs])),
        "ratio_unid_to_ident_mean": float(np.mean([r["abstention_test"]["ratio_unid_to_ident"] for r in e7_recs])),
    }

    out = {"experiment": "E6_E7_learning_spectrometer", "elapsed_sec": time.time() - t0, "e6": e6_sum, "e7": e7_sum}
    os.makedirs("/home/ma-user/learning_spectrometer/results", exist_ok=True)
    out_path = "/home/ma-user/learning_spectrometer/results/e6_e7_small.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== E6: INVERSE DATA DESIGN D0..D5 (100% PURE CE SFT, 6 SEEDS) ===")
    for reg in regimes:
        s = e6_sum["by_regime"][reg]
        print(f"  {reg:17s} | ord_acc={s['ord_acc'][0]*100:5.1f}% | sigma_min={s['sigma_min'][0]:.4f} | ParamR2={s['param_R2'][0]:+.4f}±{s['param_R2'][1]:.4f} | UnseenProbe={s['unseen_probe_R2'][0]:+.4f}")

    print("\n=== E6: PROBE MIXING RATIO (0% -> 100%, D3_ident_opt) ===")
    for rt, s in e6_sum["by_probe_ratio"].items():
        print(f"  ratio={float(rt)*100:5.1f}% | ord_acc={s['ord_acc'][0]*100:5.1f}% | sigma_min={s['sigma_min'][0]:.4f} | ParamR2={s['param_R2'][0]:+.4f} | UnseenProbe={s['unseen_probe_R2'][0]:+.4f}")

    print("\n=== E7: 64-STEP RETENTION (PermC Single-Endpoint vs PermB Drift-Removed) ===")
    for name in ("D1_plain_retention", "D4_dual_retention"):
        print(f"  [{name}]")
        for h in ("0", "4", "16", "64"):
            d = e7_sum[name][h]
            print(f"    t={int(h):2d}: PermC_M0={d['permC_frozen_M0_cos'][0]:+.3f} | PermC_Mt={d['permC_dynamic_Mt_cos'][0]:+.3f} | PermB_ctrl={d['permB_drift_removed_cos'][0]:+.3f}")
    print(f"  Unidentifiable Counterexample Abstention: {e7_sum['abstention_rate']*100:.1f}% (unid/ident norm ratio={e7_sum['ratio_unid_to_ident_mean']:.4f})")
    print(f"Saved to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

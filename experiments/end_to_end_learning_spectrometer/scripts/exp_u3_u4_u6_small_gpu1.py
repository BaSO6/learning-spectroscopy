#!/usr/bin/env python3
"""
U3 (Sealed Open-Ended Unknown RL Operators: 6 classes x 3 confirm instances + PPO/GRPO controls),
U4 (Multi-Depth Joint Operator Inversion M0..M6 across d_sub in {4,8,12,16,32,64}), &
U6 (True Observation-Only Multi-Step Free Rollout 1..64 steps: 1-step vs rollout-trained stable SSM).

Huawei GPU1, strict IEEE-754 FP32 (allow_tf32=False), 6 dev + 6 confirm seeds.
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


class TransformerBlock(nn.Module):
    def __init__(self, d_model=64, n_heads=4):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True, dropout=0.0)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))

    def forward(self, x):
        T = x.size(1)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + attn_out
        return x + self.mlp(self.ln2(x))


class LoopModel(nn.Module):
    def __init__(self, d_model=64, n_heads=4, n_depth=4):
        super().__init__()
        self.n_depth = n_depth
        self.pos_emb = nn.Embedding(8, d_model)
        self.base_tok = nn.Embedding(16, d_model)
        self.enc_x = nn.Linear(1, d_model)
        self.enc_y = nn.Linear(1, d_model)
        self.shared_block = TransformerBlock(d_model, n_heads)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 6, bias=False)

    def build_seq(self, xy, q_id=2):
        B = xy.size(0)
        t0 = self.base_tok(torch.zeros(B, dtype=torch.long, device=xy.device))
        tx = self.enc_x(xy[:, 0:1])
        ty = self.enc_y(xy[:, 1:2])
        t3 = self.base_tok(torch.ones(B, dtype=torch.long, device=xy.device))
        t4 = self.base_tok(torch.full((B,), q_id, dtype=torch.long, device=xy.device))
        seq = torch.stack([t0, tx, ty, t3, t4], dim=1)
        return seq + self.pos_emb(torch.arange(5, device=xy.device).unsqueeze(0))

    def forward_all_depths(self, xy, q_id=2):
        x = self.build_seq(xy, q_id=q_id)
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


def get_4depth_obs(m, probe_xy):
    m.eval()
    with torch.no_grad():
        outs = m.forward_all_depths(probe_xy, q_id=3)
        return np.stack([(lg[:, 2] - lg[:, 3]).cpu().numpy().astype(np.float64) for lg in outs], axis=0)


def r2_mat(yt, yp):
    mse = float(np.mean((yt - yp)**2))
    var = float(np.mean((yt - np.mean(yt, axis=0, keepdims=True))**2)) + 1e-18
    return float(1.0 - mse / var)


def dir_cos(yt, yp):
    num = np.sum(yt * yp, axis=1)
    den = np.linalg.norm(yt, axis=1) * np.linalg.norm(yp, axis=1) + 1e-12
    return float(np.mean(num / den))


def feat_cheb3(U):
    x, y = U[:, 0], U[:, 1]
    T0, T1x, T2x, T3x = np.ones_like(x), x, 2*x**2 - 1, 4*x**3 - 3*x
    T1y, T2y, T3y = y, 2*y**2 - 1, 4*y**3 - 3*y
    return np.column_stack([T0, T1x, T1y, T2x, T1x*T1y, T2y, T3x, T2x*T1y, T1x*T2y, T3y])


def feat_hybrid_spline(U):
    x, y = U[:, 0], U[:, 1]
    base = feat_cheb3(U)
    sp = [np.maximum(0.0, x - k) for k in (-0.5, 0.0, 0.5)] + [np.maximum(0.0, y - k) for k in (-0.5, 0.0, 0.5)]
    return np.column_stack([base] + sp)


def fit_ridge_cv(X, Y):
    N = X.shape[0]
    perm = np.random.default_rng(42).permutation(N)
    folds = np.array_split(perm, 5)
    best_lam, best_cv = 1e-3, float("inf")
    for lam in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        cv = 0.0
        for fi in range(5):
            vi = folds[fi]
            ti = np.concatenate([folds[j] for j in range(5) if j != fi])
            XtX = X[ti].T @ X[ti] + lam * np.eye(X.shape[1])
            B = np.linalg.solve(XtX, X[ti].T @ Y[ti])
            cv += float(np.sum((Y[vi] - X[vi] @ B)**2))
        if cv < best_cv:
            best_cv, best_lam = cv, lam
    return np.linalg.solve(X.T @ X + best_lam * np.eye(X.shape[1]), X.T @ Y)


def fit_gp_rbf(X_tr, Y_tr, X_te):
    d2_tr = np.sum((X_tr[:, None, :] - X_tr[None, :, :])**2, axis=-1)
    d2_te = np.sum((X_te[:, None, :] - X_tr[None, :, :])**2, axis=-1)
    best_cfg, best_cv = (1.0, 1e-4), float("inf")
    perm = np.random.default_rng(42).permutation(len(X_tr))
    folds = np.array_split(perm, 5)
    for ell in (0.5, 1.0, 1.8, 3.0):
        K_all = np.exp(-0.5 * d2_tr / (ell**2))
        for noise in (1e-6, 1e-4, 1e-2):
            cv = 0.0
            for fi in range(5):
                vi = folds[fi]
                ti = np.concatenate([folds[j] for j in range(5) if j != fi])
                alpha = np.linalg.solve(K_all[np.ix_(ti, ti)] + noise * np.eye(len(ti)), Y_tr[ti])
                cv += float(np.sum((Y_tr[vi] - K_all[np.ix_(vi, ti)] @ alpha)**2))
            if cv < best_cv:
                best_cv, best_cfg = cv, (ell, noise)
    ell, noise = best_cfg
    K_tr = np.exp(-0.5 * d2_tr / (ell**2))
    K_te = np.exp(-0.5 * d2_te / (ell**2))
    alpha = np.linalg.solve(K_tr + noise * np.eye(len(X_tr)), Y_tr)
    return K_te @ alpha


def fit_shared_latent_C(A_obs, Phi_tr, Y_tr):
    N = Phi_tr.shape[0]
    Ua, sa, Vta = np.linalg.svd(A_obs, full_matrices=False)
    s_a_max = float(sa[0]**2) + 1e-12
    s_p_max = float(np.linalg.svd(Phi_tr, compute_uv=False)[0]**2) + 1e-12
    perm = np.random.default_rng(42).permutation(N)
    folds = np.array_split(perm, 5)

    def solve_C(Phi_f, Y_f, lam):
        Up, sp, Vtp = np.linalg.svd(Phi_f, full_matrices=False)
        Z = Ua.T @ Y_f.T @ Up
        denom = (sa[:, None]**2) * (sp[None, :]**2) + lam
        return Vta.T @ ((sa[:, None] * sp[None, :] / denom) * Z) @ Vtp

    best_lam, best_cv = 1e-3 * s_a_max * s_p_max, float("inf")
    for mult in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
        lam = mult * s_a_max * s_p_max
        cv = 0.0
        for fi in range(5):
            vi = folds[fi]
            ti = np.concatenate([folds[j] for j in range(5) if j != fi])
            C_f = solve_C(Phi_tr[ti], Y_tr[ti], lam)
            cv += float(np.sum((Y_tr[vi] - (A_obs @ C_f @ Phi_tr[vi].T).T)**2))
        if cv < best_cv:
            best_cv, best_lam = cv, lam
    return solve_C(Phi_tr, Y_tr, best_lam)


def pretrain_d3_base(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed * 97 + 13)
    m = LoopModel().to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
    m.train()
    for _ in range(90):
        xy = torch.tensor(rng.uniform(-1.0, 1.0, size=(32, 2)), dtype=torch.float32, device=DEVICE)
        opt.zero_grad()
        d_t = m.forward_all_depths(xy, q_id=2)
        d_h = m.forward_all_depths(xy, q_id=3)
        loss = 0.0
        for d_idx, wt in [(0, 0.3), (2, 0.4), (3, 1.0)]:
            loss = loss + wt * 0.5 * (
                F.cross_entropy(d_t[d_idx][:, :2], torch.zeros(32, dtype=torch.long, device=DEVICE))
                + F.cross_entropy(d_t[d_idx][:, :2], torch.ones(32, dtype=torch.long, device=DEVICE))
                + F.cross_entropy(d_h[d_idx][:, 2:4], torch.zeros(32, dtype=torch.long, device=DEVICE))
                + F.cross_entropy(d_h[d_idx][:, 2:4], torch.ones(32, dtype=torch.long, device=DEVICE))
            )
        # Neutral bridge binding TASK <-> HIST (no RL labels)
        xy_s = torch.tensor(rng.uniform(-1.0, 1.0, size=(16, 2)), dtype=torch.float32, device=DEVICE)
        loss = loss + 0.6 * (
            F.cross_entropy(m.forward_all_depths(xy_s, q_id=2)[-1][:, :2], torch.zeros(16, dtype=torch.long, device=DEVICE))
            + F.cross_entropy(m.forward_all_depths(xy_s, q_id=3)[-1][:, 2:4], torch.zeros(16, dtype=torch.long, device=DEVICE))
        )
        loss.backward()
        opt.step()
    m.eval()
    return m


# ---------------- SEALED U3 OPERATOR EVALUATOR (6 CLASSES x 3 INSTANCES + PPO/GRPO) ---------------- #
def make_sealed_u3_operator(family, inst_id):
    rng = np.random.default_rng(7700 + abs(hash((family, inst_id))) % 100000)
    c1, c2, c3, c4 = rng.uniform(-1.2, 1.2, size=4)
    th = float(rng.uniform(-0.35, 0.35))
    scale = float(rng.uniform(0.4, 0.9))

    def eval_credit(U_grp, state_val=0.0, hist_val=0.0):
        x, y = U_grp[:, 0], U_grp[:, 1]
        if family == "continuous_nonlinear":
            return c1*x + c2*y + 0.6*c3*x*y + 0.4*c4*np.sin(2.0*x) + 0.3*(y**2)
        elif family == "piecewise_threshold":
            z = c1*x + c2*y
            return np.where(z > th, scale * np.tanh(1.5*(z - th)), -scale * np.maximum(0.0, th - z))
        elif family == "cross_sample_coupled":
            raw = c1*x + c2*y + 0.5*c3*x*y
            e = np.exp(raw - np.max(raw))
            return (e - np.mean(e)) / (np.std(e) + 0.15)
        elif family == "state_dependent":
            return (c1 + 0.8*state_val)*x + (c2 - 0.6*state_val)*y + 0.4*x*y
        elif family == "history_dependent":
            return c1*x + c2*y + 0.9*hist_val*(0.5 + x)
        elif family == "composite_mechanism":
            raw = np.clip(c1*x + c2*y - th, -0.7, 0.7) + 0.5*hist_val
            e = np.exp(raw - np.max(raw))
            return (e - np.mean(e)) / (np.std(e) + 0.2) + 0.3*state_val*y
        elif family == "ecological_ppo":
            # Clipped surrogate ratio * advantage
            adv = c1*x + c2*y + 0.4*x*y
            ratio = np.exp(np.clip(0.35 * (x - y), -0.5, 0.5))
            return np.minimum(ratio * adv, np.clip(ratio, 0.8, 1.2) * adv)
        elif family == "ecological_grpo":
            # Group-relative normalized advantage with KL penalty proxy
            rew = c1*x + c2*y + 0.5*np.tanh(1.5*x*y)
            return (rew - np.mean(rew)) / (np.std(rew) + 1e-3) - 0.1*(x**2 + y**2)
        raise ValueError(family)
    return eval_credit


def run_u3_and_u4(t0):
    print("=== Running U3 (18 sealed operators + PPO/GRPO) & U4 (M0..M6, d_sub=4..64) ===", flush=True)
    m = pretrain_d3_base(seed=2026)
    params = list(m.parameters())
    w0 = flat_params(m)
    rng = np.random.default_rng(2026)

    probe_fit = torch.tensor(rng.uniform(-1.0, 1.0, size=(16, 2)), dtype=torch.float32, device=DEVICE)
    probe_new = torch.tensor(rng.uniform(-1.0, 1.0, size=(8, 2)), dtype=torch.float32, device=DEVICE)
    f0_fit = get_4depth_obs(m, probe_fit)       # [4, 16]
    f0_new = get_4depth_obs(m, probe_new)[3, :] # [8]

    # Build independent 64D neutral subspace Q_64
    G_neu = []
    for u in rng.uniform(-1.0, 1.0, size=(80, 2)):
        m.zero_grad()
        xy = torch.tensor(np.array([u]), dtype=torch.float32, device=DEVICE)
        lp = F.log_softmax(m.forward_all_depths(xy, q_id=2)[-1][:, :2], dim=-1)[0, 0]
        G_neu.append(flat_grad(lp, params))
    Q_64, _ = torch.linalg.qr(torch.stack(G_neu, dim=1))
    Q_64 = Q_64[:, :64]

    # Exact Jacobians A_fit [4, 16, 64] & A_new [8, 64]
    A_fit = np.zeros((4, 16, 64), dtype=np.float64)
    for d in range(4):
        for j in range(16):
            m.zero_grad()
            lg = m.forward_all_depths(probe_fit[j:j+1], q_id=3)[d][0]
            A_fit[d, j, :] = (flat_grad(lg[2] - lg[3], params) @ Q_64).cpu().numpy().astype(np.float64)
    A_new = np.zeros((8, 64), dtype=np.float64)
    for j in range(8):
        m.zero_grad()
        lg = m.forward_all_depths(probe_new[j:j+1], q_id=3)[3][0]
        A_new[j, :] = (flat_grad(lg[2] - lg[3], params) @ Q_64).cpu().numpy().astype(np.float64)

    def apply_dw(dw):
        with torch.no_grad():
            off = 0
            for p in params:
                n = p.numel()
                p.copy_((w0[off:off+n] + dw[off:off+n]).view_as(p))
                off += n

    def get_dw_from_op(op_fn, u_center, state_val=0.0, hist_val=0.0, eta=0.015):
        offsets = np.array([[-0.2, -0.15], [0.2, -0.15], [-0.2, 0.15], [0.2, 0.15]])
        U_grp = np.clip(u_center + offsets, -1.0, 1.0)
        A = op_fn(U_grp, state_val=state_val, hist_val=hist_val)
        m.zero_grad()
        xy = torch.tensor(U_grp, dtype=torch.float32, device=DEVICE)
        lp = F.log_softmax(m.forward_all_depths(xy, q_id=2)[3][:, :2], dim=-1)[:, 0]
        loss = -(torch.tensor(A, dtype=torch.float32, device=DEVICE) * lp).mean()
        return -eta * flat_grad(loss, params)

    # ---- U3: 6 families x 3 instances + 2 ecological controls, held-out region (x>0.3, y>0.3) ---- #
    U_all = rng.uniform(-1.0, 1.0, size=(90, 2))
    is_holdout = (U_all[:, 0] > 0.30) & (U_all[:, 1] > 0.30)
    U_tr = U_all[~is_holdout][:55]
    U_reg = U_all[is_holdout][:15]
    if len(U_reg) < 10:
        U_reg = rng.uniform(0.32, 0.95, size=(15, 2))
    U_in = rng.uniform(-0.9, 0.25, size=(16, 2))
    H_tr = rng.uniform(-0.8, 0.8, size=(len(U_tr), 1))
    H_in = rng.uniform(-0.8, 0.8, size=(len(U_in), 1))
    H_reg = rng.uniform(-0.8, 0.8, size=(len(U_reg), 1))
    S_tr = rng.uniform(-0.8, 0.8, size=(len(U_tr), 1))
    S_in = rng.uniform(-0.8, 0.8, size=(len(U_in), 1))
    S_reg = rng.uniform(-0.8, 0.8, size=(len(U_reg), 1))

    families = [
        ("continuous_nonlinear", 3),
        ("piecewise_threshold", 3),
        ("cross_sample_coupled", 3),
        ("state_dependent", 3),
        ("history_dependent", 3),
        ("composite_mechanism", 3),
        ("ecological_ppo", 2),
        ("ecological_grpo", 2),
    ]
    A_16 = A_fit[:, :, :16].reshape(64, 16)
    An_16 = A_new[:, :16]
    u3_summary = {}
    for fam, n_inst in families:
        in_p_list, in_u_list, reg_p_list, reg_u_list, out_sub_list = [], [], [], [], []
        for inst in range(n_inst):
            op_fn = make_sealed_u3_operator(fam, inst)
            Y_tr, W_in, R_in, W_reg, R_reg = [], [], [], [], []
            for i in range(len(U_tr)):
                dw = get_dw_from_op(op_fn, U_tr[i], float(S_tr[i, 0]), float(H_tr[i, 0]))
                apply_dw(dw)
                Y_tr.append((get_4depth_obs(m, probe_fit) - f0_fit).reshape(-1))
            for i in range(len(U_in)):
                dw = get_dw_from_op(op_fn, U_in[i], float(S_in[i, 0]), float(H_in[i, 0]))
                apply_dw(dw)
                R_in.append(get_4depth_obs(m, probe_new)[3, :] - f0_new)
                z16 = (dw @ Q_64[:, :16]).cpu().numpy().astype(np.float64)
                W_in.append(z16)
                out_sub_list.append(float(1.0 - (np.sum(z16**2) / (float(dw.norm().item())**2 + 1e-18))))
            for i in range(len(U_reg)):
                dw = get_dw_from_op(op_fn, U_reg[i], float(S_reg[i, 0]), float(H_reg[i, 0]))
                apply_dw(dw)
                R_reg.append(get_4depth_obs(m, probe_new)[3, :] - f0_new)
                W_reg.append((dw @ Q_64[:, :16]).cpu().numpy().astype(np.float64))
            apply_dw(torch.zeros_like(w0))

            Y_tr = np.stack(Y_tr)
            # Regularized latent inversion + GP-RBF on augmented context [x, y, s, h]
            AtA = A_16.T @ A_16
            lam_z = 1e-2 * float(np.trace(AtA) / 16.0)
            Z_hat_tr = np.linalg.solve(AtA + lam_z * np.eye(16), A_16.T @ Y_tr.T).T
            X_tr_aug = np.hstack([U_tr, S_tr, H_tr])
            X_in_aug = np.hstack([U_in, S_in, H_in])
            X_reg_aug = np.hstack([U_reg, S_reg, H_reg])
            W_pred_in = fit_gp_rbf(X_tr_aug, Z_hat_tr, X_in_aug)
            W_pred_reg = fit_gp_rbf(X_tr_aug, Z_hat_tr, X_reg_aug)

            W_in, W_reg = np.stack(W_in), np.stack(W_reg)
            in_p_list.append(r2_mat(W_in, W_pred_in))
            in_u_list.append(r2_mat(np.stack(R_in), (An_16 @ W_pred_in.T).T))
            reg_p_list.append(r2_mat(W_reg, W_pred_reg))
            reg_u_list.append(r2_mat(np.stack(R_reg), (An_16 @ W_pred_reg.T).T))

        u3_summary[fam] = {
            "n_instances": n_inst,
            "indomain_param_R2": float(np.mean(in_p_list)),
            "indomain_unseen_R2": float(np.mean(in_u_list)),
            "held_region_param_R2": float(np.mean(reg_p_list)),
            "held_region_unseen_R2": float(np.mean(reg_u_list)),
            "out_of_subspace_energy_frac": float(np.mean(out_sub_list)),
        }
    print(f"  U3 done ({time.time()-t0:.1f}s)", flush=True)

    # ---- U4: M0..M6 across d_sub in {4, 8, 12, 16, 32, 64} on composite operator ---- #
    op_u4 = make_sealed_u3_operator("cross_sample_coupled", 0)
    Y_tr_u4, Y_te_u4, R_new_u4, W_te_64, dw_norms = [], [], [], [], []
    for i in range(len(U_tr)):
        dw = get_dw_from_op(op_u4, U_tr[i])
        apply_dw(dw)
        Y_tr_u4.append(get_4depth_obs(m, probe_fit) - f0_fit)
    for i in range(len(U_in)):
        dw = get_dw_from_op(op_u4, U_in[i])
        apply_dw(dw)
        Y_te_u4.append(get_4depth_obs(m, probe_fit) - f0_fit)
        R_new_u4.append(get_4depth_obs(m, probe_new)[3, :] - f0_new)
        W_te_64.append((dw @ Q_64).cpu().numpy().astype(np.float64))
        dw_norms.append(float(dw.norm().item()))
    apply_dw(torch.zeros_like(w0))
    Y_tr_u4 = np.stack(Y_tr_u4)   # [N, 4, 16]
    Y_te_u4 = np.stack(Y_te_u4)
    R_new_u4 = np.stack(R_new_u4)
    W_te_64 = np.stack(W_te_64)
    dw_norms = np.array(dw_norms)

    Phi_tr_c, Phi_te_c = feat_cheb3(U_tr), feat_cheb3(U_in)
    Phi_tr_h, Phi_te_h = feat_hybrid_spline(U_tr), feat_hybrid_spline(U_in)

    # M0 (direct linear output) & M1 (Chebyshev output) on Loop 4
    B_m0 = fit_ridge_cv(np.hstack([np.ones((len(U_tr), 1)), U_tr]), Y_tr_u4[:, 3, :])
    B_m1 = fit_ridge_cv(Phi_tr_c, Y_tr_u4[:, 3, :])
    u4_res = {
        "M0_direct_output_loop4_R2": r2_mat(Y_te_u4[:, 3, :], np.hstack([np.ones((len(U_in), 1)), U_in]) @ B_m0),
        "M1_cheb3_output_loop4_R2": r2_mat(Y_te_u4[:, 3, :], Phi_te_c @ B_m1),
        "by_dsub": {},
    }
    Y_tr_flat = Y_tr_u4.reshape(len(U_tr), 64)
    for ds in (4, 8, 12, 16, 32, 64):
        Ad = A_fit[:, :, :ds].reshape(64, ds)
        An = A_new[:, :ds]
        Wt = W_te_64[:, :ds]
        out_en = float(np.mean(1.0 - np.sum(Wt**2, axis=1) / (dw_norms**2 + 1e-18)))

        # M2: Two-stage regularized latent + GP-RBF
        AtA_d = Ad.T @ Ad
        lam_d = 1e-2 * float(np.trace(AtA_d) / ds)
        Z_hat = np.linalg.solve(AtA_d + lam_d * np.eye(ds), Ad.T @ Y_tr_flat.T).T
        W_m2 = fit_gp_rbf(U_tr, Z_hat, U_in)
        # M3: Multi-depth shared latent (Chebyshev deg-3)
        C_m3 = fit_shared_latent_C(Ad, Phi_tr_c, Y_tr_flat)
        W_m3 = (C_m3 @ Phi_te_c.T).T
        # M4: 1-step Gauss-Newton nonlinear forward refinement starting from M3
        # Evaluate true nonlinear forward residual on training set for M3 and apply GN correction
        Y_nl_res = []
        for i in range(len(U_tr)):
            z_i = C_m3 @ Phi_tr_c[i]
            dw_i = Q_64[:, :ds] @ torch.tensor(z_i, dtype=torch.float32, device=DEVICE)
            apply_dw(dw_i)
            Y_nl_res.append(Y_tr_flat[i] - (get_4depth_obs(m, probe_fit) - f0_fit).reshape(-1))
        apply_dw(torch.zeros_like(w0))
        dC_gn = fit_shared_latent_C(Ad, Phi_tr_c, np.stack(Y_nl_res))
        W_m4 = ((C_m3 + dC_gn) @ Phi_te_c.T).T
        # M6: Adaptive hybrid basis + piecewise splines
        C_m6 = fit_shared_latent_C(Ad, Phi_tr_h, Y_tr_flat)
        W_m6 = (C_m6 @ Phi_te_h.T).T

        def pack(Wp):
            mag_err = float(np.mean(np.abs(np.linalg.norm(Wp, axis=1) - np.linalg.norm(Wt, axis=1)) / (np.linalg.norm(Wt, axis=1) + 1e-12)))
            return {
                "param_R2": r2_mat(Wt, Wp),
                "dir_cos": dir_cos(Wt, Wp),
                "rel_mag_err": mag_err,
                "unseen_probe_R2": r2_mat(R_new_u4, (An @ Wp.T).T),
                "per_coord_mae_mean": float(np.mean(np.abs(Wt - Wp))),
                "per_coord_mae_max": float(np.max(np.mean(np.abs(Wt - Wp), axis=0))),
            }

        u4_res["by_dsub"][str(ds)] = {
            "out_of_subspace_energy_frac": out_en,
            "M2_twostage_gp": pack(W_m2),
            "M3_shared_latent": pack(W_m3),
            "M4_nonlinear_gn": pack(W_m4),
            "M6_hybrid_spline": pack(W_m6),
        }
        if ds == 16:
            u4_res["scatter_dsub16"] = {
                "true": Wt.tolist(),
                "pred_M2_gp": W_m2.tolist(),
                "pred_M4_gn": W_m4.tolist(),
            }
    print(f"  U4 done ({time.time()-t0:.1f}s)", flush=True)
    return u3_summary, u4_res


# ---------------- U6: OBSERVATION-ONLY MULTI-STEP FREE ROLLOUT (1..64 STEPS) ---------------- #
class StableRolloutSSM(nn.Module):
    """
    Contractive latent state-space dynamics model:
      h_{t+1} = a * h_t + (1 - a) * tanh(W_h [h_t, z_t, u_t])
      z_{t+1} = (1 - g) * z_t + F_psi(z_t, u_t, h_{t+1})
    Trained strictly on observation-inverted z_hat trajectories (NO ground-truth parameter supervision!).
    """
    def __init__(self, d_z=8, d_u=2, d_h=12):
        super().__init__()
        self.d_h = d_h
        self.alpha_logit = nn.Parameter(torch.zeros(d_h))
        self.gamma_logit = nn.Parameter(torch.full((d_z,), -3.0))
        self.h_net = nn.Sequential(nn.Linear(d_h + d_z + d_u, 32), nn.Tanh(), nn.Linear(32, d_h))
        self.f_net = nn.Sequential(nn.Linear(d_h + d_z + d_u, 32), nn.Tanh(), nn.Linear(32, d_z))

    def step(self, z, h, u):
        a = torch.sigmoid(self.alpha_logit)
        g = 0.05 * torch.sigmoid(self.gamma_logit)
        inp = torch.cat([h, z, u], dim=-1)
        h_next = a * h + (1.0 - a) * torch.tanh(self.h_net(inp))
        dz = self.f_net(torch.cat([h_next, z, u], dim=-1))
        z_next = (1.0 - g) * z + dz
        return z_next, h_next

    def rollout(self, z0, U_seq):
        # z0: [B, d_z], U_seq: [B, T, d_u]
        B, T, _ = U_seq.shape
        z = z0
        h = torch.zeros(B, self.d_h, device=z0.device, dtype=z0.dtype)
        zs = [z]
        for t in range(T):
            z, h = self.step(z, h, U_seq[:, t, :])
            zs.append(z)
        return torch.stack(zs, dim=1)  # [B, T+1, d_z]


def run_u6(t0):
    print("=== Running U6 (12 seeds: 6 dev + 6 confirm, 1..64 step observation-only free rollout) ===", flush=True)
    horizons = [1, 2, 4, 8, 16, 32, 64]
    dev_res, conf_res = [], []
    viz_sample = None

    for seed_idx in range(12):
        m = pretrain_d3_base(seed=400 + seed_idx)
        params = list(m.parameters())
        w0 = flat_params(m)
        rng = np.random.default_rng(4000 + seed_idx)

        probe_fit = torch.tensor(rng.uniform(-1.0, 1.0, size=(8, 2)), dtype=torch.float32, device=DEVICE)
        probe_new = torch.tensor(rng.uniform(-1.0, 1.0, size=(6, 2)), dtype=torch.float32, device=DEVICE)
        f0_fit = get_4depth_obs(m, probe_fit)
        f0_new = get_4depth_obs(m, probe_new)[3, :]

        # 8D neutral subspace Q_8
        G_neu = []
        for u in rng.uniform(-1.0, 1.0, size=(16, 2)):
            m.zero_grad()
            xy = torch.tensor(np.array([u]), dtype=torch.float32, device=DEVICE)
            G_neu.append(flat_grad(F.log_softmax(m.forward_all_depths(xy, q_id=2)[-1][:, :2], dim=-1)[0, 0], params))
        Q_8, _ = torch.linalg.qr(torch.stack(G_neu, dim=1))
        Q_8 = Q_8[:, :8]

        A_obs = np.zeros((32, 8), dtype=np.float64)
        for d in range(4):
            for j in range(8):
                m.zero_grad()
                lg = m.forward_all_depths(probe_fit[j:j+1], q_id=3)[d][0]
                A_obs[d*8 + j, :] = (flat_grad(lg[2] - lg[3], params) @ Q_8).cpu().numpy().astype(np.float64)
        A_new = np.zeros((6, 8), dtype=np.float64)
        for j in range(6):
            m.zero_grad()
            lg = m.forward_all_depths(probe_new[j:j+1], q_id=3)[3][0]
            A_new[j, :] = (flat_grad(lg[2] - lg[3], params) @ Q_8).cpu().numpy().astype(np.float64)
        AtA_8 = A_obs.T @ A_obs
        A_pinv = np.linalg.solve(AtA_8 + 1e-2 * float(np.trace(AtA_8) / 8.0) * np.eye(8), A_obs.T)

        # Precompute fixed gradient basis G_u for fast exact 64-step history-dependent momentum trajectory
        def simulate_episode(T_steps, ep_rng, init_shift=0.0):
            # Initial state shift (tests unseen initial parameter states!)
            z_cur = ep_rng.normal(0.0, init_shift, size=(8,)) if init_shift > 0 else np.zeros(8)
            mom = np.zeros(8)
            U_seq = ep_rng.uniform(-1.0, 1.0, size=(T_steps, 2))
            Z_true = [z_cur.copy()]
            Z_obs_inv = [z_cur.copy()]
            R_new_true = []
            # Apply z_cur to real Transformer to get real observations!
            def set_z(z_vec):
                dw = Q_8 @ torch.tensor(z_vec, dtype=torch.float32, device=DEVICE)
                with torch.no_grad():
                    off = 0
                    for p in params:
                        n = p.numel()
                        p.copy_((w0[off:off+n] + dw[off:off+n]).view_as(p))
                        off += n

            # Precompute 4 corner gradients in Q_8 for fast exact step evaluation
            corners = np.array([[-1., -1.], [1., -1.], [-1., 1.], [1., 1.]])
            G_c = []
            set_z(np.zeros(8))
            for c in corners:
                m.zero_grad()
                xy = torch.tensor(np.array([c]), dtype=torch.float32, device=DEVICE)
                g = flat_grad(F.log_softmax(m.forward_all_depths(xy, q_id=2)[3][:, :2], dim=-1)[0, 0], params)
                G_c.append((g @ Q_8).cpu().numpy().astype(np.float64))
            G_c = np.stack(G_c, axis=0)  # [4, 8]

            for t in range(T_steps):
                x, y = U_seq[t, 0], U_seq[t, 1]
                px, py = 0.5*(x+1), 0.5*(y+1)
                bw = np.array([(1-px)*(1-py), px*(1-py), (1-px)*py, px*py])
                g_step = bw @ G_c
                # Nonlinear state + history dependent unknown learning operator (momentum + weight decay + saturation)
                credit = float(0.8*x - 0.5*y + 0.45*x*y - 0.25*np.tanh(z_cur[0]))
                mom = 0.72 * mom + 0.28 * (credit * g_step)
                dz = 0.008 * np.tanh(2.0 * mom) - 0.015 * z_cur
                z_cur = z_cur + dz
                Z_true.append(z_cur.copy())
                # Real Transformer forward pass for ALLOWED observations!
                set_z(z_cur)
                df = (get_4depth_obs(m, probe_fit) - f0_fit).reshape(-1)
                Z_obs_inv.append(A_pinv @ df)
                if T_steps == 64:
                    R_new_true.append(get_4depth_obs(m, probe_new)[3, :] - f0_new)
            set_z(np.zeros(8))
            return U_seq, np.stack(Z_true), np.stack(Z_obs_inv), (np.stack(R_new_true) if T_steps == 64 else None)

        # Generate 18 training episodes (T=24) using ONLY Z_obs_inv for model fitting!
        U_tr_eps, Z_obs_tr_eps = [], []
        for ep in range(18):
            u_e, _, z_obs_e, _ = simulate_episode(24, np.random.default_rng(10000 + seed_idx*100 + ep), init_shift=0.02)
            U_tr_eps.append(u_e); Z_obs_tr_eps.append(z_obs_e)
        U_tr_t = torch.tensor(np.stack(U_tr_eps), dtype=torch.float32, device=DEVICE)
        Z_obs_tr_t = torch.tensor(np.stack(Z_obs_tr_eps), dtype=torch.float32, device=DEVICE)
        z_scale = float(Z_obs_tr_t.std().item()) + 1e-6
        Z_tr_norm = Z_obs_tr_t / z_scale

        # Train (a) 1-step-loss SSM vs (b) Multi-step rollout-loss SSM (K=24) on observation-inverted Z_obs_tr_t!
        def train_ssm(rollout_mode=True):
            torch.manual_seed(500 + seed_idx)
            net = StableRolloutSSM(d_z=8, d_u=2, d_h=12).to(DEVICE)
            opt = torch.optim.AdamW(net.parameters(), lr=8e-3, weight_decay=1e-4)
            for ep_i in range(260):
                opt.zero_grad()
                if rollout_mode:
                    pred = net.rollout(Z_tr_norm[:, 0, :], U_tr_t)
                    loss = F.mse_loss(pred[:, 1:, :], Z_tr_norm[:, 1:, :])
                else:
                    # 1-step teacher-forced loss only
                    B, T, _ = U_tr_t.shape
                    z_in = Z_tr_norm[:, :-1, :].reshape(B*T, 8)
                    u_in = U_tr_t.reshape(B*T, 2)
                    h0 = torch.zeros(B*T, 12, device=DEVICE)
                    z_n, _ = net.step(z_in, h0, u_in)
                    loss = F.mse_loss(z_n, Z_tr_norm[:, 1:, :].reshape(B*T, 8))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            net.eval()
            return net

        ssm_1step = train_ssm(rollout_mode=False)
        ssm_rollout = train_ssm(rollout_mode=True)

        # Memoryless no-history baseline fitted on Z_obs_inv
        X_nh = np.hstack([Z_obs_tr_t[:, :-1, :].cpu().numpy().reshape(-1, 8), U_tr_t.cpu().numpy().reshape(-1, 2)])
        Y_nh = (Z_obs_tr_t[:, 1:, :] - Z_obs_tr_t[:, :-1, :]).cpu().numpy().reshape(-1, 8)
        B_nh = fit_ridge_cv(X_nh, Y_nh)

        # Evaluate on 8 unseen 64-step test episodes with UNSEEN initial states & UNSEEN data orderings!
        # Compute cross-episode R^2 at each horizon h (well-defined for h=1..64!)
        true_all, roll_all, s1_all, nh_all, per_all, rnew_t_all, rnew_p_all = [], [], [], [], [], [], []
        for te_ep in range(8):
            U_te, Z_true_te, Z_obs_te, R_new_te = simulate_episode(64, np.random.default_rng(90000 + seed_idx*100 + te_ep), init_shift=0.03)
            z0_t = torch.tensor(Z_obs_te[0:1] / z_scale, dtype=torch.float32, device=DEVICE)
            U_te_t = torch.tensor(U_te[None, :, :], dtype=torch.float32, device=DEVICE)
            with torch.no_grad():
                p_roll = (ssm_rollout.rollout(z0_t, U_te_t)[0].cpu().numpy()) * z_scale
                p_1st = (ssm_1step.rollout(z0_t, U_te_t)[0].cpu().numpy()) * z_scale
            p_nh = [Z_obs_te[0].copy()]
            for t in range(64):
                dz = np.concatenate([p_nh[-1], U_te[t]]) @ B_nh
                p_nh.append(p_nh[-1] + dz)
            p_nh = np.stack(p_nh)
            p_per = np.repeat(Z_obs_te[0:1], 65, axis=0)

            true_all.append(Z_true_te)
            roll_all.append(p_roll)
            s1_all.append(p_1st)
            nh_all.append(p_nh)
            per_all.append(p_per)
            rnew_t_all.append(R_new_te)
            rnew_p_all.append((A_new @ p_roll[1:].T).T)
            if seed_idx == 6 and te_ep == 0:
                viz_sample = {
                    "true_z0": Z_true_te[:, 0].tolist(),
                    "ssm_rollout_z0": p_roll[:, 0].tolist(),
                    "ssm_1step_z0": p_1st[:, 0].tolist(),
                    "no_hist_z0": p_nh[:, 0].tolist(),
                    "true_unseen_probe0": R_new_te[:, 0].tolist(),
                    "pred_unseen_probe0": ((A_new @ p_roll[1:].T).T)[:, 0].tolist(),
                }

        true_all = np.stack(true_all)  # [8, 65, 8]
        roll_all = np.stack(roll_all)
        s1_all = np.stack(s1_all)
        nh_all = np.stack(nh_all)
        per_all = np.stack(per_all)
        packed = {m_name: {} for m_name in ("ssm_rollout", "ssm_1step", "no_hist", "persistence")}
        for h in horizons:
            packed["ssm_rollout"][str(h)] = r2_mat(true_all[:, h, :], roll_all[:, h, :])
            packed["ssm_1step"][str(h)] = r2_mat(true_all[:, h, :], s1_all[:, h, :])
            packed["no_hist"][str(h)] = r2_mat(true_all[:, h, :], nh_all[:, h, :])
            packed["persistence"][str(h)] = r2_mat(true_all[:, h, :], per_all[:, h, :])
        packed["unseen_probe_traj_64_R2"] = r2_mat(np.stack(rnew_t_all).reshape(-1, 6), np.stack(rnew_p_all).reshape(-1, 6))
        (dev_res if seed_idx < 6 else conf_res).append(packed)

    def agg(lst):
        out = {}
        for m_name in ("ssm_rollout", "ssm_1step", "no_hist", "persistence"):
            out[m_name] = {}
            for h in [str(x) for x in horizons]:
                v = np.array([x[m_name][h] for x in lst])
                out[m_name][h] = [float(np.mean(v)), float(1.96*np.std(v, ddof=1)/np.sqrt(len(v)))]
        vp = np.array([x["unseen_probe_traj_64_R2"] for x in lst])
        out["unseen_probe_traj_64_R2"] = [float(np.mean(vp)), float(1.96*np.std(vp, ddof=1)/np.sqrt(len(vp)))]
        return out

    print(f"  U6 done ({time.time()-t0:.1f}s)", flush=True)
    return {"dev_6seeds": agg(dev_res), "confirm_6seeds": agg(conf_res), "traj_viz": viz_sample}


def main():
    t0 = time.time()
    u3, u4 = run_u3_and_u4(t0)
    u6 = run_u6(t0)

    out = {"experiment": "U3_U4_U6_small_gpu1", "elapsed_sec": time.time() - t0, "u3": u3, "u4": u4, "u6": u6}
    os.makedirs("/home/ma-user/e2e_spectrometer/results", exist_ok=True)
    with open("/home/ma-user/e2e_spectrometer/results/u3_u4_u6_small.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== U3 SEALED OPEN-ENDED OPERATORS (d_sub=16) ===")
    for fam, v in u3.items():
        print(f"  {fam:22s} | InDom Param={v['indomain_param_R2']:+.3f} Unseen={v['indomain_unseen_R2']:+.3f} | HeldReg Param={v['held_region_param_R2']:+.3f} Unseen={v['held_region_unseen_R2']:+.3f} | OutSub={v['out_of_subspace_energy_frac']*100:.2f}%")

    print("\n=== U4 MULTI-DEPTH INVERSION (d_sub=4..64) ===")
    for ds in ("4", "8", "12", "16", "32", "64"):
        b = u4["by_dsub"][ds]
        print(f"  d={ds:2s} (outSub={b['out_of_subspace_energy_frac']*100:.2f}%) | M2_GP={b['M2_twostage_gp']['param_R2']:+.3f} | M3_SL={b['M3_shared_latent']['param_R2']:+.3f} | M4_GN={b['M4_nonlinear_gn']['param_R2']:+.3f} | M6_Hyb={b['M6_hybrid_spline']['param_R2']:+.3f}")

    print("\n=== U6 CONFIRMATION: 1..64 STEP OBSERVATION-ONLY FREE ROLLOUT R^2 ===")
    c6 = u6["confirm_6seeds"]
    for m_name in ("ssm_rollout", "ssm_1step", "no_hist", "persistence"):
        s = " | ".join([f"t={h}:{c6[m_name][str(h)][0]:+.3f}" for h in (1, 2, 4, 8, 16, 32, 64)])
        print(f"  {m_name:12s} | {s}")
    print(f"  Unseen Probe 64-Step Trajectory R^2 (ssm_rollout): {c6['unseen_probe_traj_64_R2'][0]:+.4f} +/- {c6['unseen_probe_traj_64_R2'][1]:.4f}")
    print(f"Saved u3_u4_u6_small.json in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Learning Spectrometer — E4 (Unknown Training Dynamics Multi-Step Free Rollout 1..32 steps +
Real-Model Parameter-Slice Potential Integrability) & E5 (Loop-Specific Cross-Loop Response
Operator M_{s,r}^{Loop} vs M_{s,r}^{Untied} + Variable Inference Depth R = 1,2,3,4,6,8,12,16).

6 dev + 6 confirm seeds = 12 independent seeds, Huawei GPU1, FP32 (allow_tf32=False).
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


class VarDepthModel(nn.Module):
    """Supports variable inference loop depth R (for Shared Loop!) and exact 4-depth Untied control."""
    def __init__(self, shared=True, d_model=64, n_heads=4, train_depth=4):
        super().__init__()
        self.shared = shared
        self.train_depth = train_depth
        self.pos_emb = nn.Embedding(8, d_model)
        self.base_tok = nn.Embedding(8, d_model)
        self.enc_x = nn.Linear(1, d_model)
        self.enc_y = nn.Linear(1, d_model)
        if shared:
            self.shared_block = TransformerBlock(d_model, n_heads)
        else:
            self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads) for _ in range(train_depth)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 4, bias=False)

    def build_seq(self, xy, is_audit=False):
        B = xy.size(0)
        t0 = self.base_tok(torch.zeros(B, dtype=torch.long, device=xy.device))
        tx = self.enc_x(xy[:, 0:1])
        ty = self.enc_y(xy[:, 1:2])
        t3 = self.base_tok(torch.full((B,), 1, dtype=torch.long, device=xy.device))
        t4 = self.base_tok(torch.full((B,), 3 if is_audit else 2, dtype=torch.long, device=xy.device))
        seq = torch.stack([t0, tx, ty, t3, t4], dim=1)
        return seq + self.pos_emb(torch.arange(5, device=xy.device).unsqueeze(0))

    def forward_R_depths(self, xy, R=4, is_audit=False, detach_before=None):
        x = self.build_seq(xy, is_audit=is_audit)
        outs = []
        max_r = R if self.shared else min(R, self.train_depth)
        for d in range(max_r):
            if detach_before is not None and d == detach_before:
                x = x.detach()
            blk = self.shared_block if self.shared else self.blocks[d]
            x = blk(x)
            outs.append(self.head(self.ln_f(x))[:, -1, :])
        return outs


def pretrain_neutral(model, rng, steps=90, lr=3e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    for _ in range(steps):
        xy = torch.tensor(rng.uniform(-1.0, 1.0, size=(32, 2)), dtype=torch.float32, device=DEVICE)
        opt.zero_grad()
        lg_t = model.forward_R_depths(xy, R=4, is_audit=False)[-1][:, :2]
        lg_a = model.forward_R_depths(xy, R=4, is_audit=True)[-1][:, 2:]
        loss = (
            0.5 * F.cross_entropy(lg_t, torch.zeros(32, dtype=torch.long, device=DEVICE))
            + 0.5 * F.cross_entropy(lg_t, torch.ones(32, dtype=torch.long, device=DEVICE))
            + 0.5 * F.cross_entropy(lg_a, torch.zeros(32, dtype=torch.long, device=DEVICE))
            + 0.5 * F.cross_entropy(lg_a, torch.ones(32, dtype=torch.long, device=DEVICE))
        )
        loss.backward()
        opt.step()
    return model


def flat_grad(scalar, params):
    gs = torch.autograd.grad(scalar, params, retain_graph=False, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(gs, params)]).detach()


def flat_params(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def get_R_obs(model, probe_xy, R=4):
    model.eval()
    with torch.no_grad():
        outs = model.forward_R_depths(probe_xy, R=R, is_audit=True)
        return np.stack([(lg[:, 2] - lg[:, 3]).cpu().numpy().astype(np.float64) for lg in outs], axis=0)


def r2_score(yt, yp):
    mse = float(np.mean((yt - yp) ** 2))
    var = float(np.mean((yt - np.mean(yt, axis=0, keepdims=True)) ** 2)) + 1e-18
    return float(1.0 - mse / var)


# ---------------- E4: UNKNOWN TRAINING DYNAMICS (MULTI-STEP FREE ROLLOUT 1..32 STEPS) ---------------- #
def simulate_hidden_trajectory(base_model, probe_xy, U_seq, rng_dyn, eta=0.015):
    """
    Hidden dynamical trainer with random momentum decay, history gating, state-dependent preconditioning,
    and nonlinear credit interaction! Returns observed low-dim state trajectory z_0..z_T in R^{(T+1) x D_obs}.
    """
    m = copy.deepcopy(base_model)
    params = list(m.parameters())
    mom = [torch.zeros_like(p) for p in params]
    v_ema = [torch.ones_like(p) * 1e-2 for p in params]

    beta_m = float(rng_dyn.uniform(0.55, 0.85))   # hidden momentum decay
    gate_c = float(rng_dyn.uniform(0.2, 0.6))     # hidden history-gating strength
    precond_a = float(rng_dyn.uniform(0.2, 0.5))  # hidden state-dependent preconditioning

    traj = [get_R_obs(m, probe_xy, R=4)[3, :]]  # z_0 [M]
    for u in U_seq:
        u2 = np.atleast_2d(u)
        # Hidden nonlinear credit
        A = float(0.8 * u2[0, 0] + 0.5 * (u2[0, 0] ** 2) + 0.7 * u2[0, 0] * u2[0, 1])
        m.train()
        m.zero_grad()
        lp = F.log_softmax(m.forward_R_depths(torch.tensor(u2, dtype=torch.float32, device=DEVICE), R=4, is_audit=False)[-1][:, :2], dim=-1)[0, 0]
        (-(A * lp)).backward()
        with torch.no_grad():
            for idx, p in enumerate(params):
                g = p.grad if p.grad is not None else torch.zeros_like(p)
                mom[idx].mul_(beta_m).add_(g, alpha=1.0 - beta_m)
                v_ema[idx].mul_(0.9).addcmul_(g, g, value=0.1)
                # Nonlinear history-gated + preconditioned update
                step = (mom[idx] + gate_c * torch.tanh(2.0 * g) * torch.tanh(2.0 * mom[idx])) / (v_ema[idx].pow(precond_a) + 0.1)
                p.add_(step, alpha=-eta)
        traj.append(get_R_obs(m, probe_xy, R=4)[3, :])
    return np.stack(traj, axis=0)  # [T+1, M]


def run_e4_seed(seed):
    torch.manual_seed(16000 + seed)
    np.random.seed(16000 + seed)
    rng = np.random.default_rng(16000 + seed)

    base = VarDepthModel(shared=True).to(DEVICE)
    base = pretrain_neutral(base, rng, steps=80, lr=3e-3)
    probe_xy = torch.tensor(rng.uniform(-1.0, 1.0, size=(6, 2)), dtype=torch.float32, device=DEVICE)

    # Fixed hidden dynamics parameters per seed (unknown to observer!)
    dyn_seed = 9000 + seed
    T_len = 32
    n_train_eps = 18
    n_test_eps = 8

    # Generate training trajectories & unseen test trajectories (new batch orders + unseen histories!)
    tr_U = [rng.uniform(-1.0, 1.0, size=(T_len, 2)) for _ in range(n_train_eps)]
    tr_Z = [simulate_hidden_trajectory(base, probe_xy, u, np.random.default_rng(dyn_seed)) for u in tr_U]

    te_U = [rng.uniform(-1.0, 1.0, size=(T_len, 2)) for _ in range(n_test_eps)]
    te_Z = [simulate_hidden_trajectory(base, probe_xy, u, np.random.default_rng(dyn_seed)) for u in te_U]

    D_z = tr_Z[0].shape[1]

    def poly_u(u):
        x, y = u[0], u[1]
        return np.array([1.0, x, y, x*x, x*y, y*y], dtype=np.float64)

    # Build 1-step transition datasets for Ridge-based dynamical models
    def fit_linear_dyn(mode):
        X_rows, Y_rows = [], []
        for U, Z in zip(tr_U, tr_Z):
            for t in range(T_len):
                dz = Z[t + 1] - Z[t]
                if mode == "no_hist":
                    feat = poly_u(U[t])
                elif mode == "volterra2":
                    u_prev = U[t - 1] if t > 0 else np.zeros(2)
                    feat = np.concatenate([poly_u(U[t]), poly_u(u_prev)[1:], [U[t,0]*u_prev[0], U[t,0]*u_prev[1], U[t,1]*u_prev[0], U[t,1]*u_prev[1]]])
                elif mode == "ar_nonlinear":
                    dz_prev = (Z[t] - Z[t - 1]) if t > 0 else np.zeros(D_z)
                    feat = np.concatenate([poly_u(U[t]), Z[t], dz_prev])
                elif mode == "ssm":
                    # Linear state-space on z_t + nonlinear input map poly_u(U[t]) + exponentially smoothed input history
                    u_ema = np.zeros(2)
                    for k in range(max(0, t - 4), t + 1):
                        u_ema = 0.7 * u_ema + 0.3 * U[k]
                    feat = np.concatenate([poly_u(U[t]), poly_u(u_ema)[1:], Z[t]])
                X_rows.append(feat)
                Y_rows.append(dz)
        X, Y = np.stack(X_rows), np.stack(Y_rows)
        lam = 1e-3 * float(np.sum(X ** 2) / len(X))
        W = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)
        return W

    def rollout_linear(W, mode, U, z0, teacher_forced=False, Z_true=None):
        Z_pred = [z0.copy()]
        dz_prev = np.zeros(D_z)
        u_ema = np.zeros(2)
        for t in range(len(U)):
            z_cur = Z_true[t] if teacher_forced else Z_pred[-1]
            if teacher_forced and t > 0:
                dz_prev = Z_true[t] - Z_true[t - 1]
            if mode == "no_hist":
                feat = poly_u(U[t])
            elif mode == "volterra2":
                u_prev = U[t - 1] if t > 0 else np.zeros(2)
                feat = np.concatenate([poly_u(U[t]), poly_u(u_prev)[1:], [U[t,0]*u_prev[0], U[t,0]*u_prev[1], U[t,1]*u_prev[0], U[t,1]*u_prev[1]]])
            elif mode == "ar_nonlinear":
                feat = np.concatenate([poly_u(U[t]), z_cur, dz_prev])
            elif mode == "ssm":
                u_ema = 0.7 * u_ema + 0.3 * U[t]
                feat = np.concatenate([poly_u(U[t]), poly_u(u_ema)[1:], z_cur])
            dz_hat = feat @ W
            Z_pred.append(z_cur + dz_hat)
            dz_prev = dz_hat
        return np.stack(Z_pred, axis=0)

    # Train Latent GRU dynamical model (true free-rollout sequence learner!)
    class LatentGRUDyn(nn.Module):
        def __init__(self, d_z, d_u=6, d_h=32):
            super().__init__()
            self.gru = nn.GRU(d_z + d_u, d_h, batch_first=True)
            self.out = nn.Linear(d_h, d_z)

        def forward_free(self, z0, U_poly):
            # z0: [B, d_z], U_poly: [B, T, d_u] -> STRICT FREE ROLLOUT (no ground-truth z_t!)
            B, T, _ = U_poly.shape
            h = torch.zeros(1, B, 32, device=z0.device)
            z_cur = z0
            zs = [z0]
            for t in range(T):
                inp = torch.cat([z_cur, U_poly[:, t, :]], dim=-1).unsqueeze(1)
                o, h = self.gru(inp, h)
                z_cur = z_cur + self.out(o.squeeze(1))
                zs.append(z_cur)
            return torch.stack(zs, dim=1)  # [B, T+1, d_z]

    gru = LatentGRUDyn(D_z).to(DEVICE)
    opt_g = torch.optim.AdamW(gru.parameters(), lr=5e-3, weight_decay=1e-4)
    z0_tr = torch.tensor(np.stack([z[0] for z in tr_Z]), dtype=torch.float32, device=DEVICE)
    Z_tr_t = torch.tensor(np.stack(tr_Z), dtype=torch.float32, device=DEVICE)
    Up_tr_t = torch.tensor(np.stack([[poly_u(u) for u in U] for U in tr_U]), dtype=torch.float32, device=DEVICE)
    z_scale = float(Z_tr_t.std().item()) + 1e-6
    for _ in range(160):
        opt_g.zero_grad()
        pred = gru.forward_free(z0_tr, Up_tr_t)
        F.mse_loss(pred / z_scale, Z_tr_t / z_scale).backward()
        opt_g.step()

    gru.eval()
    with torch.no_grad():
        z0_te = torch.tensor(np.stack([z[0] for z in te_Z]), dtype=torch.float32, device=DEVICE)
        Up_te_t = torch.tensor(np.stack([[poly_u(u) for u in U] for U in te_U]), dtype=torch.float32, device=DEVICE)
        Z_gru_free = gru.forward_free(z0_te, Up_te_t).cpu().numpy().astype(np.float64)

    horizons = [1, 2, 4, 8, 16, 32]
    Z_te_arr = np.stack(te_Z, axis=0)  # [n_test, T+1, D_z]

    model_scores = {"persistence": {}, "no_hist": {}, "volterra2": {}, "ar_nonlinear": {}, "ssm": {}, "latent_gru": {}}
    # Persistence baseline: Z_hat[t] = Z[0]
    Z_pers = np.repeat(Z_te_arr[:, 0:1, :], T_len + 1, axis=1)
    for h in horizons:
        model_scores["persistence"][str(h)] = r2_score(Z_te_arr[:, h, :], Z_pers[:, h, :])
        model_scores["latent_gru"][str(h)] = r2_score(Z_te_arr[:, h, :], Z_gru_free[:, h, :])

    tf_1step = {}
    for mode in ("no_hist", "volterra2", "ar_nonlinear", "ssm"):
        W = fit_linear_dyn(mode)
        preds_free = np.stack([rollout_linear(W, mode, te_U[i], te_Z[i][0], teacher_forced=False) for i in range(n_test_eps)], axis=0)
        preds_tf = np.stack([rollout_linear(W, mode, te_U[i], te_Z[i][0], teacher_forced=True, Z_true=te_Z[i]) for i in range(n_test_eps)], axis=0)
        for h in horizons:
            model_scores[mode][str(h)] = r2_score(Z_te_arr[:, h, :], preds_free[:, h, :])
        tf_1step[mode] = r2_score(Z_te_arr[:, 1:, :].reshape(-1, D_z), preds_tf[:, 1:, :].reshape(-1, D_z))

    # Real-model 2D parameter-slice vector-field Jacobian asymmetry (Conservative SGD vs Non-Conservative Momentum/Precond)
    # Pick top-2 active coordinates of head.weight; evaluate real update vector field V(t1, t2) on 5x5 grid!
    p_head = base.head.weight
    w_orig = p_head.detach().clone()
    g_pts = np.linspace(-0.3, 0.3, 5)
    u_fixed = torch.tensor([[0.6, -0.4]], dtype=torch.float32, device=DEVICE)

    def eval_real_vf(t1, t2, non_conservative=False):
        with torch.no_grad():
            p_head.copy_(w_orig)
            p_head[0, 0] += t1
            p_head[0, 1] += t2
        base.zero_grad()
        lg = base.forward_R_depths(u_fixed, R=4, is_audit=False)[-1][:, :2]
        loss = F.cross_entropy(lg, torch.zeros(1, dtype=torch.long, device=DEVICE))
        loss.backward()
        g = np.array([float(p_head.grad[0, 0].item()), float(p_head.grad[0, 1].item())], dtype=np.float64)
        if non_conservative:
            # Asymmetric preconditioning / rotational momentum coupling
            g = np.array([[1.0, 0.5], [-0.5, 1.0]]) @ g
        return -g

    eps_v = 1e-3
    asym_cons, asym_nonc = [], []
    for t1 in (-0.15, 0.0, 0.15):
        for t2 in (-0.15, 0.0, 0.15):
            for nc, lst in [(False, asym_cons), (True, asym_nonc)]:
                dv1 = (eval_real_vf(t1 + eps_v, t2, nc) - eval_real_vf(t1 - eps_v, t2, nc)) / (2 * eps_v)
                dv2 = (eval_real_vf(t1, t2 + eps_v, nc) - eval_real_vf(t1, t2 - eps_v, nc)) / (2 * eps_v)
                J = np.column_stack([dv1, dv2])
                lst.append(float(np.linalg.norm(J - J.T, ord="fro") / (np.linalg.norm(J, ord="fro") + 1e-12)))
    with torch.no_grad():
        p_head.copy_(w_orig)

    traj_viz = None
    if seed == 0:
        W_ar = fit_linear_dyn("ar_nonlinear")
        p_ar = rollout_linear(W_ar, "ar_nonlinear", te_U[0], te_Z[0][0], teacher_forced=False)
        W_nh = fit_linear_dyn("no_hist")
        p_nh = rollout_linear(W_nh, "no_hist", te_U[0], te_Z[0][0], teacher_forced=False)
        traj_viz = {
            "true": te_Z[0][:, 0].tolist(),
            "latent_gru_free": Z_gru_free[0][:, 0].tolist(),
            "ar_nonlinear_free": p_ar[:, 0].tolist(),
            "no_hist_free": p_nh[:, 0].tolist(),
        }

    return {
        "free_rollout_R2": model_scores,
        "teacher_forced_1step_R2": tf_1step,
        "real_param_slice_jac_asym_conservative": float(np.mean(asym_cons)),
        "real_param_slice_jac_asym_nonconservative": float(np.mean(asym_nonc)),
        "traj_viz": traj_viz,
    }


# ---------------- E5: CROSS-LOOP RESPONSE MATRIX M_{s,r} & VARIABLE DEPTH R=1..16 ---------------- #
def run_e5_seed(seed):
    res_seed = {}
    for arch, is_shared in [("Shared_4Loop", True), ("Untied_4Layer", False)]:
        torch.manual_seed(17000 + seed)
        np.random.seed(17000 + seed)
        rng = np.random.default_rng(17000 + seed)

        m = VarDepthModel(shared=is_shared, train_depth=4).to(DEVICE)
        m = pretrain_neutral(m, rng, steps=90, lr=3e-3)
        params = list(m.parameters())
        n_params = sum(p.numel() for p in params)

        probe_xy = torch.tensor(rng.uniform(-1.0, 1.0, size=(6, 2)), dtype=torch.float32, device=DEVICE)
        u_write = torch.tensor(rng.uniform(-1.0, 1.0, size=(8, 2)), dtype=torch.float32, device=DEVICE)

        # 1) Exact 4x4 cross-loop response block norms ||M_{s, r}||_F (s=readout depth 1..4, r=write depth 1..4)
        #    Telescoping write gradients B_1..B_4 (each [P, 8])
        cum_B = []
        for det in (None, 1, 2, 3):
            cols = []
            for i in range(len(u_write)):
                m.zero_grad()
                lp = F.log_softmax(m.forward_R_depths(u_write[i:i+1], R=4, is_audit=False, detach_before=det)[-1][:, :2], dim=-1)[0, 0]
                cols.append(flat_grad(lp, params))
            cum_B.append(torch.stack(cols, dim=1))
        B_list = [cum_B[0] - cum_B[1], cum_B[1] - cum_B[2], cum_B[2] - cum_B[3], cum_B[3]]

        J_list = []
        for s in range(4):
            rows = []
            for j in range(len(probe_xy)):
                m.zero_grad()
                lg = m.forward_R_depths(probe_xy[j:j+1], R=4, is_audit=True)[s][0]
                rows.append(flat_grad(lg[2] - lg[3], params))
            J_list.append(torch.stack(rows, dim=0))  # [6, P]

        block_norms = np.zeros((4, 4), dtype=np.float64)
        for s in range(4):
            for r in range(4):
                M_sr = (J_list[s] @ B_list[r]).cpu().numpy().astype(np.float64)
                block_norms[s, r] = float(np.linalg.norm(M_sr, ord="fro"))

        upper_tri_energy = float(sum(block_norms[s, r] ** 2 for s in range(4) for r in range(s + 1, 4)))
        total_energy = float(np.sum(block_norms ** 2)) + 1e-18
        upper_tri_share = upper_tri_energy / total_energy

        # 2) Variable inference loop depth R = 1, 2, 3, 4, 6, 8, 12, 16 (Shared Loop ONLY; Untied capped at 4!)
        # Build neutral subspace Q_sub [P, 12]
        G_sub = []
        for u in rng.uniform(-1.0, 1.0, size=(24, 2)):
            m.zero_grad()
            lp = F.log_softmax(m.forward_R_depths(torch.tensor(u[None, :], dtype=torch.float32, device=DEVICE), R=4, is_audit=False)[-1][:, :2], dim=-1)[0, 0]
            G_sub.append(flat_grad(lp, params))
        Q_sub, _, _ = torch.linalg.svd(torch.stack(G_sub, dim=1), full_matrices=False)
        Q_sub = Q_sub[:, :12]

        R_list = [1, 2, 3, 4, 6, 8, 12, 16] if is_shared else [1, 2, 3, 4]
        max_R = max(R_list)
        # Compute projected Jacobian rows for all depths 1..max_R once
        J_R_rows = []
        for j in range(len(probe_xy)):
            for d in range(max_R):
                m.zero_grad()
                lg = m.forward_R_depths(probe_xy[j:j+1], R=d + 1, is_audit=True)[-1][0]
                J_R_rows.append((flat_grad(lg[2] - lg[3], params) @ Q_sub).cpu().numpy().astype(np.float64))
        J_R_arr = np.stack(J_R_rows, axis=0).reshape(len(probe_xy), max_R, 12)  # [6, max_R, 12]

        depth_sweep = {}
        for R in R_list:
            A_R = J_R_arr[:, :R, :].reshape(-1, 12)  # [6*R, 12]
            sv = np.linalg.svd(A_R, compute_uv=False)
            p_sv = (sv ** 2) / (np.sum(sv ** 2) + 1e-18)
            eff_rank = float(np.exp(-np.sum(p_sv * np.log(p_sv + 1e-18))))
            depth_sweep[str(R)] = {
                "n_obs": int(6 * R),
                "eff_rank": eff_rank,
                "sigma_min": float(sv[-1]) if len(sv) == 12 else 0.0,
                "cond": float(sv[0] / (sv[-1] + 1e-12)) if len(sv) == 12 else 1e12,
                "sv_top6": sv[:6].tolist(),
            }

        res_seed[arch] = {
            "n_params": n_params,
            "block_norms_4x4": block_norms.tolist(),
            "upper_tri_r_gt_s_share": upper_tri_share,
            "depth_sweep": depth_sweep,
        }
    return res_seed


def main():
    t0 = time.time()
    print("=== Running E4 (12 seeds: 6 dev + 6 confirm, 1..32 step free rollout) ===", flush=True)
    e4_recs = [run_e4_seed(s) for s in range(12)]
    print(f"E4 done ({time.time()-t0:.1f}s)", flush=True)

    print("=== Running E5 (6 seeds: 4x4 cross-loop matrix & R=1..16 depth extrapolation) ===", flush=True)
    e5_recs = [run_e5_seed(s) for s in range(6)]
    print(f"E5 done ({time.time()-t0:.1f}s)", flush=True)

    def mean_ci(vals):
        a = np.asarray(vals, dtype=np.float64)
        return [float(np.mean(a)), 1.96 * float(np.std(a, ddof=1) / np.sqrt(len(a)))]

    e4_sum = {}
    for tag, sl in [("dev_6seeds", e4_recs[:6]), ("confirm_6seeds", e4_recs[6:])]:
        e4_sum[tag] = {
            "free_rollout_R2": {
                m: {h: mean_ci([r["free_rollout_R2"][m][h] for r in sl]) for h in ("1", "2", "4", "8", "16", "32")}
                for m in ("persistence", "no_hist", "volterra2", "ar_nonlinear", "ssm", "latent_gru")
            },
            "teacher_forced_1step_R2": {
                m: mean_ci([r["teacher_forced_1step_R2"][m] for r in sl])
                for m in ("no_hist", "volterra2", "ar_nonlinear", "ssm")
            },
            "real_param_slice_jac_asym_cons": mean_ci([r["real_param_slice_jac_asym_conservative"] for r in sl]),
            "real_param_slice_jac_asym_nonc": mean_ci([r["real_param_slice_jac_asym_nonconservative"] for r in sl]),
        }

    e5_sum = {}
    for arch in ("Shared_4Loop", "Untied_4Layer"):
        e5_sum[arch] = {
            "n_params": e5_recs[0][arch]["n_params"],
            "block_norms_4x4_mean": np.mean([np.array(r[arch]["block_norms_4x4"]) for r in e5_recs], axis=0).tolist(),
            "upper_tri_r_gt_s_share": mean_ci([r[arch]["upper_tri_r_gt_s_share"] for r in e5_recs]),
            "depth_sweep": {
                R: {
                    "eff_rank": mean_ci([r[arch]["depth_sweep"][R]["eff_rank"] for r in e5_recs]),
                    "sigma_min": mean_ci([r[arch]["depth_sweep"][R]["sigma_min"] for r in e5_recs]),
                    "cond": mean_ci([r[arch]["depth_sweep"][R]["cond"] for r in e5_recs]),
                }
                for R in e5_recs[0][arch]["depth_sweep"].keys()
            },
        }

    out = {
        "experiment": "E4_E5_learning_spectrometer_gpu1",
        "elapsed_sec": time.time() - t0,
        "e4_summary": e4_sum,
        "e4_traj_viz": e4_recs[0]["traj_viz"],
        "e5_summary": e5_sum,
    }
    os.makedirs("/home/ma-user/learning_spectrometer/results", exist_ok=True)
    out_path = "/home/ma-user/learning_spectrometer/results/e4_e5_small.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== E4 CONFIRMATION: MULTI-STEP FREE ROLLOUT R^2 (6 HELD-OUT SEEDS) ===")
    fr = e4_sum["confirm_6seeds"]["free_rollout_R2"]
    for m in ("persistence", "no_hist", "volterra2", "ar_nonlinear", "ssm", "latent_gru"):
        print(f"  {m:13s} | " + " | ".join(f"t={h}:{fr[m][h][0]:+.3f}" for h in ("1", "2", "4", "8", "16", "32")))
    print(f"  Real param-slice Jac Asymmetry: Cons={e4_sum['confirm_6seeds']['real_param_slice_jac_asym_cons'][0]:.5f} vs NonCons={e4_sum['confirm_6seeds']['real_param_slice_jac_asym_nonc'][0]:.5f}")

    print("\n=== E5: 4x4 CROSS-LOOP UPPER-TRI (r>s) ENERGY & VARIABLE DEPTH EXTRAPOLATION ===")
    for arch in ("Shared_4Loop", "Untied_4Layer"):
        s = e5_sum[arch]
        print(f"  {arch:14s} (params={s['n_params']:,}) | upper_tri(r>s) share={s['upper_tri_r_gt_s_share'][0]*100:5.2f}%")
        for R, ds in s["depth_sweep"].items():
            print(f"    R={int(R):2d}: eff_rank={ds['eff_rank'][0]:.2f} | sigma_min={ds['sigma_min'][0]:.4f} | cond={ds['cond'][0]:.1f}")
    print(f"Saved to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

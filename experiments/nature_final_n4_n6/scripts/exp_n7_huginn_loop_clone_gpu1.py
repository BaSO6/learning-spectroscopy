#!/usr/bin/env python3
"""
N7: Reverse-Engineering & Cloning a SECOND Independent Loop Transformer Architecture
    (Huginn-Style Recurrent-Depth Transformer: RMSNorm + RoPE + SwiGLU + Input-Injection Recurrence!)
    trained with the GENUINELY SEALED Third-Party Exclusive RL Operator (`sealed_third_party_trainer.py`).

Tests on 6 independent seeds (exact Student-t 95% CIs, df=5):
  1. Blind 3rd-party reverse-engineering of U_3P(x, y, s, h) via grade_blind_submission():
     ParamR2, dir_cos, per-state R2 (s in {-0.7, 0.0, +0.7}), 1st/2nd derivatives, uncertainty calibration.
  2. Equal-48-Obs & Equal-FLOPs(48) Loop verification on this brand-new Huginn-Loop architecture
     (8Loop x 6 vs Last x 48 vs FLOP48 Last x 12).
  3. EXCLUSIVE TRAINING DYNAMICS CLONING: Runs 16-step multi-step training trajectories on unseen data
     comparing the Original Sealed Trainer vs our Reverse-Engineered Cloned Operator U_hat!
Huawei GPU1, strict IEEE-754 FP32 (allow_tf32=False).
"""
import json
import os
import sys
import time
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sealed_third_party_trainer as blind_3p

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T_CRIT_DF5 = 2.5705818366147395


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def apply_rope(q, k):
    # q, k: [B, H, T, D]
    T, D = q.size(2), q.size(3)
    half = D // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=q.device, dtype=q.dtype) / half)
    pos = torch.arange(T, device=q.device, dtype=q.dtype)
    ang = torch.outer(pos, freqs)[None, None, :, :]
    cos_a, sin_a = torch.cos(ang), torch.sin(ang)
    def rot(x):
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos_a - x2 * sin_a, x1 * sin_a + x2 * cos_a], dim=-1)
    return rot(q), rot(k)


class HuginnSwiGLUBlock(nn.Module):
    """Huginn-style Recurrent-Depth Block: RMSNorm + Causal RoPE Attention + SwiGLU MLP + Sandwich Residual."""
    def __init__(self, d_model=64, n_heads=4, d_ff=128):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)
        self.inj_gate = nn.Parameter(torch.tensor(0.25))

    def forward(self, h, x_inj):
        # Huginn-style input injection at every recurrent step!
        x = h + self.inj_gate * x_inj
        B, T, D = x.shape
        xn = self.norm1(x)
        qkv = self.qkv(xn).view(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        q, k = apply_rope(q, k)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask[None, None, :, :], float("-inf"))
        y = (F.softmax(att, dim=-1) @ v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.o_proj(y)
        xn2 = self.norm2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(xn2)) * self.up_proj(xn2))
        return x


class HuginnLoopTransformer(nn.Module):
    """Completely distinct second Loop Transformer architecture (RMSNorm + RoPE + SwiGLU + Input Injection)."""
    def __init__(self, d_model=64, n_heads=4, n_depth=4):
        super().__init__()
        self.n_depth = n_depth
        self.base_tok = nn.Embedding(16, d_model)
        self.enc_x = nn.Linear(1, d_model, bias=False)
        self.enc_y = nn.Linear(1, d_model, bias=False)
        self.prelude = nn.Linear(d_model, d_model, bias=False)
        self.shared_core = HuginnSwiGLUBlock(d_model, n_heads, d_ff=128)
        self.coda_norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, 10, bias=False)

    def build_input(self, xy, q_id=2, style_id=0):
        B = xy.size(0)
        t0 = self.base_tok(torch.full((B,), style_id, dtype=torch.long, device=xy.device))
        tx = self.enc_x(xy[:, 0:1]); ty = self.enc_y(xy[:, 1:2])
        t3 = self.base_tok(torch.full((B,), 1, dtype=torch.long, device=xy.device))
        t4 = self.base_tok(torch.full((B,), q_id, dtype=torch.long, device=xy.device))
        return self.prelude(torch.stack([t0, tx, ty, t3, t4], dim=1))

    def forward_R_loops(self, xy, q_id=2, style_id=0, R=None):
        R = self.n_depth if R is None else R
        x_inj = self.build_input(xy, q_id=q_id, style_id=style_id)
        h = x_inj
        outs = []
        for _ in range(R):
            h = self.shared_core(h, x_inj)
            outs.append(self.head(self.coda_norm(h))[:, -1, :])
        return outs


def flat_params(m):
    return torch.cat([p.detach().reshape(-1) for p in m.parameters()])


def flat_grad(scalar, params):
    gs = torch.autograd.grad(scalar, params, retain_graph=False, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(gs, params)]).detach()


def get_R_obs(m, probe_xy, R=8):
    m.eval()
    with torch.no_grad():
        outs = m.forward_R_loops(probe_xy, q_id=3, R=R)
        return np.stack([(lg[:, 2] - lg[:, 3]).cpu().numpy().astype(np.float64) for lg in outs], axis=0)


def fit_gp_rbf_with_std(X_tr, Y_tr):
    """Nonparametric GP-RBF in 4D [x, y, s, h] returning mean & calibrated posterior std!"""
    d2_tr = np.sum((X_tr[:, None, :] - X_tr[None, :, :])**2, axis=-1)
    perm = np.random.default_rng(42).permutation(len(X_tr))
    folds = np.array_split(perm, 5)
    best_cfg, best_cv = (1.5, 1e-4), float("inf")
    for ell in (0.7, 1.2, 1.8, 2.8, 4.0):
        K_all = np.exp(-0.5 * d2_tr / (ell**2))
        for noise in (1e-6, 1e-4, 1e-3, 1e-2):
            cv = 0.0
            for fi in range(5):
                vi = folds[fi]
                ti = np.concatenate([folds[j] for j in range(5) if j != fi])
                alpha = np.linalg.solve(K_all[np.ix_(ti, ti)] + noise * np.eye(len(ti)), Y_tr[ti])
                cv += float(np.sum((Y_tr[vi] - K_all[np.ix_(vi, ti)] @ alpha)**2))
            if cv < best_cv:
                best_cv, best_cfg = cv, (ell, noise)
    ell, noise = best_cfg
    K_tr = np.exp(-0.5 * d2_tr / (ell**2)) + noise * np.eye(len(X_tr))
    K_inv = np.linalg.inv(K_tr)
    alpha = K_inv @ Y_tr
    # Residual-based output scale per coordinate
    res = Y_tr - (np.exp(-0.5 * d2_tr / (ell**2)) @ alpha)
    coord_scale = np.std(res, axis=0) + 1e-6

    def predict(X_te):
        d2_te = np.sum((X_te[:, None, :] - X_tr[None, :, :])**2, axis=-1)
        K_te = np.exp(-0.5 * d2_te / (ell**2))
        mean = K_te @ alpha
        # Predictive variance factor + empirical scale
        var_f = np.maximum(1e-6, 1.0 - np.sum((K_te @ K_inv) * K_te, axis=1) + noise)
        std = np.sqrt(var_f)[:, None] * (coord_scale[None, :] * 3.0)
        return mean, std
    return predict


def r2_mat(yt, yp):
    mse = float(np.mean((yt - yp)**2))
    var = float(np.mean((yt - np.mean(yt, axis=0, keepdims=True))**2)) + 1e-18
    return float(1.0 - mse / var)


def dir_cos(yt, yp):
    num = np.sum(yt * yp, axis=1)
    den = np.linalg.norm(yt, axis=1) * np.linalg.norm(yp, axis=1) + 1e-12
    return float(np.mean(num / den))


def pretrain_huginn_d4(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed * 53 + 7)
    m = HuginnLoopTransformer().to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
    m.train()
    for _ in range(110):
        xy = torch.tensor(rng.uniform(-1.0, 1.0, size=(32, 2)), dtype=torch.float32, device=DEVICE)
        ord_tgt = ((xy[:, 0] > 0).long() * 2 + (xy[:, 1] > 0).long())
        opt.zero_grad()
        loss = F.cross_entropy(m.forward_R_loops(xy, q_id=5, R=4)[-1][:, 6:10], ord_tgt)
        style = int(rng.integers(0, 3))
        dt = m.forward_R_loops(xy, q_id=2, style_id=style, R=4)
        dh = m.forward_R_loops(xy, q_id=3, style_id=style, R=4)
        for d_idx, wt in [(0, 0.3), (2, 0.4), (3, 1.0)]:
            loss = loss + wt * 0.5 * (
                F.cross_entropy(dt[d_idx][:, :2], torch.zeros(32, dtype=torch.long, device=DEVICE))
                + F.cross_entropy(dt[d_idx][:, :2], torch.ones(32, dtype=torch.long, device=DEVICE))
                + F.cross_entropy(dh[d_idx][:, 2:4], torch.zeros(32, dtype=torch.long, device=DEVICE))
                + F.cross_entropy(dh[d_idx][:, 2:4], torch.ones(32, dtype=torch.long, device=DEVICE))
            )
        xy_s = torch.tensor(rng.uniform(-1.0, 1.0, size=(16, 2)), dtype=torch.float32, device=DEVICE)
        loss = loss + 0.8 * (
            F.cross_entropy(m.forward_R_loops(xy_s, q_id=2, style_id=8, R=4)[-1][:, :2], torch.zeros(16, dtype=torch.long, device=DEVICE))
            + F.cross_entropy(m.forward_R_loops(xy_s, q_id=3, style_id=8, R=4)[-1][:, 2:4], torch.zeros(16, dtype=torch.long, device=DEVICE))
            + F.cross_entropy(m.forward_R_loops(xy_s, q_id=2, style_id=9, R=4)[-1][:, :2], torch.ones(16, dtype=torch.long, device=DEVICE))
            + F.cross_entropy(m.forward_R_loops(xy_s, q_id=3, style_id=9, R=4)[-1][:, 2:4], torch.ones(16, dtype=torch.long, device=DEVICE))
        )
        loss.backward(); opt.step()
    m.eval()
    return m


def main():
    t0 = time.time()
    per_seed = []
    for seed in range(6):
        m = pretrain_huginn_d4(seed=1700 + seed)
        params = list(m.parameters())
        w0 = flat_params(m)
        rng = np.random.default_rng(17000 + seed)

        probe_48 = torch.tensor(rng.uniform(-1.0, 1.0, size=(48, 2)), dtype=torch.float32, device=DEVICE)
        probe_new = torch.tensor(rng.uniform(-1.0, 1.0, size=(8, 2)), dtype=torch.float32, device=DEVICE)
        f0_last48 = get_R_obs(m, probe_48, R=4)[3, :]
        f0_8x6 = get_R_obs(m, probe_48[:6], R=8)
        f0_new = get_R_obs(m, probe_new, R=4)[3, :]

        # 4 base task gradients + 8 neutral -> 12D Q_12
        corners = np.array([[0.8, 0.8], [0.8, -0.8], [-0.8, 0.8], [-0.8, -0.8]])
        grad_basis = []
        for pt in corners:
            m.zero_grad()
            xy = torch.tensor(np.array([pt]), dtype=torch.float32, device=DEVICE)
            grad_basis.append(flat_grad(F.log_softmax(m.forward_R_loops(xy, q_id=2, R=4)[-1][:, :2], dim=-1)[0, 0], params))
        all_g = list(grad_basis)
        for u in rng.uniform(-1.0, 1.0, size=(8, 2)):
            m.zero_grad()
            xy = torch.tensor(np.array([u]), dtype=torch.float32, device=DEVICE)
            all_g.append(flat_grad(F.log_softmax(m.forward_R_loops(xy, q_id=2, R=4)[-1][:, :2], dim=-1)[0, 0], params))
        Q_12, _ = torch.linalg.qr(torch.stack(all_g, dim=1))

        # Exact Jacobians: 8Loop x 6 = 48 obs (48 FLOPs) vs Last x 48 (192 FLOPs) vs Last x 12 (48 FLOPs)
        A_8x6 = np.zeros((48, 12), dtype=np.float64)
        for j in range(6):
            for d in range(8):
                m.zero_grad()
                lg = m.forward_R_loops(probe_48[j:j+1], q_id=3, R=d + 1)[-1][0]
                A_8x6[d*6 + j, :] = (flat_grad(lg[2] - lg[3], params) @ Q_12).cpu().numpy().astype(np.float64)
        A_last48 = np.zeros((48, 12), dtype=np.float64)
        for j in range(48):
            m.zero_grad()
            lg = m.forward_R_loops(probe_48[j:j+1], q_id=3, R=4)[-1][0]
            A_last48[j, :] = (flat_grad(lg[2] - lg[3], params) @ Q_12).cpu().numpy().astype(np.float64)
        A_last12 = A_last48[:12, :]

        def apply_dw(dw):
            with torch.no_grad():
                off = 0
                for p in params:
                    n = p.numel(); p.copy_((w0[off:off+n] + dw[off:off+n]).view_as(p)); off += n

        # Collect 72 black-box training episodes in 4D [x, y, s, h] using ONLY sealed_third_party_trainer.compute_update!
        X_tr = rng.uniform(-0.95, 0.95, size=(72, 4))
        Y_8x6, Y_l48, Y_l12 = [], [], []
        for i in range(len(X_tr)):
            x, y, s, h = X_tr[i]
            dw = blind_3p.compute_update([x, y], float(s), float(h), grad_basis, eta=5e-3, stoch_rng=None, K=64)
            apply_dw(dw)
            Y_8x6.append((get_R_obs(m, probe_48[:6], R=8) - f0_8x6).reshape(-1))
            y48 = get_R_obs(m, probe_48, R=4)[3, :] - f0_last48
            Y_l48.append(y48)
            Y_l12.append(y48[:12])
        apply_dw(torch.zeros_like(w0))

        # Two-stage regularized latent inversion + GP-RBF in 4D [x, y, s, h]
        def invert_and_fit(A_m, Y_m):
            AtA = A_m.T @ A_m
            lam = 1e-3 * float(np.trace(AtA) / 12.0)
            Z_hat = np.linalg.solve(AtA + lam * np.eye(12), A_m.T @ np.stack(Y_m).T).T
            return fit_gp_rbf_with_std(X_tr, Z_hat)

        pred_8x6 = invert_and_fit(A_8x6, Y_8x6)
        pred_l48 = invert_and_fit(A_last48, Y_l48)
        pred_l12 = invert_and_fit(A_last12, Y_l12)

        # Call SEALED THIRD-PARTY GRADER (we never know the formula!)
        grade_8x6 = blind_3p.grade_blind_submission(pred_8x6, grad_basis, Q_12, eta=5e-3, seed=202612 + seed)
        grade_l48 = blind_3p.grade_blind_submission(pred_l48, grad_basis, Q_12, eta=5e-3, seed=202612 + seed)
        grade_l12 = blind_3p.grade_blind_submission(pred_l12, grad_basis, Q_12, eta=5e-3, seed=202612 + seed)

        # 3. EXCLUSIVE TRAINING DYNAMICS CLONING (16-step multi-step rollout on unseen sequence!)
        U_seq = rng.uniform(-0.85, 0.85, size=(16, 2))
        z_true_cur, z_clone_cur = np.zeros(12), np.zeros(12)
        h_true, h_clone = 0.0, 0.0
        traj_true, traj_clone = [], []
        for t_s in range(16):
            s_t = float(np.tanh(np.linalg.norm(z_true_cur) * 5.0))
            s_c = float(np.tanh(np.linalg.norm(z_clone_cur) * 5.0))
            dw_t = blind_3p.compute_update(U_seq[t_s], s_t, h_true, grad_basis, eta=5e-3, stoch_rng=None, K=64)
            dz_t = (dw_t @ Q_12).cpu().numpy().astype(np.float64)
            dz_c, _ = pred_8x6(np.array([[U_seq[t_s, 0], U_seq[t_s, 1], s_c, h_clone]]))
            dz_c = dz_c[0]
            z_true_cur = z_true_cur + dz_t
            z_clone_cur = z_clone_cur + dz_c
            h_true = float(np.tanh(0.6 * h_true + 0.4 * U_seq[t_s, 0]))
            h_clone = float(np.tanh(0.6 * h_clone + 0.4 * U_seq[t_s, 0]))
            traj_true.append(z_true_cur.copy())
            traj_clone.append(z_clone_cur.copy())
        traj_true, traj_clone = np.stack(traj_true), np.stack(traj_clone)

        # Verify functional equivalence on unseen probes at end of 16-step cloned trajectory!
        apply_dw(Q_12 @ torch.tensor(traj_true[-1], dtype=torch.float32, device=DEVICE))
        r_true_end = get_R_obs(m, probe_new, R=4)[3, :] - f0_new
        apply_dw(Q_12 @ torch.tensor(traj_clone[-1], dtype=torch.float32, device=DEVICE))
        r_clone_end = get_R_obs(m, probe_new, R=4)[3, :] - f0_new
        apply_dw(torch.zeros_like(w0))

        per_seed.append({
            "grade_8x6": grade_8x6,
            "grade_l48": grade_l48,
            "grade_l12": grade_l12,
            "clone_16step_traj_R2": r2_mat(traj_true, traj_clone),
            "clone_16step_traj_cos": dir_cos(traj_true, traj_clone),
            "clone_end_unseen_probe_cos": float(np.dot(r_true_end, r_clone_end) / (np.linalg.norm(r_true_end) * np.linalg.norm(r_clone_end) + 1e-12)),
        })
        print(f"  [N7 Huginn-Loop Seed {seed+1}/6] 8Loopx6 ParamR2={grade_8x6['param_R2']:+.4f} (dxy={grade_8x6['derivatives']['dxy']['cos']:+.3f}) | "
              f"Lastx48={grade_l48['param_R2']:+.4f} | FLOP48_Lastx12={grade_l12['param_R2']:+.4f} | "
              f"Clone16 R2={per_seed[-1]['clone_16step_traj_R2']:+.4f} ProbeCos={per_seed[-1]['clone_end_unseen_probe_cos']:+.4f} ({time.time()-t0:.1f}s)", flush=True)

    def agg(vals):
        v = np.array(vals, dtype=np.float64)
        return [float(np.mean(v)), float(T_CRIT_DF5 * np.std(v, ddof=1) / np.sqrt(len(v)))]

    summary = {
        "8Loopx6_param_R2": agg([x["grade_8x6"]["param_R2"] for x in per_seed]),
        "8Loopx6_dir_cos": agg([x["grade_8x6"]["dir_cos"] for x in per_seed]),
        "Lastx48_param_R2": agg([x["grade_l48"]["param_R2"] for x in per_seed]),
        "FLOP48_Lastx12_param_R2": agg([x["grade_l12"]["param_R2"] for x in per_seed]),
        "clone_16step_traj_R2": agg([x["clone_16step_traj_R2"] for x in per_seed]),
        "clone_16step_traj_cos": agg([x["clone_16step_traj_cos"] for x in per_seed]),
        "clone_end_unseen_probe_cos": agg([x["clone_end_unseen_probe_cos"] for x in per_seed]),
        "8Loopx6_derivatives_mean": {
            dk: {
                "cos": agg([x["grade_8x6"]["derivatives"][dk]["cos"] for x in per_seed]),
                "rel_mag_err": agg([x["grade_8x6"]["derivatives"][dk]["rel_mag_err"] for x in per_seed]),
            }
            for dk in per_seed[0]["grade_8x6"]["derivatives"].keys()
        },
        "8Loopx6_per_state_R2": {
            sk: agg([x["grade_8x6"]["per_state_R2"][sk] for x in per_seed])
            for sk in per_seed[0]["grade_8x6"]["per_state_R2"].keys()
        },
    }
    out = {"experiment": "N7_Huginn_SwiGLU_RoPE_Loop_ReverseEng_and_Clone", "elapsed_sec": time.time() - t0, "summary": summary, "per_seed": per_seed}
    os.makedirs("/home/ma-user/nature_final_n4_n6/results", exist_ok=True)
    with open("/home/ma-user/nature_final_n4_n6/results/n7_huginn_loop_clone.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved n7_huginn_loop_clone.json in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

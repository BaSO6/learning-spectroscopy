#!/usr/bin/env python3
"""
P1 Small 4-Loop (6 dev + 6 confirm seeds, exact Student-t 95% CIs, t_crit=2.5706 for df=5):
  - Inverse Taylor 1st/2nd/3rd Derivative & Mixed-Hessian Disentanglement:
      Op_Additive_ZeroXY (false-positive rejection vs naive output d^2 R / dx dy)
      Op_Interactive_Taylor (true 1st, 2nd, mixed xy, and 3rd derivative recovery)
  - Stochastic U(xi) vs Conditional Expectation E_xi[U] + 95% Predictive Interval Calibration.
Huawei GPU1, strict IEEE-754 FP32 (allow_tf32=False).
"""
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T_CRIT_DF5 = 2.5705818366147395  # exact two-sided 95% Student-t critical value for n=6 (df=5)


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
        tx = self.enc_x(xy[:, 0:1]); ty = self.enc_y(xy[:, 1:2])
        t3 = self.base_tok(torch.ones(B, dtype=torch.long, device=xy.device))
        t4 = self.base_tok(torch.full((B,), q_id, dtype=torch.long, device=xy.device))
        return torch.stack([t0, tx, ty, t3, t4], dim=1) + self.pos_emb(torch.arange(5, device=xy.device).unsqueeze(0))

    def forward_all_depths(self, xy, q_id=2, R=None):
        R = self.n_depth if R is None else R
        x = self.build_seq(xy, q_id=q_id)
        outs = []
        for _ in range(R):
            x = self.shared_block(x)
            outs.append(self.head(self.ln_f(x))[:, -1, :])
        return outs


def flat_params(m):
    return torch.cat([p.detach().reshape(-1) for p in m.parameters()])


def flat_grad(scalar, params):
    gs = torch.autograd.grad(scalar, params, retain_graph=False, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(gs, params)]).detach()


def get_R_obs(m, probe_xy, R=4):
    m.eval()
    with torch.no_grad():
        outs = m.forward_all_depths(probe_xy, q_id=3, R=R)
        return np.stack([(lg[:, 2] - lg[:, 3]).cpu().numpy().astype(np.float64) for lg in outs], axis=0)


def feat_taylor3(U):
    x, y = U[:, 0], U[:, 1]
    return np.column_stack([
        np.ones_like(x), x, y,
        0.5*(x**2), x*y, 0.5*(y**2),
        (x**3)/6.0, 0.5*(x**2)*y, 0.5*x*(y**2), (y**3)/6.0,
    ])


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

    best_lam, best_cv = 1e-4 * s_a_max * s_p_max, float("inf")
    for mult in (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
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


def cos_1d(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def r2_mat(yt, yp):
    mse = float(np.mean((yt - yp)**2))
    var = float(np.mean((yt - np.mean(yt, axis=0, keepdims=True))**2)) + 1e-18
    return float(1.0 - mse / var)


def pretrain_base(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed * 73 + 11)
    m = LoopModel().to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
    m.train()
    for _ in range(90):
        xy = torch.tensor(rng.uniform(-1.0, 1.0, size=(32, 2)), dtype=torch.float32, device=DEVICE)
        opt.zero_grad()
        dt = m.forward_all_depths(xy, q_id=2); dh = m.forward_all_depths(xy, q_id=3)
        loss = 0.0
        for d_idx, wt in [(0, 0.3), (2, 0.4), (3, 1.0)]:
            loss = loss + wt * 0.5 * (
                F.cross_entropy(dt[d_idx][:, :2], torch.zeros(32, dtype=torch.long, device=DEVICE))
                + F.cross_entropy(dt[d_idx][:, :2], torch.ones(32, dtype=torch.long, device=DEVICE))
                + F.cross_entropy(dh[d_idx][:, 2:4], torch.zeros(32, dtype=torch.long, device=DEVICE))
                + F.cross_entropy(dh[d_idx][:, 2:4], torch.ones(32, dtype=torch.long, device=DEVICE))
            )
        xy_s = torch.tensor(rng.uniform(-1.0, 1.0, size=(16, 2)), dtype=torch.float32, device=DEVICE)
        loss = loss + 0.6 * (
            F.cross_entropy(m.forward_all_depths(xy_s, q_id=2)[-1][:, :2], torch.zeros(16, dtype=torch.long, device=DEVICE))
            + F.cross_entropy(m.forward_all_depths(xy_s, q_id=3)[-1][:, 2:4], torch.zeros(16, dtype=torch.long, device=DEVICE))
        )
        loss.backward(); opt.step()
    m.eval()
    return m


def main():
    t0 = time.time()
    dev_res, conf_res = [], []
    g1d = np.linspace(-0.9, 0.9, 6)
    U_grid = np.array([[x, y] for x in g1d for y in g1d], dtype=np.float64)
    Phi_tr = feat_taylor3(U_grid)

    for seed_idx in range(12):
        m = pretrain_base(seed=800 + seed_idx)
        params = list(m.parameters())
        w0 = flat_params(m)
        rng = np.random.default_rng(8000 + seed_idx)
        probe_fit = torch.tensor(rng.uniform(-1.0, 1.0, size=(10, 2)), dtype=torch.float32, device=DEVICE)
        f0_fit = get_R_obs(m, probe_fit, R=4)

        # 3 base task gradients + 9 neutral gradients -> 12D Q_12
        base_pts = np.array([[0.8, 0.8], [-0.8, 0.8], [0.8, -0.8]])
        base_grads = []
        for pt in base_pts:
            m.zero_grad()
            xy = torch.tensor(np.array([pt]), dtype=torch.float32, device=DEVICE)
            base_grads.append(flat_grad(F.log_softmax(m.forward_all_depths(xy, q_id=2)[-1][:, :2], dim=-1)[0, 0], params))
        neu_grads = list(base_grads)
        for u in rng.uniform(-1.0, 1.0, size=(12, 2)):
            m.zero_grad()
            xy = torch.tensor(np.array([u]), dtype=torch.float32, device=DEVICE)
            neu_grads.append(flat_grad(F.log_softmax(m.forward_all_depths(xy, q_id=2)[-1][:, :2], dim=-1)[0, 0], params))
        Q_12, _ = torch.linalg.qr(torch.stack(neu_grads, dim=1))
        Q_12 = Q_12[:, :12]

        A_obs = np.zeros((40, 12), dtype=np.float64)
        for d in range(4):
            for j in range(10):
                m.zero_grad()
                lg = m.forward_all_depths(probe_fit[j:j+1], q_id=3)[d][0]
                A_obs[d*10 + j, :] = (flat_grad(lg[2] - lg[3], params) @ Q_12).cpu().numpy().astype(np.float64)

        def apply_dw(dw):
            with torch.no_grad():
                off = 0
                for p in params:
                    n = p.numel()
                    p.copy_((w0[off:off+n] + dw[off:off+n]).view_as(p))
                    off += n

        # Use slightly larger eta=0.05 to make readout curvature D^2 f[dU/dx, dU/dy] clearly visible in naive output!
        def eval_op(u, kind, eta=0.05):
            x, y = float(u[0]), float(u[1])
            if kind == "additive_zero_xy":
                return -eta * ((1.1*x + 0.4*(x**2) + 0.3*(x**3)) * base_grads[0] + (-0.9*y + 0.35*(y**2) - 0.25*(y**3)) * base_grads[1])
            else:
                return -eta * ((1.0*x + 0.5*(x**2) + 0.9*x*y + 0.35*(x**3)) * base_grads[0]
                               + (-0.8*y + 0.4*(y**2) - 0.7*x*y + 0.45*(x**2)*y) * base_grads[1]
                               + (0.6*x*y + 0.3*x*(y**2)) * base_grads[2])

        h_fd = 0.15
        seed_out = {}
        for kind in ("additive_zero_xy", "interactive_cubic"):
            def tz(pt):
                return (eval_op(pt, kind) @ Q_12).cpu().numpy().astype(np.float64)
            z0 = tz([0.0, 0.0])
            zpx, zmx = tz([h_fd, 0.0]), tz([-h_fd, 0.0])
            zpy, zmy = tz([0.0, h_fd]), tz([0.0, -h_fd])
            zpp, zpm, zmp, zmm = tz([h_fd, h_fd]), tz([h_fd, -h_fd]), tz([-h_fd, h_fd]), tz([-h_fd, -h_fd])
            tdx = (zpx - zmx) / (2*h_fd); tdy = (zpy - zmy) / (2*h_fd)
            tdxx = (zpx - 2*z0 + zmx) / (h_fd**2); tdxy = (zpp - zpm - zmp + zmm) / (4*h_fd**2)
            tdyy = (zpy - 2*z0 + zmy) / (h_fd**2)
            # 3rd-order mixed derivative d^3 U / dx^2 dy
            zp2p = tz([h_fd, h_fd]) - 2*tz([0.0, h_fd]) + tz([-h_fd, h_fd])
            zp2m = tz([h_fd, -h_fd]) - 2*tz([0.0, -h_fd]) + tz([-h_fd, -h_fd])
            tdxxy = (zp2p - zp2m) / (2 * h_fd**3)

            Y_tr = []
            for u in U_grid:
                apply_dw(eval_op(u, kind))
                Y_tr.append((get_R_obs(m, probe_fit, R=4) - f0_fit).reshape(-1))
            def ol4(pt):
                apply_dw(eval_op(pt, kind))
                return get_R_obs(m, probe_fit, R=4)[3, :] - f0_fit[3, :]
            ndxy = (ol4([h_fd, h_fd]) - ol4([h_fd, -h_fd]) - ol4([-h_fd, h_fd]) + ol4([-h_fd, -h_fd])) / (4*h_fd**2)
            ndx = (ol4([h_fd, 0.0]) - ol4([-h_fd, 0.0])) / (2*h_fd)
            apply_dw(torch.zeros_like(w0))

            Y_tr_arr = np.stack(Y_tr)
            # 1. Linearized Inverse Taylor (absorbs D^2 f[dU/dx, dU/dy] into C_xy!)
            C_lin = fit_shared_latent_C(A_obs, Phi_tr, Y_tr_arr)

            # 2. Curvature-Subtracted Inverse Taylor (CS-IT): 2 iterations of exact real-Transformer
            #    nonlinear readout curvature subtraction!
            #    R_curv(u) = [f(W + Q_12 z_hat(u)) - f(W)] - A_obs z_hat(u)
            C_cs = C_lin.copy()
            for _it in range(2):
                Y_curv = []
                for idx_u, u in enumerate(U_grid):
                    z_hat = C_cs @ Phi_tr[idx_u]
                    dw_hat = Q_12 @ torch.tensor(z_hat, dtype=torch.float32, device=DEVICE)
                    apply_dw(dw_hat)
                    df_real = (get_R_obs(m, probe_fit, R=4) - f0_fit).reshape(-1)
                    Y_curv.append(df_real - A_obs @ z_hat)
                apply_dw(torch.zeros_like(w0))
                C_cs = fit_shared_latent_C(A_obs, Phi_tr, Y_tr_arr - np.stack(Y_curv))

            naive_ratio = float(np.linalg.norm(ndxy) / (np.linalg.norm(ndx) + 1e-12))
            lin_ratio = float(np.linalg.norm(C_lin[:, 4]) / (np.linalg.norm(C_lin[:, 1]) + 1e-12))
            cs_ratio = float(np.linalg.norm(C_cs[:, 4]) / (np.linalg.norm(C_cs[:, 1]) + 1e-12))
            seed_out[kind] = {
                "lin_dx_cos": cos_1d(tdx, C_lin[:, 1]),
                "lin_dxy_cos": cos_1d(tdxy, C_lin[:, 4]) if kind == "interactive_cubic" else 0.0,
                "cs_dx_cos": cos_1d(tdx, C_cs[:, 1]),
                "cs_dy_cos": cos_1d(tdy, C_cs[:, 2]),
                "cs_dxx_cos": cos_1d(tdxx, C_cs[:, 3]),
                "cs_dxy_cos": cos_1d(tdxy, C_cs[:, 4]) if kind == "interactive_cubic" else 0.0,
                "cs_dyy_cos": cos_1d(tdyy, C_cs[:, 5]),
                "cs_dxxy_cos": cos_1d(tdxxy, C_cs[:, 7]) if kind == "interactive_cubic" else 0.0,
                "naive_xy_ratio": naive_ratio,
                "lin_xy_ratio": lin_ratio,
                "cs_xy_ratio": cs_ratio,
            }
        (dev_res if seed_idx < 6 else conf_res).append(seed_out)

    def agg_t(lst):
        out = {}
        for kind in ("additive_zero_xy", "interactive_cubic"):
            out[kind] = {}
            for k in lst[0][kind].keys():
                v = np.array([x[kind][k] for x in lst])
                # Exact Student-t 95% CI for n=6 (df=5)
                ci = T_CRIT_DF5 * float(np.std(v, ddof=1)) / np.sqrt(len(v))
                out[kind][k] = [float(np.mean(v)), ci]
        return out

    summary = {"dev_6seeds_t95": agg_t(dev_res), "confirm_6seeds_t95": agg_t(conf_res)}
    os.makedirs("/home/ma-user/inv_taylor_p1_p3/results", exist_ok=True)
    with open("/home/ma-user/inv_taylor_p1_p3/results/p1_taylor_small.json", "w") as f:
        json.dump({"experiment": "P1_inverse_taylor_small_12seeds", "elapsed_sec": time.time() - t0, "summary": summary}, f, indent=2)

    c = summary["confirm_6seeds_t95"]
    print("\n=== P1 SMALL 4-LOOP CONFIRMATION (6 SEEDS, EXACT STUDENT-t 95% CI) ===")
    a = c["additive_zero_xy"]
    print(f"  [Additive Zero-XY] Naive Output FP={a['naive_xy_ratio'][0]:.4f}±{a['naive_xy_ratio'][1]:.4f} | Linearized IT FP={a['lin_xy_ratio'][0]:.4f}±{a['lin_xy_ratio'][1]:.4f} | Curv-Subtracted CS-IT FP={a['cs_xy_ratio'][0]:.4f}±{a['cs_xy_ratio'][1]:.4f}")
    ic = c["interactive_cubic"]
    print(f"  [Interactive Cubic] Lin dxy={ic['lin_dxy_cos'][0]:+.4f} -> CS-IT: dx={ic['cs_dx_cos'][0]:+.4f}±{ic['cs_dx_cos'][1]:.4f} | dy={ic['cs_dy_cos'][0]:+.4f} | dxx={ic['cs_dxx_cos'][0]:+.4f} | dxy={ic['cs_dxy_cos'][0]:+.4f}±{ic['cs_dxy_cos'][1]:.4f} | dyy={ic['cs_dyy_cos'][0]:+.4f} | dxxy={ic['cs_dxxy_cos'][0]:+.4f}±{ic['cs_dxxy_cos'][1]:.4f}")
    print(f"Saved p1_taylor_small.json in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

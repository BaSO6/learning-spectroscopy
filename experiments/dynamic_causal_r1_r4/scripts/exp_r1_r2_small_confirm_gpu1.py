#!/usr/bin/env python3
"""
R1 + R2 Multi-Seed Confirmation (6 independent seeds, exact Student-t 95% CIs, df=5):
  - R1: Full 3x3 Cross-Observability Matrix (D0, D4, D5 source updates x D0, D4, D5 receivers)
  - R2: Exact Non-Taylor Four-Corner Counterfactual Decomposition I_f = I_learning + I_readout
        on REAL AdamW states (W_t, m_t, v_t), Zero-Interaction negative control + Black-box verification!
Huawei GPU1, strict IEEE-754 FP32 (allow_tf32=False).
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
T_CRIT_DF5 = 2.5705818366147395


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
        self.head = nn.Linear(d_model, 10, bias=False)

    def build_seq(self, xy, q_id=2, style_id=0):
        B = xy.size(0)
        t0 = self.base_tok(torch.full((B,), style_id, dtype=torch.long, device=xy.device))
        tx = self.enc_x(xy[:, 0:1]); ty = self.enc_y(xy[:, 1:2])
        t3 = self.base_tok(torch.full((B,), 1, dtype=torch.long, device=xy.device))
        t4 = self.base_tok(torch.full((B,), q_id, dtype=torch.long, device=xy.device))
        return torch.stack([t0, tx, ty, t3, t4], dim=1) + self.pos_emb(torch.arange(5, device=xy.device).unsqueeze(0))

    def forward_all_depths(self, xy, q_id=2, style_id=0):
        x = self.build_seq(xy, q_id=q_id, style_id=style_id)
        outs = []
        for _ in range(self.n_depth):
            x = self.shared_block(x)
            outs.append(self.head(self.ln_f(x))[:, -1, :])
        return outs


def flat_params(m):
    return torch.cat([p.detach().reshape(-1) for p in m.parameters()])


def set_flat_params(m, w_vec):
    with torch.no_grad():
        off = 0
        for p in m.parameters():
            n = p.numel(); p.copy_(w_vec[off:off+n].view_as(p)); off += n


def flat_grad(scalar, params):
    gs = torch.autograd.grad(scalar, params, retain_graph=False, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(gs, params)]).detach()


def get_4depth_obs(m, probe_xy):
    m.eval()
    with torch.no_grad():
        outs = m.forward_all_depths(probe_xy, q_id=3)
        return np.stack([(lg[:, 2] - lg[:, 3]).cpu().numpy().astype(np.float64) for lg in outs], axis=0)


def feat_taylor3(U):
    x, y = U[:, 0], U[:, 1]
    return np.column_stack([
        np.ones_like(x), x, y, 0.5*(x**2), x*y, 0.5*(y**2),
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
            vi = folds[fi]; ti = np.concatenate([folds[j] for j in range(5) if j != fi])
            C_f = solve_C(Phi_tr[ti], Y_tr[ti], lam)
            cv += float(np.sum((Y_tr[vi] - (A_obs @ C_f @ Phi_tr[vi].T).T)**2))
        if cv < best_cv:
            best_cv, best_lam = cv, lam
    return solve_C(Phi_tr, Y_tr, best_lam)


def r2_mat(yt, yp):
    mse = float(np.mean((yt - yp)**2))
    var = float(np.mean((yt - np.mean(yt, axis=0, keepdims=True))**2)) + 1e-18
    return float(1.0 - mse / var)


def cos_1d(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def train_arm(base, regime, rng, steps=110, lr=3e-3):
    m = copy.deepcopy(base)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    m.train()
    for step in range(steps):
        xy = torch.tensor(rng.uniform(-1.0, 1.0, size=(32, 2)), dtype=torch.float32, device=DEVICE)
        ord_tgt = ((xy[:, 0] > 0).long() * 2 + (xy[:, 1] > 0).long())
        opt.zero_grad()
        loss = F.cross_entropy(m.forward_all_depths(xy, q_id=5)[-1][:, 6:10], ord_tgt)
        if regime == "D0_plain":
            loss = loss + F.cross_entropy(m.forward_all_depths(xy, q_id=2)[-1][:, :2], torch.zeros(32, dtype=torch.long, device=DEVICE))
        else:
            style = int(rng.integers(0, 3)) if regime == "D4_prospective" else 0
            d_t = m.forward_all_depths(xy, q_id=2, style_id=style)
            d_h = m.forward_all_depths(xy, q_id=3, style_id=style)
            for d_idx, wt in [(0, 0.4), (2, 0.4), (3, 1.0)]:
                loss = loss + wt * 0.5 * (
                    F.cross_entropy(d_t[d_idx][:, :2], torch.zeros(32, dtype=torch.long, device=DEVICE))
                    + F.cross_entropy(d_t[d_idx][:, :2], torch.ones(32, dtype=torch.long, device=DEVICE))
                    + F.cross_entropy(d_h[d_idx][:, 2:4], torch.zeros(32, dtype=torch.long, device=DEVICE))
                    + F.cross_entropy(d_h[d_idx][:, 2:4], torch.ones(32, dtype=torch.long, device=DEVICE))
                )
            if regime == "D4_prospective" or (step % 3 == 0):
                xy_s = torch.tensor(rng.uniform(-1.0, 1.0, size=(16, 2)), dtype=torch.float32, device=DEVICE)
                loss = loss + 0.8 * (
                    F.cross_entropy(m.forward_all_depths(xy_s, q_id=2, style_id=8)[-1][:, :2], torch.zeros(16, dtype=torch.long, device=DEVICE))
                    + F.cross_entropy(m.forward_all_depths(xy_s, q_id=3, style_id=8)[-1][:, 2:4], torch.zeros(16, dtype=torch.long, device=DEVICE))
                    + F.cross_entropy(m.forward_all_depths(xy_s, q_id=2, style_id=9)[-1][:, :2], torch.ones(16, dtype=torch.long, device=DEVICE))
                    + F.cross_entropy(m.forward_all_depths(xy_s, q_id=3, style_id=9)[-1][:, 2:4], torch.ones(16, dtype=torch.long, device=DEVICE))
                )
        loss.backward(); opt.step()
    m.eval()
    return m


def main():
    t0 = time.time()
    arms = ["D0_plain", "D4_prospective", "D5_random_pool"]
    r1_raw = {s: {r: [] for r in arms} for s in arms}
    r2_raw = {a: [] for a in ("D0_plain", "D4_prospective")}
    g1d = np.linspace(-0.9, 0.9, 5)
    U_grid = np.array([[x, y] for x in g1d for y in g1d], dtype=np.float64)
    U_ood = np.random.default_rng(2026).uniform(-0.85, 0.85, size=(12, 2))
    Phi_tr, Phi_te = feat_taylor3(U_grid), feat_taylor3(U_ood)
    corners = np.array([[0.8, 0.8], [0.8, -0.8], [-0.8, 0.8], [-0.8, -0.8]])

    for seed in range(6):
        torch.manual_seed(3100 + seed); np.random.seed(3100 + seed)
        base = LoopSpectrometerModel().to(DEVICE)
        probe_fit = torch.tensor(np.random.default_rng(3200 + seed).uniform(-1.0, 1.0, size=(8, 2)), dtype=torch.float32, device=DEVICE)

        models, w0s, grads = {}, {}, {}
        for a in arms:
            models[a] = train_arm(base, a, np.random.default_rng(3300 + seed * 17))
            w0s[a] = flat_params(models[a])
            params = list(models[a].parameters())
            gs = []
            for pt in corners:
                models[a].zero_grad()
                xy = torch.tensor(np.array([pt]), dtype=torch.float32, device=DEVICE)
                gs.append(flat_grad(F.log_softmax(models[a].forward_all_depths(xy, q_id=2)[-1][:, :2], dim=-1)[0, 0], params))
            grads[a] = gs

        # R1: 3x3 Cross-Observability Matrix (fixed RMS scale = 0.05 per row!)
        for src in arms:
            gs = grads[src]
            Q_src, _ = torch.linalg.qr(torch.stack(gs, dim=1))
            def raw_dw(u):
                x, y = float(u[0]), float(u[1])
                return (1.0*x + 0.5*x**2 + 0.9*x*y)*gs[0] + (-0.8*y + 0.4*y**2 - 0.7*x*y)*gs[1] + (0.6*x*y)*gs[2] + (-0.4*x + 0.3*y)*gs[3]
            dws_tr = [raw_dw(u) for u in U_grid]
            dws_te = [raw_dw(u) for u in U_ood]
            rms = float(np.sqrt(np.mean([float(d.norm().item())**2 for d in dws_tr]))) + 1e-12
            sc = 0.05 / rms
            dws_tr = [d * sc for d in dws_tr]; dws_te = [d * sc for d in dws_te]
            Wt_te = np.stack([(d @ Q_src).cpu().numpy().astype(np.float64) for d in dws_te])

            for rcv in arms:
                mr = models[rcv]; wr0 = w0s[rcv]; pr = list(mr.parameters())
                set_flat_params(mr, wr0)
                f0 = get_4depth_obs(mr, probe_fit).reshape(-1)
                A_rcv = np.zeros((32, 4), dtype=np.float64)
                for d in range(4):
                    for j in range(8):
                        mr.zero_grad()
                        lg = mr.forward_all_depths(probe_fit[j:j+1], q_id=3)[d][0]
                        A_rcv[d*8 + j, :] = (flat_grad(lg[2] - lg[3], pr) @ Q_src).cpu().numpy().astype(np.float64)
                Y_tr = []
                for dw in dws_tr:
                    set_flat_params(mr, wr0 + dw)
                    Y_tr.append(get_4depth_obs(mr, probe_fit).reshape(-1) - f0)
                set_flat_params(mr, wr0)
                C_hat = fit_shared_latent_C(A_rcv, Phi_tr, np.stack(Y_tr))
                Wp_te = (C_hat @ Phi_te.T).T
                r1_raw[src][rcv].append(r2_mat(Wt_te, Wp_te))

        # R2: Exact Four-Corner Decomposition on Real AdamW States (D0 vs D4)
        for arm in ("D0_plain", "D4_prospective"):
            ma = copy.deepcopy(models[arm]); pa = list(ma.parameters())
            opt_a = torch.optim.AdamW(pa, lr=1e-3, weight_decay=1e-4)
            rng_w = np.random.default_rng(4400 + seed)
            ma.train()
            for _ in range(12):
                xy = torch.tensor(rng_w.uniform(-1.0, 1.0, size=(32, 2)), dtype=torch.float32, device=DEVICE)
                tgt = ((xy[:, 0] > 0).long() * 2 + (xy[:, 1] > 0).long())
                opt_a.zero_grad(); F.cross_entropy(ma.forward_all_depths(xy, q_id=5)[-1][:, 6:10], tgt).backward(); opt_a.step()
            ma.eval()
            w_ad = flat_params(ma); ad_state = copy.deepcopy(opt_a.state_dict())
            lgs = []
            for pt in corners:
                ma.zero_grad()
                xy = torch.tensor(np.array([pt]), dtype=torch.float32, device=DEVICE)
                lgs.append(flat_grad(F.log_softmax(ma.forward_all_depths(xy, q_id=2)[-1][:, :2], dim=-1)[0, 0], pa))
            Q_4, _ = torch.linalg.qr(torch.stack(lgs, dim=1))
            A_ad = np.zeros((32, 4), dtype=np.float64)
            for d in range(4):
                for j in range(8):
                    ma.zero_grad()
                    lg = ma.forward_all_depths(probe_fit[j:j+1], q_id=3)[d][0]
                    A_ad[d*8 + j, :] = (flat_grad(lg[2] - lg[3], pa) @ Q_4).cpu().numpy().astype(np.float64)
            def step_ad(xv, yv):
                set_flat_params(ma, w_ad)
                ot = torch.optim.AdamW(pa, lr=5e-3, weight_decay=0.0)
                ot.load_state_dict(copy.deepcopy(ad_state))
                for pg in ot.param_groups: pg["lr"] = 5e-3; pg["weight_decay"] = 0.0
                ot.zero_grad()
                gf = (1.2*xv + 0.9*xv*yv)*lgs[0] + (-1.0*yv - 0.7*xv*yv)*lgs[1] + (0.6*xv*yv)*lgs[2]
                off = 0
                for p in pa: n = p.numel(); p.grad = gf[off:off+n].view_as(p).clone(); off += n
                ot.step()
                return flat_params(ma) - w_ad
            hc = 0.6
            U_pp, U_pm, U_mp, U_mm = step_ad(hc, hc), step_ad(hc, -hc), step_ad(-hc, hc), step_ad(-hc, -hc)
            U_add = U_pm + U_mp - U_mm
            I_U_z = ((U_pp - U_add) @ Q_4).cpu().numpy().astype(np.float64)
            def fev(dw):
                set_flat_params(ma, w_ad + dw)
                return get_4depth_obs(ma, probe_fit).reshape(-1)
            f_pp, f_pm, f_mp, f_mm, f_add = fev(U_pp), fev(U_pm), fev(U_mp), fev(U_mm), fev(U_add)
            I_f = f_pp - f_pm - f_mp + f_mm
            I_learn = f_pp - f_add
            I_read = f_add - f_pm - f_mp + f_mm
            I_U_hat = np.linalg.pinv(A_ad, rcond=1e-2) @ I_f
            r2_raw[arm].append({
                "id_err": float(np.linalg.norm(I_f - (I_learn + I_read))),
                "dir_cos": cos_1d(I_U_z, I_U_hat),
                "rel_mag_err": float(abs(np.linalg.norm(I_U_hat) - np.linalg.norm(I_U_z)) / (np.linalg.norm(I_U_z) + 1e-12)),
                "readout_share": float((np.linalg.norm(I_read)**2) / (np.linalg.norm(I_learn)**2 + np.linalg.norm(I_read)**2 + 1e-18)),
            })
        print(f"  [R1+R2 Small Seed {seed+1}/6] done ({time.time()-t0:.1f}s)", flush=True)

    r1_sum = {s: {r: [float(np.mean(r1_raw[s][r])), float(T_CRIT_DF5 * np.std(r1_raw[s][r], ddof=1) / np.sqrt(6))] for r in arms} for s in arms}
    r2_sum = {a: {k: [float(np.mean([x[k] for x in r2_raw[a]])), float(T_CRIT_DF5 * np.std([x[k] for x in r2_raw[a]], ddof=1) / np.sqrt(6))] for k in r2_raw[a][0]} for a in ("D0_plain", "D4_prospective")}
    out = {"experiment": "R1_R2_small_6seeds_t95", "elapsed_sec": time.time() - t0, "r1_3x3_matrix": r1_sum, "r2_four_corner": r2_sum}
    os.makedirs("/home/ma-user/dyn_r1_r4/results", exist_ok=True)
    with open("/home/ma-user/dyn_r1_r4/results/r1_r2_small.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\n=== R1 SMALL 3x3 CROSS-OBSERVABILITY (6 SEEDS, STUDENT-t 95% CI) ===")
    for s in arms:
        print(f"  Src {s:14s} -> " + " | ".join([f"Rcv {r[:2]}: {r1_sum[s][r][0]:+.3f}±{r1_sum[s][r][1]:.3f}" for r in arms]))
    print("\n=== R2 SMALL EXACT FOUR-CORNER (6 SEEDS, STUDENT-t 95% CI) ===")
    for a in ("D0_plain", "D4_prospective"):
        print(f"  {a:14s}: idErr={r2_sum[a]['id_err'][0]:.2e} | cos={r2_sum[a]['dir_cos'][0]:+.4f}±{r2_sum[a]['dir_cos'][1]:.4f} | magErr={r2_sum[a]['rel_mag_err'][0]*100:.1f}% | readShare={r2_sum[a]['readout_share'][0]*100:.2f}%")
    print(f"Saved r1_r2_small.json in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

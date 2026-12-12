#!/usr/bin/env python3
"""
U0: Strict Mechanistic Audit of D3 Data Design (What does D3 actually change?).
Tests D0..D5 + ablations (D3_no_bridge, D3_bridge_only) across 6 seeds on Huawei GPU0.
Measures all 5 required mechanistic diagnostics:
  1. Subspace alignment: ||Proj_{col(J_obs^T)}(dw)||^2 / ||dw||^2 and cos(grad_TASK, grad_HIST)
  2. Cross-attribute gradient crosstalk: |cos(g_x, g_y)|
  3. Readout sensitivity: ||df_obs|| / ||dw||
  4. Operator separability across 3 distinct hidden operators (cubic, clip, softmax_group)
  5. Readout nonlinearity error ||df_true - A_obs z|| / ||df_true|| & 16-step continuation drift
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
        return np.stack([(lg[:, 2] - lg[:, 3]).cpu().numpy().astype(np.float64) for lg in outs], axis=0)


def feat_poly3(U):
    x, y = U[:, 0], U[:, 1]
    return np.column_stack([np.ones_like(x), x, y, x**2, x*y, y**2, x**3, (x**2)*y, x*(y**2), y**3])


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
    for mult in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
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


def r2_mat(yt, yp):
    mse = float(np.mean((yt - yp)**2))
    var = float(np.mean((yt - np.mean(yt, axis=0, keepdims=True))**2)) + 1e-18
    return float(1.0 - mse / var)


def ordinary_task_acc(m, rng):
    m.eval()
    with torch.no_grad():
        xy = torch.tensor(rng.uniform(-1.0, 1.0, size=(64, 2)), dtype=torch.float32, device=DEVICE)
        tgt = ((xy[:, 0] > 0).long() * 2 + (xy[:, 1] > 0).long())
        pred = m.forward_all_depths(xy, q_id=5)[-1][:, 6:10].argmax(dim=-1)
        return float((pred == tgt).float().mean().item())


def train_regime(base_model, regime, rng, steps=110, lr=3e-3):
    m = copy.deepcopy(base_model)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    m.train()
    for step in range(steps):
        xy = torch.tensor(rng.uniform(-1.0, 1.0, size=(32, 2)), dtype=torch.float32, device=DEVICE)
        ord_tgt = ((xy[:, 0] > 0).long() * 2 + (xy[:, 1] > 0).long())
        opt.zero_grad()
        loss = F.cross_entropy(m.forward_all_depths(xy, q_id=5)[-1][:, 6:10], ord_tgt)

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
        elif regime in ("D3_ident_opt", "D3_no_bridge", "D3_bridge_only", "D4_prospective", "D5_random_pool"):
            style = int(rng.integers(0, 3)) if regime not in ("D5_random_pool", "D3_bridge_only") else 0
            d_t = m.forward_all_depths(xy, q_id=2, style_id=style)
            d_h = m.forward_all_depths(xy, q_id=3, style_id=style)
            depths = [(3, 1.0)] if regime == "D3_bridge_only" else [(0, 0.4), (2, 0.4), (3, 1.0)]
            for d_idx, wt in depths:
                loss = loss + wt * 0.5 * (
                    F.cross_entropy(d_t[d_idx][:, :2], torch.zeros(32, dtype=torch.long, device=DEVICE))
                    + F.cross_entropy(d_t[d_idx][:, :2], torch.ones(32, dtype=torch.long, device=DEVICE))
                    + F.cross_entropy(d_h[d_idx][:, 2:4], torch.zeros(32, dtype=torch.long, device=DEVICE))
                    + F.cross_entropy(d_h[d_idx][:, 2:4], torch.ones(32, dtype=torch.long, device=DEVICE))
                )
            do_bridge = (regime in ("D3_ident_opt", "D3_bridge_only", "D4_prospective")) or (regime == "D5_random_pool" and step % 3 == 0)
            if do_bridge:
                xy_syn = torch.tensor(rng.uniform(-1.0, 1.0, size=(16, 2)), dtype=torch.float32, device=DEVICE)
                loss = loss + 0.8 * (
                    F.cross_entropy(m.forward_all_depths(xy_syn, q_id=2, style_id=8)[-1][:, :2], torch.zeros(16, dtype=torch.long, device=DEVICE))
                    + F.cross_entropy(m.forward_all_depths(xy_syn, q_id=3, style_id=8)[-1][:, 2:4], torch.zeros(16, dtype=torch.long, device=DEVICE))
                    + F.cross_entropy(m.forward_all_depths(xy_syn, q_id=2, style_id=9)[-1][:, :2], torch.ones(16, dtype=torch.long, device=DEVICE))
                    + F.cross_entropy(m.forward_all_depths(xy_syn, q_id=3, style_id=9)[-1][:, 2:4], torch.ones(16, dtype=torch.long, device=DEVICE))
                )
            if regime == "D4_prospective":
                lg_n = m.forward_all_depths(xy, q_id=4, style_id=style)[-1][:, 4:6]
                loss = loss + 0.8 * 0.5 * (
                    F.cross_entropy(lg_n, torch.zeros(32, dtype=torch.long, device=DEVICE))
                    + F.cross_entropy(lg_n, torch.ones(32, dtype=torch.long, device=DEVICE))
                )
        loss.backward()
        opt.step()
    return m


def audit_regime_mechanisms(m, rng, eta=0.02):
    m.eval()
    params = list(m.parameters())
    w0 = flat_params(m)
    probe_fit = torch.tensor(rng.uniform(-1.0, 1.0, size=(6, 2)), dtype=torch.float32, device=DEVICE)
    probe_new = torch.tensor(rng.uniform(-1.0, 1.0, size=(6, 2)), dtype=torch.float32, device=DEVICE)
    f0_fit = get_4depth_obs(m, probe_fit, q_id=3)
    f0_new = get_4depth_obs(m, probe_new, q_id=3)[3, :]

    # Independent neutral subspace Q_sub [P, 10]
    G_neu = []
    for u in rng.uniform(-1.0, 1.0, size=(24, 2)):
        m.zero_grad()
        xy = torch.tensor([u], dtype=torch.float32, device=DEVICE)
        lp = F.log_softmax(m.forward_all_depths(xy, q_id=2)[-1][:, :2], dim=-1)[0, 0]
        G_neu.append(flat_grad(lp, params))
    Q_sub, _ = torch.linalg.qr(torch.stack(G_neu, dim=1))
    Q_sub = Q_sub[:, :10]

    # Exact full-parameter readout Jacobian J_obs [24, P] and projected A_obs [24, 10]
    J_rows = []
    for d in range(4):
        for j in range(6):
            m.zero_grad()
            lg = m.forward_all_depths(probe_fit[j:j+1], q_id=3)[d][0]
            J_rows.append(flat_grad(lg[2] - lg[3], params))
    J_obs = torch.stack(J_rows, dim=0)  # [24, P]
    A_obs = (J_obs @ Q_sub).cpu().numpy().astype(np.float64)
    Q_J, _ = torch.linalg.qr(J_obs.T)  # orthonormal basis of observable readout rowspace [P, 24]

    A_new = np.zeros((6, 10), dtype=np.float64)
    for j in range(6):
        m.zero_grad()
        lg = m.forward_all_depths(probe_new[j:j+1], q_id=3)[3][0]
        A_new[j, :] = (flat_grad(lg[2] - lg[3], params) @ Q_sub).cpu().numpy().astype(np.float64)

    sv = np.linalg.svd(A_obs, compute_uv=False)
    sigma_min = float(sv[-1])

    # Diagnostic 1: Task-Readout Gradient Alignment cos(g_TASK(u), g_HIST(u))
    align_cos_list = []
    for j in range(6):
        m.zero_grad()
        lp_t = F.log_softmax(m.forward_all_depths(probe_fit[j:j+1], q_id=2)[3][:, :2], dim=-1)[0, 0]
        g_t = flat_grad(lp_t, params)
        m.zero_grad()
        lg_h = m.forward_all_depths(probe_fit[j:j+1], q_id=3)[3][0]
        g_h = flat_grad(lg_h[2] - lg_h[3], params)
        c = float(torch.dot(g_t, g_h) / (g_t.norm() * g_h.norm() + 1e-12))
        align_cos_list.append(abs(c))
    task_readout_cos = float(np.mean(align_cos_list))

    # Diagnostic 2: Cross-attribute gradient crosstalk |cos(g_x, g_y)|
    xy_px = torch.tensor([[0.8, 0.0]], dtype=torch.float32, device=DEVICE)
    xy_mx = torch.tensor([[-0.8, 0.0]], dtype=torch.float32, device=DEVICE)
    xy_py = torch.tensor([[0.0, 0.8]], dtype=torch.float32, device=DEVICE)
    xy_my = torch.tensor([[0.0, -0.8]], dtype=torch.float32, device=DEVICE)
    def grad_diff(a, b):
        m.zero_grad()
        ga = flat_grad(F.log_softmax(m.forward_all_depths(a, q_id=2)[3][:, :2], dim=-1)[0, 0], params)
        m.zero_grad()
        gb = flat_grad(F.log_softmax(m.forward_all_depths(b, q_id=2)[3][:, :2], dim=-1)[0, 0], params)
        return ga - gb
    gx = grad_diff(xy_px, xy_mx)
    gy = grad_diff(xy_py, xy_my)
    attr_crosstalk = float(abs(torch.dot(gx, gy) / (gx.norm() * gy.norm() + 1e-12)))

    # Helper to compute dw for 3 distinct hidden operators
    def op_dw(U_batch, op_type):
        x, y = U_batch[:, 0], U_batch[:, 1]
        if op_type == "cubic":
            A = 0.9 * x - 0.6 * y + 0.5 * x * y + 0.35 * (x**3)
        elif op_type == "clip":
            A = np.clip(1.4 * x - 0.8 * y, -0.5, 0.5)
        else:
            raw = 1.5 * x + 0.6 * x * y
            e = np.exp(raw - np.max(raw))
            A = (e - np.mean(e)) / (np.std(e) + 0.15)
        m.zero_grad()
        xy = torch.tensor(U_batch, dtype=torch.float32, device=DEVICE)
        lp = F.log_softmax(m.forward_all_depths(xy, q_id=2)[3][:, :2], dim=-1)[:, 0]
        At = torch.tensor(A, dtype=torch.float32, device=DEVICE)
        loss = -(At * lp).mean()
        return -eta * flat_grad(loss, params)

    def apply_dw(dw):
        with torch.no_grad():
            off = 0
            for p in params:
                n = p.numel()
                p.copy_((w0[off:off+n] + dw[off:off+n]).view_as(p))
                off += n

    # Standard E6 inversion evaluation + Diagnostics 1b, 3, 5
    U_tr = rng.uniform(-1.0, 1.0, size=(30, 2))
    U_te = rng.uniform(-1.0, 1.0, size=(16, 2))
    offsets = np.array([[-0.2, -0.15], [0.2, -0.15], [-0.2, 0.15], [0.2, 0.15]])
    Y_tr, Y_te, R_new_te, W_te = [], [], [], []
    obs_energy_shares, sensitivities, nonlin_errs = [], [], []
    for u in U_tr:
        dw = op_dw(np.clip(u + offsets, -1.0, 1.0), "cubic")
        apply_dw(dw)
        df = (get_4depth_obs(m, probe_fit, q_id=3) - f0_fit).reshape(-1)
        Y_tr.append(df)
        proj_obs = Q_J @ (Q_J.T @ dw)
        obs_energy_shares.append(float((proj_obs.norm()**2) / (dw.norm()**2 + 1e-18)))
        sensitivities.append(float(np.linalg.norm(df) / (float(dw.norm().item()) + 1e-18)))
        z = (dw @ Q_sub).cpu().numpy().astype(np.float64)
        nonlin_errs.append(float(np.linalg.norm(df - A_obs @ z) / (np.linalg.norm(df) + 1e-18)))
    for u in U_te:
        dw = op_dw(np.clip(u + offsets, -1.0, 1.0), "cubic")
        apply_dw(dw)
        Y_te.append((get_4depth_obs(m, probe_fit, q_id=3) - f0_fit).reshape(-1))
        R_new_te.append(get_4depth_obs(m, probe_new, q_id=3)[3, :] - f0_new)
        W_te.append((dw @ Q_sub).cpu().numpy().astype(np.float64))
    apply_dw(torch.zeros_like(w0))

    # Diagnostic 4: Operator separability across 3 distinct operators on same batch
    U_sep = rng.uniform(-0.8, 0.8, size=(8, 2))
    op_vecs = []
    for op_type in ("cubic", "clip", "softmax"):
        dw = op_dw(U_sep, op_type)
        apply_dw(dw)
        df = (get_4depth_obs(m, probe_fit, q_id=3) - f0_fit).reshape(-1)
        op_vecs.append(df / (np.linalg.norm(df) + 1e-12))
    apply_dw(torch.zeros_like(w0))
    pair_dists = [1.0 - abs(float(np.dot(op_vecs[i], op_vecs[j]))) for i in range(3) for j in range(i+1, 3)]
    op_separability = float(np.mean(pair_dists))

    # Diagnostic 5b: Post-training stability (16 steps of ordinary-task drift on probe_fit)
    m_stab = copy.deepcopy(m)
    opt_s = torch.optim.AdamW(m_stab.parameters(), lr=1e-3)
    m_stab.train()
    for _ in range(16):
        xy_s = torch.tensor(rng.uniform(-1.0, 1.0, size=(32, 2)), dtype=torch.float32, device=DEVICE)
        tgt_s = ((xy_s[:, 0] > 0).long() * 2 + (xy_s[:, 1] > 0).long())
        opt_s.zero_grad()
        F.cross_entropy(m_stab.forward_all_depths(xy_s, q_id=5)[-1][:, 6:10], tgt_s).backward()
        opt_s.step()
    drift_16 = float(np.linalg.norm(get_4depth_obs(m_stab, probe_fit, q_id=3) - f0_fit))

    C = fit_shared_latent_C(A_obs, feat_poly3(U_tr), np.stack(Y_tr))
    Wp = (C @ feat_poly3(U_te).T).T
    Wt = np.stack(W_te)
    return {
        "ord_acc": ordinary_task_acc(m, rng),
        "sigma_min": sigma_min,
        "param_R2": r2_mat(Wt, Wp),
        "unseen_probe_R2": r2_mat(np.stack(R_new_te), (A_new @ Wp.T).T),
        "1a_obs_subspace_energy": float(np.mean(obs_energy_shares)),
        "1b_task_readout_cos": task_readout_cos,
        "2_attr_grad_crosstalk": attr_crosstalk,
        "3_readout_sensitivity": float(np.mean(sensitivities)),
        "4_operator_separability": op_separability,
        "5a_readout_nonlin_err": float(np.mean(nonlin_errs)),
        "5b_continuation_drift16": drift_16,
    }


def main():
    t0 = time.time()
    regimes = ["D0_plain", "D1_neutral_bal", "D2_path_oriented", "D3_no_bridge", "D3_bridge_only", "D3_ident_opt", "D4_prospective", "D5_random_pool"]
    raw = {r: [] for r in regimes}
    for seed in range(6):
        torch.manual_seed(100 + seed)
        np.random.seed(100 + seed)
        base = LoopSpectrometerModel().to(DEVICE)
        for r in regimes:
            rng = np.random.default_rng(1000 + seed * 31)
            m = train_regime(base, r, rng)
            res = audit_regime_mechanisms(m, np.random.default_rng(5000 + seed * 17))
            raw[r].append(res)
        print(f"  [U0 Seed {seed+1}/6] done ({time.time()-t0:.1f}s)", flush=True)

    summary = {}
    metrics = list(raw["D0_plain"][0].keys())
    for r in regimes:
        summary[r] = {}
        for k in metrics:
            vals = np.array([x[k] for x in raw[r]], dtype=np.float64)
            ci = 1.96 * float(np.std(vals, ddof=1)) / np.sqrt(len(vals))
            summary[r][k] = [float(np.mean(vals)), ci]

    out = {"experiment": "U0_D3_mechanism_audit", "elapsed_sec": time.time() - t0, "summary": summary, "raw_per_seed": raw}
    os.makedirs("/home/ma-user/e2e_spectrometer/results", exist_ok=True)
    with open("/home/ma-user/e2e_spectrometer/results/u0_d3_audit.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== U0: D3 MECHANISM AUDIT (6 SEEDS MEAN) ===")
    hdr = f"{'Regime':16s} | {'s_min':6s} | {'ParamR2':7s} | {'Unseen':7s} | {'ObsEn%':6s} | {'TR_cos':6s} | {'Xtalk':6s} | {'Sens':6s} | {'OpSep':6s} | {'NLErr':6s} | {'Drf16':6s}"
    print(hdr)
    print("-" * len(hdr))
    for r in regimes:
        s = summary[r]
        print(f"{r:16s} | {s['sigma_min'][0]:6.4f} | {s['param_R2'][0]:+7.4f} | {s['unseen_probe_R2'][0]:+7.4f} | "
              f"{s['1a_obs_subspace_energy'][0]*100:5.1f}% | {s['1b_task_readout_cos'][0]:6.4f} | "
              f"{s['2_attr_grad_crosstalk'][0]:6.4f} | {s['3_readout_sensitivity'][0]:6.2f} | "
              f"{s['4_operator_separability'][0]:6.4f} | {s['5a_readout_nonlin_err'][0]:6.4f} | {s['5b_continuation_drift16'][0]:6.3f}")
    print(f"Saved u0_d3_audit.json in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

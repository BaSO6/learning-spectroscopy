#!/usr/bin/env python3
"""
U7: 64-to-256 Step Post-RL Continuation Retention & 5-Mode Failure Diagnosis.
Tests D0_plain, D3_ident_opt, D4_prospective across:
  - T_RL in {1, 4, 16} steps of unknown RL
  - T_suffix in {0, 8, 32, 64, 128, 256} steps of ordinary continuation training
Strictly separates Permission B (drift-removed control) vs Permission C (single-endpoint frozen M0 / dynamic Mt).
Measures all 5 failure modes:
  1. Signal decay (paired history weight-diff norm)
  2. Signal rotation (cos between t=0 and t=T credit direction)
  3. Observation drift (||M_t - M_0||_F / ||M_0||_F)
  4. Interference aliasing (|cos(RL_signal_dir, continuation_drift_dir)|)
  5. True unidentifiability & improved subspace-residual abstention vs naive-norm abstention
Huawei GPU0, 6 seeds, FP32 (allow_tf32=False).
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


def cos_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def get_hist_neut(m, probe_xy):
    m.eval()
    with torch.no_grad():
        lg_h = m.forward_all_depths(probe_xy, q_id=3)[-1]
        lg_n = m.forward_all_depths(probe_xy, q_id=4)[-1]
        fh = (lg_h[:, 2] - lg_h[:, 3]).cpu().numpy().astype(np.float64)
        fn = (lg_n[:, 4] - lg_n[:, 5]).cpu().numpy().astype(np.float64)
        return fh, fn


def train_pure_ce(base, regime, rng, steps=110, lr=3e-3):
    m = copy.deepcopy(base)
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
        else:
            style = int(rng.integers(0, 3))
            d_t = m.forward_all_depths(xy, q_id=2, style_id=style)
            d_h = m.forward_all_depths(xy, q_id=3, style_id=style)
            for d_idx, wt in [(0, 0.4), (2, 0.4), (3, 1.0)]:
                loss = loss + wt * 0.5 * (
                    F.cross_entropy(d_t[d_idx][:, :2], torch.zeros(32, dtype=torch.long, device=DEVICE))
                    + F.cross_entropy(d_t[d_idx][:, :2], torch.ones(32, dtype=torch.long, device=DEVICE))
                    + F.cross_entropy(d_h[d_idx][:, 2:4], torch.zeros(32, dtype=torch.long, device=DEVICE))
                    + F.cross_entropy(d_h[d_idx][:, 2:4], torch.ones(32, dtype=torch.long, device=DEVICE))
                )
            # Neutral synonym bridge (pure CE, zero RL labels)
            xy_syn = torch.tensor(rng.uniform(-1.0, 1.0, size=(16, 2)), dtype=torch.float32, device=DEVICE)
            loss = loss + 0.8 * (
                F.cross_entropy(m.forward_all_depths(xy_syn, q_id=2, style_id=8)[-1][:, :2], torch.zeros(16, dtype=torch.long, device=DEVICE))
                + F.cross_entropy(m.forward_all_depths(xy_syn, q_id=3, style_id=8)[-1][:, 2:4], torch.zeros(16, dtype=torch.long, device=DEVICE))
                + F.cross_entropy(m.forward_all_depths(xy_syn, q_id=2, style_id=9)[-1][:, :2], torch.ones(16, dtype=torch.long, device=DEVICE))
                + F.cross_entropy(m.forward_all_depths(xy_syn, q_id=3, style_id=9)[-1][:, 2:4], torch.ones(16, dtype=torch.long, device=DEVICE))
            )
            if regime == "D4_prospective":
                # Dual-channel neutral reference + explicit orthogonal ordinary-task stability
                lg_n = m.forward_all_depths(xy, q_id=4, style_id=style)[-1][:, 4:6]
                loss = loss + 0.8 * 0.5 * (
                    F.cross_entropy(lg_n, torch.zeros(32, dtype=torch.long, device=DEVICE))
                    + F.cross_entropy(lg_n, torch.ones(32, dtype=torch.long, device=DEVICE))
                )
        loss.backward()
        opt.step()
    m.eval()
    return m


def walsh_basis_4(xy_np):
    # 4 attributes: [x, y, x*y, x^2-y^2]
    x, y = xy_np[:, 0], xy_np[:, 1]
    return np.column_stack([x, y, x * y, x**2 - y**2])


def compute_response_matrix(m, probe_xy, beta_basis_dirs, eta=0.015):
    """M[j, k] = df_j under unit credit along basis k (k=0..3)."""
    params = list(m.parameters())
    w0 = flat_params(m)
    fh0, fn0 = get_hist_neut(m, probe_xy)
    xy_np = probe_xy.cpu().numpy()
    B = walsh_basis_4(xy_np)
    M = np.zeros((len(xy_np), 4), dtype=np.float64)
    for k in range(4):
        m.zero_grad()
        lp = F.log_softmax(m.forward_all_depths(probe_xy, q_id=2)[-1][:, :2], dim=-1)[:, 0]
        A_t = torch.tensor(B[:, k], dtype=torch.float32, device=DEVICE)
        dw = -eta * flat_grad(-(A_t * lp).mean(), params)
        with torch.no_grad():
            off = 0
            for p in params:
                n = p.numel()
                p.copy_((w0[off:off+n] + dw[off:off+n]).view_as(p))
                off += n
        fh1, _ = get_hist_neut(m, probe_xy)
        M[:, k] = fh1 - fh0
    with torch.no_grad():
        off = 0
        for p in params:
            n = p.numel()
            p.copy_(w0[off:off+n].view_as(p))
            off += n
    return M


def run_rl_steps(m, beta_true, T_rl, rng, lr=1.5e-2):
    m = copy.deepcopy(m)
    m.train()
    opt = torch.optim.SGD(m.parameters(), lr=lr)
    for _ in range(T_rl):
        xy_np = rng.uniform(-1.0, 1.0, size=(32, 2))
        B = walsh_basis_4(xy_np)
        A = B @ beta_true
        xy = torch.tensor(xy_np, dtype=torch.float32, device=DEVICE)
        opt.zero_grad()
        lp = F.log_softmax(m.forward_all_depths(xy, q_id=2)[-1][:, :2], dim=-1)[:, 0]
        loss = -(torch.tensor(A, dtype=torch.float32, device=DEVICE) * lp).mean()
        loss.backward()
        opt.step()
    m.eval()
    return m


def step_ordinary_continuation(m, opt, n_steps, rng):
    m.train()
    for _ in range(n_steps):
        xy = torch.tensor(rng.uniform(-1.0, 1.0, size=(32, 2)), dtype=torch.float32, device=DEVICE)
        ord_tgt = ((xy[:, 0] > 0).long() * 2 + (xy[:, 1] > 0).long())
        opt.zero_grad()
        F.cross_entropy(m.forward_all_depths(xy, q_id=5)[-1][:, 6:10], ord_tgt).backward()
        opt.step()
    m.eval()


def main():
    t0 = time.time()
    regimes = ["D0_plain", "D3_ident_opt", "D4_prospective"]
    T_rls = [1, 4, 16]
    T_suffixes = [0, 8, 32, 64, 128, 256]
    raw = {r: {str(tr): {str(ts): [] for ts in T_suffixes} for tr in T_rls} for r in regimes}
    abstain_stats = {"naive_norm_abstain": [], "subspace_resid_abstain": [], "unid_resid_ratio": [], "ident_resid_ratio": []}

    for seed in range(6):
        torch.manual_seed(600 + seed)
        np.random.seed(600 + seed)
        base = LoopSpectrometerModel().to(DEVICE)
        probe_xy = torch.tensor(np.random.default_rng(700 + seed).uniform(-1.0, 1.0, size=(16, 2)), dtype=torch.float32, device=DEVICE)
        beta_true = np.array([0.85, -0.55, 0.70, -0.40], dtype=np.float64)

        for r in regimes:
            m_prep = train_pure_ce(base, r, np.random.default_rng(1200 + seed * 19))
            M0 = compute_response_matrix(m_prep, probe_xy, None)
            M0_pinv = np.linalg.pinv(M0, rcond=1e-2)
            fh0_base, fn0_base = get_hist_neut(m_prep, probe_xy)
            w_prep = flat_params(m_prep)

            for tr in T_rls:
                m_rl = run_rl_steps(m_prep, beta_true, tr, np.random.default_rng(2000 + seed * 37 + tr))
                # Control arm: ZERO RL, identical ordinary continuation sequence!
                m_ctrl = copy.deepcopy(m_prep)
                w_rl_init = flat_params(m_rl)
                dw_rl_0 = (w_rl_init - w_prep).cpu().numpy().astype(np.float64)
                norm_rl_0 = float(np.linalg.norm(dw_rl_0)) + 1e-12

                opt_rl = torch.optim.AdamW(m_rl.parameters(), lr=8e-4, weight_decay=1e-4)
                opt_ctrl = torch.optim.AdamW(m_ctrl.parameters(), lr=8e-4, weight_decay=1e-4)

                prev_t = 0
                for ts in T_suffixes:
                    delta_steps = ts - prev_t
                    if delta_steps > 0:
                        rng_c1 = np.random.default_rng(8000 + seed * 100 + ts)
                        rng_c2 = np.random.default_rng(8000 + seed * 100 + ts)
                        step_ordinary_continuation(m_rl, opt_rl, delta_steps, rng_c1)
                        step_ordinary_continuation(m_ctrl, opt_ctrl, delta_steps, rng_c2)
                    prev_t = ts

                    fh_rl, fn_rl = get_hist_neut(m_rl, probe_xy)
                    fh_ctrl, fn_ctrl = get_hist_neut(m_ctrl, probe_xy)
                    Mt = compute_response_matrix(m_ctrl, probe_xy, None)
                    Mt_pinv = np.linalg.pinv(Mt, rcond=1e-2)

                    # Permission C (single-endpoint native readout: NO control arm!)
                    b_permC_M0 = M0_pinv @ (fh_rl - np.mean(fh_rl))
                    b_permC_Mt = Mt_pinv @ (fh_rl - np.mean(fh_rl))
                    # Permission C dual-channel (fh - fn, still NO external control arm!)
                    b_permC_dual = M0_pinv @ ((fh_rl - fn_rl) - np.mean(fh_rl - fn_rl))
                    # Permission B (drift-removed using control arm!)
                    b_permB = Mt_pinv @ (fh_rl - fh_ctrl)

                    # 5-mode failure diagnostics!
                    w_rl_t = flat_params(m_rl)
                    w_ctrl_t = flat_params(m_ctrl)
                    dw_diff_t = (w_rl_t - w_ctrl_t).cpu().numpy().astype(np.float64)
                    dw_cont_t = (w_ctrl_t - w_prep).cpu().numpy().astype(np.float64)

                    mode1_decay_ratio = float(np.linalg.norm(dw_diff_t) / norm_rl_0)
                    mode2_rotation_cos = cos_sim(dw_rl_0, dw_diff_t)
                    mode3_obs_drift = float(np.linalg.norm(Mt - M0) / (np.linalg.norm(M0) + 1e-12))
                    mode4_aliasing = abs(cos_sim(dw_rl_0, dw_cont_t)) if ts > 0 else 0.0

                    raw[r][str(tr)][str(ts)].append({
                        "permC_M0_cos": cos_sim(beta_true, b_permC_M0),
                        "permC_Mt_cos": cos_sim(beta_true, b_permC_Mt),
                        "permC_dual_cos": cos_sim(beta_true, b_permC_dual),
                        "permB_ctrl_cos": cos_sim(beta_true, b_permB),
                        "mode1_signal_retention_norm": mode1_decay_ratio,
                        "mode2_signal_rotation_cos": mode2_rotation_cos,
                        "mode3_obs_matrix_drift": mode3_obs_drift,
                        "mode4_interference_aliasing": mode4_aliasing,
                    })

            # Mode 5: Unidentifiable cancelling history (+beta then -beta) vs identifiable (+beta) + subspace-residual abstention!
            if r == "D3_ident_opt":
                m_ident = run_rl_steps(m_prep, beta_true, 4, np.random.default_rng(5500 + seed))
                # Cancelling history: +beta then -beta on same data
                m_cancel = run_rl_steps(m_prep, beta_true, 4, np.random.default_rng(5500 + seed))
                m_cancel = run_rl_steps(m_cancel, -beta_true, 4, np.random.default_rng(5500 + seed))
                # Add 16 steps of ordinary continuation to both (realistic drift!)
                step_ordinary_continuation(m_ident, torch.optim.AdamW(m_ident.parameters(), lr=8e-4), 16, np.random.default_rng(6600 + seed))
                step_ordinary_continuation(m_cancel, torch.optim.AdamW(m_cancel.parameters(), lr=8e-4), 16, np.random.default_rng(6600 + seed))
                m_ref = copy.deepcopy(m_prep)
                step_ordinary_continuation(m_ref, torch.optim.AdamW(m_ref.parameters(), lr=8e-4), 16, np.random.default_rng(6600 + seed))
                fh_id, _ = get_hist_neut(m_ident, probe_xy)
                fh_ca, _ = get_hist_neut(m_cancel, probe_xy)
                fh_rf, _ = get_hist_neut(m_ref, probe_xy)

                # Naive norm test (single-endpoint centered norm)
                y_id = fh_id - fh_rf
                y_ca = fh_ca - fh_rf
                # Subspace-explained ratio: ||M0 M0^+ y|| / ||y|| (tests if residual lies in credit subspace!)
                proj_id = M0 @ (M0_pinv @ y_id)
                proj_ca = M0 @ (M0_pinv @ y_ca)
                r_id = float(np.linalg.norm(proj_id) / (np.linalg.norm(y_id) + 1e-12))
                r_ca = float(np.linalg.norm(proj_ca) / (np.linalg.norm(y_ca) + 1e-12))
                abstain_stats["ident_resid_ratio"].append(r_id)
                abstain_stats["unid_resid_ratio"].append(r_ca)
                # Naive single-endpoint norm ratio
                abstain_stats["naive_norm_abstain"].append(1.0 if np.linalg.norm(fh_ca - fh0_base) < 0.5 * np.linalg.norm(fh_id - fh0_base) else 0.0)
                # Improved drift-removed SNR + subspace-projection abstention
                abstain_stats["subspace_resid_abstain"].append(1.0 if np.linalg.norm(proj_ca) < 0.35 * np.linalg.norm(proj_id) else 0.0)

        print(f"  [U7 Seed {seed+1}/6] done ({time.time()-t0:.1f}s)", flush=True)

    summary = {}
    keys = list(raw["D0_plain"]["4"]["0"][0].keys())
    for r in regimes:
        summary[r] = {}
        for tr in [str(x) for x in T_rls]:
            summary[r][tr] = {}
            for ts in [str(x) for x in T_suffixes]:
                summary[r][tr][ts] = {}
                for k in keys:
                    v = np.array([x[k] for x in raw[r][tr][ts]])
                    summary[r][tr][ts][k] = [float(np.mean(v)), float(1.96 * np.std(v, ddof=1) / np.sqrt(len(v)))]

    mode5 = {
        "naive_norm_abstain_rate": float(np.mean(abstain_stats["naive_norm_abstain"])),
        "subspace_proj_abstain_rate": float(np.mean(abstain_stats["subspace_resid_abstain"])),
        "ident_subspace_explained_ratio": float(np.mean(abstain_stats["ident_resid_ratio"])),
        "unid_subspace_explained_ratio": float(np.mean(abstain_stats["unid_resid_ratio"])),
    }

    out = {"experiment": "U7_256step_retention_5modes", "elapsed_sec": time.time() - t0, "summary": summary, "mode5_abstention": mode5}
    os.makedirs("/home/ma-user/e2e_spectrometer/results", exist_ok=True)
    with open("/home/ma-user/e2e_spectrometer/results/u7_retention_256.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== U7: 0..256 STEP RETENTION (T_RL=4, 6 SEEDS MEAN) ===")
    for r in regimes:
        print(f"  [{r}]")
        for ts in ("0", "8", "32", "64", "128", "256"):
            s = summary[r]["4"][ts]
            print(f"    t={int(ts):3d} | PermC_M0={s['permC_M0_cos'][0]:+.3f} PermC_Mt={s['permC_Mt_cos'][0]:+.3f} PermB={s['permB_ctrl_cos'][0]:+.3f} | decay={s['mode1_signal_retention_norm'][0]:.2f} rot={s['mode2_signal_rotation_cos'][0]:+.3f} drift={s['mode3_obs_matrix_drift'][0]:.2f} alias={s['mode4_interference_aliasing'][0]:.3f}")
    print(f"  Mode 5 Abstention: naive={mode5['naive_norm_abstain_rate']*100:.1f}% vs subspace_proj={mode5['subspace_proj_abstain_rate']*100:.1f}%")
    print(f"Saved u7_retention_256.json in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

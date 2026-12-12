#!/usr/bin/env python3
"""
P3 Small 4-Loop (6 dev + 6 confirm seeds, exact Student-t 95% CIs, t_crit=2.5706 for df=5):
  - Strict Counterfactual Pairing: delta_W_t^{RL} = W_t^{RL+SFT} - W_t^{SFT control}
    (matched continuation data, randomness, and optimizer initialization!)
  - Compares SGD vs AdamW continuation to diagnose U7's 67.58x norm amplification!
  - Tests Drift-Subspace-Projected Frozen Permission C Decoder (PermC_drift_proj:
    calibrates top-k ordinary-SFT drift subspace U_drift BEFORE RL, zero test-time control arm!)
    against PermC_raw, PermC_centered, and PermB_ctrl across t = 0, 8, 32, 64, 128!
Huawei GPU0, strict IEEE-754 FP32 (allow_tf32=False).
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


def flat_grad(scalar, params):
    gs = torch.autograd.grad(scalar, params, retain_graph=False, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(gs, params)]).detach()


def cos_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def get_hist_4loop(m, probe_xy):
    m.eval()
    with torch.no_grad():
        outs = m.forward_all_depths(probe_xy, q_id=3)
        return np.concatenate([(lg[:, 2] - lg[:, 3]).cpu().numpy().astype(np.float64) for lg in outs], axis=0)


def walsh_basis_4(xy_np):
    x, y = xy_np[:, 0], xy_np[:, 1]
    return np.column_stack([x, y, x * y, x**2 - y**2])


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
        loss.backward(); opt.step()
    m.eval()
    return m


def compute_M0_4loop(m, probe_xy, eta=0.015):
    params = list(m.parameters())
    w0 = flat_params(m)
    f0 = get_hist_4loop(m, probe_xy)
    B = walsh_basis_4(probe_xy.cpu().numpy())
    M = np.zeros((len(f0), 4), dtype=np.float64)
    for k in range(4):
        m.zero_grad()
        lp = F.log_softmax(m.forward_all_depths(probe_xy, q_id=2)[-1][:, :2], dim=-1)[:, 0]
        dw = -eta * flat_grad(-(torch.tensor(B[:, k], dtype=torch.float32, device=DEVICE) * lp).mean(), params)
        with torch.no_grad():
            off = 0
            for p in params:
                n = p.numel(); p.copy_((w0[off:off+n] + dw[off:off+n]).view_as(p)); off += n
        M[:, k] = get_hist_4loop(m, probe_xy) - f0
    with torch.no_grad():
        off = 0
        for p in params:
            n = p.numel(); p.copy_(w0[off:off+n].view_as(p)); off += n
    return M


def calibrate_drift_subspace_preRL(m_prep, probe_xy, opt_type, n_cal_runs=8, k_sub=6):
    """
    PURELY PRE-RL CALIBRATION (ZERO RL info, ZERO test-time control arm!):
    Runs unlabeled ordinary-SFT continuation episodes on copies of m_prep to estimate
    the principal readout drift subspace U_drift [64, k_sub], yielding the frozen
    drift-invariant projector P_perp = I - U_drift U_drift^T for Permission C!
    """
    f0 = get_hist_4loop(m_prep, probe_xy)
    drifts = []
    for run_i in range(n_cal_runs):
        mc = copy.deepcopy(m_prep)
        opt = torch.optim.SGD(mc.parameters(), lr=5e-3) if opt_type == "sgd" else torch.optim.AdamW(mc.parameters(), lr=8e-4, weight_decay=1e-4)
        rng_c = np.random.default_rng(33000 + run_i)
        mc.train()
        for step in range(32):
            xy = torch.tensor(rng_c.uniform(-1.0, 1.0, size=(32, 2)), dtype=torch.float32, device=DEVICE)
            tgt = ((xy[:, 0] > 0).long() * 2 + (xy[:, 1] > 0).long())
            opt.zero_grad()
            F.cross_entropy(mc.forward_all_depths(xy, q_id=5)[-1][:, 6:10], tgt).backward()
            opt.step()
            if step in (7, 15, 31):
                drifts.append(get_hist_4loop(mc, probe_xy) - f0)
    D_mat = np.stack(drifts, axis=1)  # [64, 24]
    U, _, _ = np.linalg.svd(D_mat, full_matrices=False)
    U_drift = U[:, :k_sub]
    P_perp = np.eye(len(f0)) - U_drift @ U_drift.T
    return P_perp


def main():
    t0 = time.time()
    regimes = ["D0_plain", "D4_prospective"]
    opt_types = ["sgd", "adamw"]
    steps_eval = [0, 8, 32, 64, 128]
    dev_raw = {o: {r: {str(t): [] for t in steps_eval} for r in regimes} for o in opt_types}
    conf_raw = {o: {r: {str(t): [] for t in steps_eval} for r in regimes} for o in opt_types}

    for seed_idx in range(12):
        torch.manual_seed(900 + seed_idx); np.random.seed(900 + seed_idx)
        base = LoopSpectrometerModel().to(DEVICE)
        probe_xy = torch.tensor(np.random.default_rng(950 + seed_idx).uniform(-1.0, 1.0, size=(16, 2)), dtype=torch.float32, device=DEVICE)
        beta_true = np.array([0.85, -0.55, 0.70, -0.40], dtype=np.float64)
        bucket = dev_raw if seed_idx < 6 else conf_raw

        for r in regimes:
            m_prep = train_pure_ce(base, r, np.random.default_rng(1400 + seed_idx * 19))
            M0 = compute_M0_4loop(m_prep, probe_xy)
            M0_pinv = np.linalg.pinv(M0, rcond=1e-2)
            f0_base = get_hist_4loop(m_prep, probe_xy)
            w_prep = flat_params(m_prep)

            # 4 steps of unknown RL
            m_rl_0 = copy.deepcopy(m_prep)
            m_rl_0.train()
            opt_rl0 = torch.optim.SGD(m_rl_0.parameters(), lr=1.5e-2)
            rng_rl = np.random.default_rng(2500 + seed_idx * 37)
            for _ in range(4):
                xy_np = rng_rl.uniform(-1.0, 1.0, size=(32, 2))
                A = walsh_basis_4(xy_np) @ beta_true
                xy = torch.tensor(xy_np, dtype=torch.float32, device=DEVICE)
                opt_rl0.zero_grad()
                lp = F.log_softmax(m_rl_0.forward_all_depths(xy, q_id=2)[-1][:, :2], dim=-1)[:, 0]
                (-(torch.tensor(A, dtype=torch.float32, device=DEVICE) * lp).mean()).backward()
                opt_rl0.step()
            m_rl_0.eval()
            dw_rl_0 = (flat_params(m_rl_0) - w_prep).cpu().numpy().astype(np.float64)
            norm_rl_0 = float(np.linalg.norm(dw_rl_0)) + 1e-12

            for opt_type in opt_types:
                # Calibrate frozen drift-invariant Permission C projector BEFORE RL (zero test-time control!)
                P_perp = calibrate_drift_subspace_preRL(m_prep, probe_xy, opt_type, n_cal_runs=6, k_sub=8)
                M0_proj_pinv = np.linalg.pinv(P_perp @ M0, rcond=1e-2)

                # Strict Counterfactual Pair: identical data, identical rng, identical optimizer init!
                m_rl = copy.deepcopy(m_rl_0)
                m_ctrl = copy.deepcopy(m_prep)
                if opt_type == "sgd":
                    opt_a = torch.optim.SGD(m_rl.parameters(), lr=5e-3)
                    opt_b = torch.optim.SGD(m_ctrl.parameters(), lr=5e-3)
                else:
                    opt_a = torch.optim.AdamW(m_rl.parameters(), lr=8e-4, weight_decay=1e-4)
                    opt_b = torch.optim.AdamW(m_ctrl.parameters(), lr=8e-4, weight_decay=1e-4)

                prev_t = 0
                for ts in steps_eval:
                    n_add = ts - prev_t
                    if n_add > 0:
                        rng_step = np.random.default_rng(77000 + seed_idx * 1000 + ts)
                        batches = []
                        for _ in range(n_add):
                            xy_b = torch.tensor(rng_step.uniform(-1.0, 1.0, size=(32, 2)), dtype=torch.float32, device=DEVICE)
                            tgt_b = ((xy_b[:, 0] > 0).long() * 2 + (xy_b[:, 1] > 0).long())
                            batches.append((xy_b, tgt_b))
                        m_rl.train(); m_ctrl.train()
                        for xy_b, tgt_b in batches:
                            opt_a.zero_grad(); F.cross_entropy(m_rl.forward_all_depths(xy_b, q_id=5)[-1][:, 6:10], tgt_b).backward(); opt_a.step()
                            opt_b.zero_grad(); F.cross_entropy(m_ctrl.forward_all_depths(xy_b, q_id=5)[-1][:, 6:10], tgt_b).backward(); opt_b.step()
                        m_rl.eval(); m_ctrl.eval()
                    prev_t = ts

                    # Exact counterfactual weight difference: delta W_t^{RL} = W_t^{RL+SFT} - W_t^{SFT control}
                    dw_cf = (flat_params(m_rl) - flat_params(m_ctrl)).cpu().numpy().astype(np.float64)
                    cf_norm_ratio = float(np.linalg.norm(dw_cf) / norm_rl_0)
                    cf_dir_cos = cos_sim(dw_rl_0, dw_cf)

                    f_rl = get_hist_4loop(m_rl, probe_xy)
                    f_ctrl = get_hist_4loop(m_ctrl, probe_xy)
                    df_raw = f_rl - f0_base
                    df_centered = f_rl - np.mean(f_rl)

                    b_permC_raw = M0_pinv @ df_raw
                    b_permC_cen = M0_pinv @ df_centered
                    # DRIFT-INVARIANT FROZEN PERMISSION C DECODER (ZERO TEST-TIME CONTROL ARM!)
                    b_permC_driftproj = M0_proj_pinv @ (P_perp @ df_raw)
                    # Permission B (counterfactual control-subtracted reference)
                    b_permB = M0_pinv @ (f_rl - f_ctrl)

                    bucket[opt_type][r][str(ts)].append({
                        "cf_norm_ratio": cf_norm_ratio,
                        "cf_dir_cos": cf_dir_cos,
                        "permC_raw_cos": cos_sim(beta_true, b_permC_raw),
                        "permC_centered_cos": cos_sim(beta_true, b_permC_cen),
                        "permC_driftproj_cos": cos_sim(beta_true, b_permC_driftproj),
                        "permB_ctrl_cos": cos_sim(beta_true, b_permB),
                    })
        print(f"  [P3 Seed {seed_idx+1}/12] done ({time.time()-t0:.1f}s)", flush=True)

    def agg_t(raw_dict):
        out = {}
        for o in opt_types:
            out[o] = {}
            for r in regimes:
                out[o][r] = {}
                for ts in [str(x) for x in steps_eval]:
                    out[o][r][ts] = {}
                    for k in raw_dict[o][r][ts][0].keys():
                        v = np.array([x[k] for x in raw_dict[o][r][ts]])
                        ci = T_CRIT_DF5 * float(np.std(v, ddof=1)) / np.sqrt(len(v))
                        out[o][r][ts][k] = [float(np.mean(v)), ci]
        return out

    summary = {"dev_6seeds_t95": agg_t(dev_raw), "confirm_6seeds_t95": agg_t(conf_raw)}
    os.makedirs("/home/ma-user/inv_taylor_p1_p3/results", exist_ok=True)
    with open("/home/ma-user/inv_taylor_p1_p3/results/p3_counterfactual_small.json", "w") as f:
        json.dump({"experiment": "P3_counterfactual_retention_12seeds", "elapsed_sec": time.time() - t0, "summary": summary}, f, indent=2)

    print("\n=== P3 CONFIRMATION (6 SEEDS, EXACT STUDENT-t 95% CI): COUNTERFACTUAL & DRIFT-PROJ PERM C ===")
    c = summary["confirm_6seeds_t95"]
    for o in opt_types:
        print(f"--- Continuation Optimizer: {o.upper()} ---")
        for r in regimes:
            print(f"  [{r}]")
            for ts in ("0", "8", "32", "64", "128"):
                s = c[o][r][ts]
                print(f"    t={int(ts):3d} | cf_norm={s['cf_norm_ratio'][0]:6.2f} cf_cos={s['cf_dir_cos'][0]:+.3f} | "
                      f"PermC_raw={s['permC_raw_cos'][0]:+.3f} | PermC_driftProj={s['permC_driftproj_cos'][0]:+.3f}±{s['permC_driftproj_cos'][1]:.3f} | "
                      f"PermB={s['permB_ctrl_cos'][0]:+.3f}")
    print(f"Saved p3_counterfactual_small.json in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

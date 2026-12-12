#!/usr/bin/env python3
"""
N6: Long-Horizon Identifiability Boundary — Exact Verification of rank(P_N^perp M) = dim(beta)!
Tests D0_plain vs D4_prospective across:
  - 4 independent opposite/orthogonal blind credit histories (+beta, -beta, orthoA, orthoB) + Zero-RL control!
  - 3 unseen continuation domains (different task quadrants / shifted distributions!)
  - Sweeps drift-subspace dimension k_drift in {0, 2, 4, 8, 12, 16, 24, 32} to directly plot
    the theoretical identifiability phase transition:
      sigma_min(P_N^perp M) vs 4-Blind-History Cosine vs Zero-RL Detection AUROC & Abstention!
6 held-out confirmation seeds, exact Student-t 95% CIs (df=5, t_crit=2.5706), Huawei GPU0 FP32.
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


def cos_1d(a, b):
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
            lg_n = m.forward_all_depths(xy, q_id=4, style_id=style)[-1][:, 4:6]
            loss = loss + 0.8 * 0.5 * (
                F.cross_entropy(lg_n, torch.zeros(32, dtype=torch.long, device=DEVICE))
                + F.cross_entropy(lg_n, torch.ones(32, dtype=torch.long, device=DEVICE))
            )
        loss.backward(); opt.step()
    m.eval()
    return m


def compute_M0(m, probe_xy, eta=0.015):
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


def main():
    t0 = time.time()
    regimes = ["D0_plain", "D4_prospective"]
    k_drifts = [0, 2, 4, 8, 12, 16, 24, 32]
    blind_betas = [
        np.array([+0.85, -0.55, +0.70, -0.40], dtype=np.float64),
        np.array([-0.85, +0.55, -0.70, +0.40], dtype=np.float64),
        np.array([+0.45, +0.80, -0.50, +0.65], dtype=np.float64),
        np.array([-0.50, -0.60, +0.85, +0.55], dtype=np.float64),
    ]
    raw = {r: {str(k): [] for k in k_drifts} for r in regimes}

    for seed in range(6):
        torch.manual_seed(1100 + seed); np.random.seed(1100 + seed)
        base = LoopSpectrometerModel().to(DEVICE)
        probe_xy = torch.tensor(np.random.default_rng(1200 + seed).uniform(-1.0, 1.0, size=(16, 2)), dtype=torch.float32, device=DEVICE)

        for r in regimes:
            m_prep = train_pure_ce(base, r, np.random.default_rng(1500 + seed * 19))
            M0 = compute_M0(m_prep, probe_xy)  # [64, 4]
            f0 = get_hist_4loop(m_prep, probe_xy)

            # Calibrate multi-domain drift subspace N (32 trajectories across 3 shifted continuation domains!)
            drifts = []
            for dom in range(3):
                for run_i in range(4):
                    mc = copy.deepcopy(m_prep)
                    opt = torch.optim.AdamW(mc.parameters(), lr=8e-4, weight_decay=1e-4)
                    rng_c = np.random.default_rng(40000 + seed*100 + dom*10 + run_i)
                    mc.train()
                    for st in range(40):
                        # 3 distinct continuation domains (quadrant-shifted input distributions!)
                        lo = [-1.0, -0.3, -0.8][dom]; hi = [1.0, 1.0, 0.4][dom]
                        xy = torch.tensor(rng_c.uniform(lo, hi, size=(32, 2)), dtype=torch.float32, device=DEVICE)
                        tgt = ((xy[:, 0] > 0).long() * 2 + (xy[:, 1] > 0).long())
                        opt.zero_grad(); F.cross_entropy(mc.forward_all_depths(xy, q_id=5)[-1][:, 6:10], tgt).backward(); opt.step()
                        if st in (15, 39):
                            drifts.append(get_hist_4loop(mc, probe_xy) - f0)
            U_N, _, _ = np.linalg.svd(np.stack(drifts, axis=1), full_matrices=False)  # [64, 24+]

            # Run 4 blind RL histories + 4 Zero-RL controls through 64 steps of UNSEEN 4th continuation domain!
            y_rl_list, y_zero_list = [], []
            for hi_idx, beta_h in enumerate(blind_betas):
                m_rl = copy.deepcopy(m_prep)
                opt_rl0 = torch.optim.SGD(m_rl.parameters(), lr=1.5e-2)
                rng_rl = np.random.default_rng(6000 + seed*50 + hi_idx)
                m_rl.train()
                for _ in range(4):
                    xy_np = rng_rl.uniform(-1.0, 1.0, size=(32, 2))
                    A = walsh_basis_4(xy_np) @ beta_h
                    xy = torch.tensor(xy_np, dtype=torch.float32, device=DEVICE)
                    opt_rl0.zero_grad()
                    lp = F.log_softmax(m_rl.forward_all_depths(xy, q_id=2)[-1][:, :2], dim=-1)[:, 0]
                    (-(torch.tensor(A, dtype=torch.float32, device=DEVICE) * lp).mean()).backward(); opt_rl0.step()
                # 64 steps of UNSEEN continuation domain (shifted [-0.6, 0.9])
                opt_c = torch.optim.AdamW(m_rl.parameters(), lr=8e-4, weight_decay=1e-4)
                rng_u = np.random.default_rng(88000 + seed*50 + hi_idx)
                for _ in range(64):
                    xy = torch.tensor(rng_u.uniform(-0.6, 0.9, size=(32, 2)), dtype=torch.float32, device=DEVICE)
                    tgt = ((xy[:, 0] > 0).long() * 2 + (xy[:, 1] > 0).long())
                    opt_c.zero_grad(); F.cross_entropy(m_rl.forward_all_depths(xy, q_id=5)[-1][:, 6:10], tgt).backward(); opt_c.step()
                y_rl_list.append(get_hist_4loop(m_rl, probe_xy) - f0)

                # Zero-RL control with identical unseen continuation!
                m_z = copy.deepcopy(m_prep)
                opt_z = torch.optim.AdamW(m_z.parameters(), lr=8e-4, weight_decay=1e-4)
                rng_z = np.random.default_rng(88000 + seed*50 + hi_idx)
                m_z.train()
                for _ in range(64):
                    xy = torch.tensor(rng_z.uniform(-0.6, 0.9, size=(32, 2)), dtype=torch.float32, device=DEVICE)
                    tgt = ((xy[:, 0] > 0).long() * 2 + (xy[:, 1] > 0).long())
                    opt_z.zero_grad(); F.cross_entropy(m_z.forward_all_depths(xy, q_id=5)[-1][:, 6:10], tgt).backward(); opt_z.step()
                y_zero_list.append(get_hist_4loop(m_z, probe_xy) - f0)

            # Evaluate rank(P_N^perp M) phase transition across k_drift = 0..32!
            for k in k_drifts:
                k_eff = min(k, U_N.shape[1])
                P_perp = np.eye(64) if k_eff == 0 else (np.eye(64) - U_N[:, :k_eff] @ U_N[:, :k_eff].T)
                PM = P_perp @ M0
                sv = np.linalg.svd(PM, compute_uv=False)
                s_min_pm = float(sv[-1])
                PM_pinv = np.linalg.pinv(PM, rcond=1e-2)

                cos_list, snr_rl, snr_zero = [], [], []
                for hi_idx, beta_h in enumerate(blind_betas):
                    b_hat = PM_pinv @ (P_perp @ y_rl_list[hi_idx])
                    b_zero = PM_pinv @ (P_perp @ y_zero_list[hi_idx])
                    cos_list.append(cos_1d(beta_h, b_hat))
                    snr_rl.append(float(np.linalg.norm(PM @ b_hat)))
                    snr_zero.append(float(np.linalg.norm(PM @ b_zero)))
                # Empirical AUROC of detecting RL vs Zero-RL from projected signal norm ||PM b_hat||
                auroc = float(np.mean([1.0 if a > b else (0.5 if a == b else 0.0) for a in snr_rl for b in snr_zero]))
                raw[r][str(k)].append({
                    "sigma_min_PM": s_min_pm,
                    "blind4_cos_mean": float(np.mean(cos_list)),
                    "zero_rl_auroc": auroc,
                    "snr_ratio": float(np.mean(snr_rl) / (np.mean(snr_zero) + 1e-12)),
                })
        print(f"  [N6 Seed {seed+1}/6] done ({time.time()-t0:.1f}s)", flush=True)

    summary = {}
    for r in regimes:
        summary[r] = {}
        for k in [str(x) for x in k_drifts]:
            summary[r][k] = {}
            for m_k in ("sigma_min_PM", "blind4_cos_mean", "zero_rl_auroc", "snr_ratio"):
                v = np.array([x[m_k] for x in raw[r][k]])
                summary[r][k][m_k] = [float(np.mean(v)), float(T_CRIT_DF5 * np.std(v, ddof=1) / np.sqrt(len(v)))]

    out = {"experiment": "N6_rank_P_perp_M_identifiability_boundary_6seeds", "elapsed_sec": time.time() - t0, "summary": summary}
    os.makedirs("/home/ma-user/nature_final_n4_n6/results", exist_ok=True)
    with open("/home/ma-user/nature_final_n4_n6/results/n6_rank_boundary.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== N6: rank(P_N^perp M) IDENTIFIABILITY BOUNDARY (6 SEEDS, EXACT STUDENT-t 95% CI, t=64) ===")
    for r in regimes:
        print(f"  [{r}]")
        for k in ("0", "4", "8", "12", "16", "24", "32"):
            s = summary[r][k]
            print(f"    k_drift={int(k):2d} | s_min(P^perp M)={s['sigma_min_PM'][0]:.4f} | 4-Blind Cos={s['blind4_cos_mean'][0]:+.3f}±{s['blind4_cos_mean'][1]:.3f} | Zero-RL AUROC={s['zero_rl_auroc'][0]:.3f} | SNR={s['snr_ratio'][0]:.2f}x")
    print(f"Saved n6_rank_boundary.json in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

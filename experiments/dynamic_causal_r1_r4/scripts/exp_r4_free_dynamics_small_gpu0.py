#!/usr/bin/env python3
"""
R4: True Free-Evolving Coupled Weight + Optimizer Dynamics Prediction (16 & 32 Steps)!
  - Real Branch:      S_{t+1} = T_hidden(S_t, D_t), where S_t = (W_t, m_t)
                      Recomputes LIVE gradients G(W_t, D_t) at its own evolved weights W_t!
  - Predicted Branch: S_hat_{t+1} = T_hat(S_hat_t, D_t), where S_hat_t = (W_hat_t, m_hat_t)
                      Recomputes ITS OWN LIVE gradients G(W_hat_t, D_t) at W_hat_t and evolves its own
                      estimated momentum m_hat_t — ZERO future state teacher-forcing!
  - Fits ONLY from allowed training-before/after probe observations (NEVER uses ground-truth hidden formula!).
  - Compares against: Linear operator baseline, No-History baseline, and Persistence baseline at t=1,4,8,16,32!
  - Also evaluates unseen-input update interaction prediction at the evolved t=16 state!
6 dev + 6 confirm seeds (exact Student-t 95% CIs, df=5, t_crit=2.5706), Huawei GPU0 FP32.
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

    def forward_all_depths(self, xy, q_id=2):
        x = self.build_seq(xy, q_id=q_id)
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


def feat_poly2(U):
    x, y = U[:, 0], U[:, 1]
    return np.column_stack([np.ones_like(x), x, y, x**2, x*y, y**2])


def r2_mat(yt, yp):
    mse = float(np.mean((yt - yp)**2))
    var = float(np.mean((yt - np.mean(yt, axis=0, keepdims=True))**2)) + 1e-18
    return float(1.0 - mse / var)


def cos_1d(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def pretrain_base(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed * 71 + 19)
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
    horizons = [1, 4, 8, 16, 32]
    dev_res, conf_res = [], []
    viz_traj = None

    # Hidden true dynamic RL law:
    # At each step t, recomputes LIVE gradient g_live(W_t, u_t) = nabla_W log pi(a=0 | u_t; W_t)
    # True hidden scalar credit: a_true(u) = 0.9*x - 0.6*y + 0.75*x*y + 0.3*(x^2 - y^2)
    # True hidden momentum optimizer: m_{t+1} = 0.70 * m_t + 0.30 * (a_true(u_t) * g_live(W_t, u_t))
    #                                 W_{t+1} = W_t + 0.008 * m_{t+1}
    TRUE_BETA = 0.70
    TRUE_LR = 0.008

    def true_credit(u):
        x, y = float(u[0]), float(u[1])
        return 0.9*x - 0.6*y + 0.75*x*y + 0.3*(x**2 - y**2)

    for seed_idx in range(12):
        m = pretrain_base(seed=2200 + seed_idx)
        params = list(m.parameters())
        w0 = flat_params(m)
        rng = np.random.default_rng(22000 + seed_idx)
        probe_fit = torch.tensor(rng.uniform(-1.0, 1.0, size=(8, 2)), dtype=torch.float32, device=DEVICE)
        probe_new = torch.tensor(rng.uniform(-1.0, 1.0, size=(8, 2)), dtype=torch.float32, device=DEVICE)
        f0_fit = get_4depth_obs(m, probe_fit).reshape(-1)
        f0_new = get_4depth_obs(m, probe_new)[3, :]

        def live_grad_at(w_vec, u_pt):
            set_flat_params(m, w_vec)
            m.zero_grad()
            xy = torch.tensor(np.array([u_pt]), dtype=torch.float32, device=DEVICE)
            lp = F.log_softmax(m.forward_all_depths(xy, q_id=2)[-1][:, :2], dim=-1)[0, 0]
            return flat_grad(lp, params)

        # ---- PHASE 1: OBSERVATION-ONLY IDENTIFICATION OF (a_hat(u), beta_hat, lr_hat) ---- #
        # Observer collects 24 single-step episodes (for nonlinear credit a_hat(u)) + 1 short 12-step
        # multi-step trajectory (for momentum beta_hat!) using ONLY probe readouts df_t!
        # Calibrate probe Jacobian J_0 [32, P] implicitly via dot-product with live_grad_at(w0, u)!
        U_cal = rng.uniform(-0.95, 0.95, size=(24, 2))
        a_obs_est = []
        for u in U_cal:
            g_u = live_grad_at(w0, u)
            # Unit-probe readout response direction for gradient g_u (calibrated from public input u!)
            set_flat_params(m, w0 + 1e-3 * g_u)
            r_unit = (get_4depth_obs(m, probe_fit).reshape(-1) - f0_fit) / 1e-3
            # Real black-box 1-step hidden update from m_0 = 0!
            dw_true = TRUE_LR * (1.0 - TRUE_BETA) * true_credit(u) * g_u
            set_flat_params(m, w0 + dw_true)
            r_obs = get_4depth_obs(m, probe_fit).reshape(-1) - f0_fit
            # Invert scalar effective step s_eff(u) = (r_unit . r_obs) / ||r_unit||^2 purely from outputs!
            s_eff = float(np.dot(r_unit, r_obs) / (np.dot(r_unit, r_unit) + 1e-12))
            a_obs_est.append(s_eff)
        set_flat_params(m, w0)
        a_obs_est = np.array(a_obs_est, dtype=np.float64)

        # Fit (1) Nonlinear credit polynomial a_hat(u) AND (2) Linear-only credit a_lin(u)
        Phi_c = feat_poly2(U_cal)
        theta_nl = np.linalg.solve(Phi_c.T @ Phi_c + 1e-5 * np.eye(6), Phi_c.T @ a_obs_est)
        X_lin = np.hstack([np.ones((len(U_cal), 1)), U_cal])
        theta_lin = np.linalg.solve(X_lin.T @ X_lin + 1e-5 * np.eye(3), X_lin.T @ a_obs_est)

        def s_hat_nl(u):
            return float(feat_poly2(np.array([u]))[0] @ theta_nl)

        def s_hat_lin(u):
            return float(np.array([1.0, u[0], u[1]]) @ theta_lin)

        # Identify hidden momentum decay beta_hat from ONE 12-step training trajectory (observation-only!)
        U_id = rng.uniform(-0.9, 0.9, size=(12, 2))
        w_cur = w0.clone(); m_cur = torch.zeros_like(w0)
        obs_id_traj = []
        for t in range(12):
            g_t = live_grad_at(w_cur, U_id[t])
            m_cur = TRUE_BETA * m_cur + (1.0 - TRUE_BETA) * true_credit(U_id[t]) * g_t
            w_cur = w_cur + TRUE_LR * m_cur
            set_flat_params(m, w_cur)
            obs_id_traj.append(get_4depth_obs(m, probe_fit).reshape(-1) - f0_fit)
        obs_id_traj = np.stack(obs_id_traj)  # [12, 32]

        # Grid-search beta_hat in [0.0, 0.90] by simulating FREE coupled rollout on U_id & matching obs_id_traj!
        best_beta, best_loss = 0.0, float("inf")
        for b_cand in np.linspace(0.0, 0.85, 18):
            w_sim = w0.clone(); m_sim = torch.zeros_like(w0)
            sim_obs = []
            for t in range(12):
                g_s = live_grad_at(w_sim, U_id[t])
                # Note: s_hat_nl(u) = lr * (1 - beta) * a_hat(u), so m_sim carries the scaled step directly!
                m_sim = float(b_cand) * m_sim + s_hat_nl(U_id[t]) * g_s
                w_sim = w_sim + m_sim
                set_flat_params(m, w_sim)
                sim_obs.append(get_4depth_obs(m, probe_fit).reshape(-1) - f0_fit)
            err = float(np.mean((obs_id_traj - np.stack(sim_obs))**2))
            if err < best_loss:
                best_loss, best_beta = err, float(b_cand)
        set_flat_params(m, w0)

        # ---- PHASE 2: TRUE FREE-EVOLVING COUPLED WEIGHT+OPTIMIZER DYNAMICS (32 STEPS, 6 UNSEEN EPISODES) ---- #
        # Both branches evolve their OWN weights (W_t vs W_hat_t) and optimizer momentum (m_t vs m_hat_t),
        # recomputing LIVE gradients at their OWN weights at every step!
        true_obs_all, nl_obs_all, lin_obs_all, nh_obs_all, per_obs_all = [], [], [], [], []
        true_w_all, nl_w_all, lin_w_all, nh_w_all, per_w_all = [], [], [], [], []
        inter_cos_t16 = []

        for ep in range(6):
            ep_rng = np.random.default_rng(55000 + seed_idx * 100 + ep)
            U_te = ep_rng.uniform(-0.9, 0.9, size=(32, 2))
            # Unseen initial state shift!
            w_init = w0 + 0.002 * live_grad_at(w0, ep_rng.uniform(-0.8, 0.8, size=2))

            w_t, m_t = w_init.clone(), torch.zeros_like(w0)
            w_nl, m_nl = w_init.clone(), torch.zeros_like(w0)
            w_ln, m_ln = w_init.clone(), torch.zeros_like(w0)
            w_nh = w_init.clone()

            # Track unseen-probe readout trajectory & weight displacement trajectory!
            ep_t_o, ep_nl_o, ep_ln_o, ep_nh_o, ep_p_o = [], [], [], [], []
            set_flat_params(m, w_init)
            o_init = get_4depth_obs(m, probe_new)[3, :] - f0_new

            for t in range(32):
                # 1. Real hidden branch (recomputes live grad at w_t!)
                gt = live_grad_at(w_t, U_te[t])
                m_t = TRUE_BETA * m_t + (1.0 - TRUE_BETA) * true_credit(U_te[t]) * gt
                w_t = w_t + TRUE_LR * m_t

                # 2. Predicted Nonlinear + Momentum branch (recomputes live grad at w_nl!)
                gnl = live_grad_at(w_nl, U_te[t])
                m_nl = best_beta * m_nl + s_hat_nl(U_te[t]) * gnl
                w_nl = w_nl + m_nl

                # 3. Linear-Credit + Momentum baseline (recomputes live grad at w_ln!)
                gln = live_grad_at(w_ln, U_te[t])
                m_ln = best_beta * m_ln + s_hat_lin(U_te[t]) * gln
                w_ln = w_ln + m_ln

                # 4. No-History Nonlinear baseline (beta=0, recomputes live grad at w_nh!)
                gnh = live_grad_at(w_nh, U_te[t])
                w_nh = w_nh + s_hat_nl(U_te[t]) * gnh

                if (t + 1) in horizons:
                    set_flat_params(m, w_t);  ep_t_o.append(get_4depth_obs(m, probe_new)[3, :] - f0_new)
                    set_flat_params(m, w_nl); ep_nl_o.append(get_4depth_obs(m, probe_new)[3, :] - f0_new)
                    set_flat_params(m, w_ln); ep_ln_o.append(get_4depth_obs(m, probe_new)[3, :] - f0_new)
                    set_flat_params(m, w_nh); ep_nh_o.append(get_4depth_obs(m, probe_new)[3, :] - f0_new)
                    ep_p_o.append(o_init.copy())

                # At evolved t=16 state, test unseen-input 4-corner interaction prediction!
                if t == 15 and ep == 0:
                    hc = 0.6
                    def step_diff(w_b, fn_c, scale_c):
                        return (fn_c([hc, hc])*live_grad_at(w_b, [hc, hc]) - fn_c([hc, -hc])*live_grad_at(w_b, [hc, -hc])
                                - fn_c([-hc, hc])*live_grad_at(w_b, [-hc, hc]) + fn_c([-hc, -hc])*live_grad_at(w_b, [-hc, -hc])) * scale_c
                    i_true_16 = step_diff(w_t, true_credit, TRUE_LR * (1.0 - TRUE_BETA))
                    i_pred_16 = step_diff(w_nl, s_hat_nl, 1.0)
                    inter_cos_t16.append(float(torch.dot(i_true_16, i_pred_16) / (i_true_16.norm() * i_pred_16.norm() + 1e-12)))

            true_obs_all.append(np.stack(ep_t_o))  # [5, 8]
            nl_obs_all.append(np.stack(ep_nl_o))
            lin_obs_all.append(np.stack(ep_ln_o))
            nh_obs_all.append(np.stack(ep_nh_o))
            per_obs_all.append(np.stack(ep_p_o))

        true_obs_all = np.stack(true_obs_all)  # [6, 5, 8]
        nl_obs_all = np.stack(nl_obs_all)
        lin_obs_all = np.stack(lin_obs_all)
        nh_obs_all = np.stack(nh_obs_all)
        per_obs_all = np.stack(per_obs_all)

        rec = {"beta_hat": best_beta, "evolved_t16_interaction_cos": float(np.mean(inter_cos_t16)),
               "free_dyn_nl": {}, "linear_base": {}, "no_hist_base": {}, "persistence": {}}
        for hi, h in enumerate(horizons):
            rec["free_dyn_nl"][str(h)] = r2_mat(true_obs_all[:, hi, :], nl_obs_all[:, hi, :])
            rec["linear_base"][str(h)] = r2_mat(true_obs_all[:, hi, :], lin_obs_all[:, hi, :])
            rec["no_hist_base"][str(h)] = r2_mat(true_obs_all[:, hi, :], nh_obs_all[:, hi, :])
            rec["persistence"][str(h)] = r2_mat(true_obs_all[:, hi, :], per_obs_all[:, hi, :])
        (dev_res if seed_idx < 6 else conf_res).append(rec)
        print(f"  [R4 Seed {seed_idx+1:2d}/12] beta_hat={best_beta:.2f} (true 0.70) | t=16: FreeNL={rec['free_dyn_nl']['16']:+.4f} Lin={rec['linear_base']['16']:+.4f} NoHist={rec['no_hist_base']['16']:+.4f} | t=32: FreeNL={rec['free_dyn_nl']['32']:+.4f} | t16_InterCos={rec['evolved_t16_interaction_cos']:+.4f} ({time.time()-t0:.1f}s)", flush=True)

    def agg_t(lst):
        out = {"beta_hat": [float(np.mean([x["beta_hat"] for x in lst])), float(T_CRIT_DF5 * np.std([x["beta_hat"] for x in lst], ddof=1) / np.sqrt(len(lst)))],
               "evolved_t16_interaction_cos": [float(np.mean([x["evolved_t16_interaction_cos"] for x in lst])), float(T_CRIT_DF5 * np.std([x["evolved_t16_interaction_cos"] for x in lst], ddof=1) / np.sqrt(len(lst)))]}
        for m_k in ("free_dyn_nl", "linear_base", "no_hist_base", "persistence"):
            out[m_k] = {}
            for h in [str(x) for x in horizons]:
                v = np.array([x[m_k][h] for x in lst])
                out[m_k][h] = [float(np.mean(v)), float(T_CRIT_DF5 * np.std(v, ddof=1) / np.sqrt(len(v)))]
        return out

    summary = {"dev_6seeds_t95": agg_t(dev_res), "confirm_6seeds_t95": agg_t(conf_res)}
    os.makedirs("/home/ma-user/dyn_r1_r4/results", exist_ok=True)
    with open("/home/ma-user/dyn_r1_r4/results/r4_free_dynamics_small.json", "w") as f:
        json.dump({"experiment": "R4_true_free_coupled_weight_optimizer_dynamics_12seeds", "elapsed_sec": time.time() - t0, "summary": summary}, f, indent=2)
    print(f"\nSaved r4_free_dynamics_small.json in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

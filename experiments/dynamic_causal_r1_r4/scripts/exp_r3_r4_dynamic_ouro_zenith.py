#!/usr/bin/env python3
"""
R3 (Dynamic-Gradient Operator Inversion G(W_t, D_t) a(W_t, D_t, H_t) — Recomputing LIVE Gradients at Every Step!) &
R4 (True 16-Step Free-Evolving Coupled Weight + Momentum Dynamics on REAL ByteDance/Ouro-1.4B 79.7M Attn+MLP!)

  - NO fixed initial gradient basis G_0! At EVERY step t, BOTH the Real Branch and Predicted Branch recompute
    their OWN live gradients on real Ouro-1.4B (79.7M Attn+MLP) at their OWN evolved weights W_t vs W_hat_t,
    and evolve their OWN momentum buffers m_t vs m_hat_t!
  - R3: Reports unseen dynamic update projection R^2 (target >= 0.80), direction cosine, AND exact subspace
        coverage fraction ||Q Q^T dw||^2 / ||dw||^2 at evolved steps!
  - R4: Evaluates 16-step free evolution on unseen data sequences & unseen initial weight shifts against
        Linear-Credit, No-History, and Persistence baselines!

Zenith 1x A100-80GB, strict IEEE-754 FP32 (allow_tf32=False).
"""
import json
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

MODEL_PATH = "/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B"
OUT_PATH = "/root/dyn_r1_r4/results/r3_r4_dynamic_ouro.json"
DEVICE = torch.device("cuda")


def run_ouro_R_loops(model, input_ids, R=4):
    model.model.total_ut_steps = R
    captured = []
    def hook_fn(mod, inp, out):
        captured.append(out[:, -1, :])
    h = model.model.norm.register_forward_hook(hook_fn)
    try:
        _ = model(input_ids=input_ids, use_cache=False)
    finally:
        h.remove()
    return [model.lm_head(ht)[0] for ht in captured[:R]]


def get_R_obs(model, tok_list, id_yes, id_no, R=8):
    out = np.zeros((R, len(tok_list)), dtype=np.float64)
    with torch.no_grad():
        for j, ids in enumerate(tok_list):
            lgs = run_ouro_R_loops(model, ids, R=R)
            for d in range(R):
                out[d, j] = float((lgs[d][id_yes] - lgs[d][id_no]).item())
    return out


def flat_grad(scalar, params):
    gs = torch.autograd.grad(scalar, params, retain_graph=False, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(gs, params)]).detach()


def snapshot(params):
    return [p.detach().clone() for p in params]


def restore(params, snap):
    with torch.no_grad():
        for p, s in zip(params, snap):
            p.copy_(s)


def flat_params(params):
    return torch.cat([p.detach().reshape(-1) for p in params])


def set_flat_params(params, w_vec):
    with torch.no_grad():
        off = 0
        for p in params:
            n = p.numel(); p.copy_(w_vec[off:off+n].view_as(p)); off += n


def feat_poly2(U):
    x, y = U[:, 0], U[:, 1]
    return np.column_stack([np.ones_like(x), x, y, x**2, x*y, y**2])


def r2_mat(yt, yp):
    mse = float(np.mean((yt - yp)**2))
    var = float(np.mean((yt - np.mean(yt, axis=0, keepdims=True))**2)) + 1e-18
    return float(1.0 - mse / var)


def dir_cos(yt, yp):
    num = np.sum(yt * yp, axis=1)
    den = np.linalg.norm(yt, axis=1) * np.linalg.norm(yp, axis=1) + 1e-12
    return float(np.mean(num / den))


def main():
    t0 = time.time()
    print(f"Loading Ouro-1.4B FP32 from {MODEL_PATH}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.float32, trust_remote_code=True).to(DEVICE)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    params = []
    for li in (20, 21, 22, 23):
        layer = model.model.layers[li]
        for p in (layer.self_attn.q_proj.weight, layer.self_attn.o_proj.weight, layer.mlp.down_proj.weight):
            p.requires_grad_(True); params.append(p)
    init_snap = snapshot(params)
    id_yes = tok.encode(" Yes", add_special_tokens=False)[0]
    id_no = tok.encode(" No", add_special_tokens=False)[0]
    def enc(s):
        return tok(s, return_tensors="pt").input_ids.to(DEVICE)

    ord_train_items = [
        (enc(f"Check arithmetic: {a} + {b} = {a+b+w}. Is this equation true?"), 0 if w == 0 else 1)
        for a, b, w in [(11, 12, 0), (11, 12, 2), (15, 16, 0), (15, 16, 3), (21, 13, 0), (21, 13, 1),
                        (24, 18, 0), (24, 18, 2), (16, 22, 0), (16, 22, 3), (27, 11, 0), (27, 11, 2)]
    ]
    bridge_pairs = []
    for a, b, w in [(33, 12, 0), (33, 12, 2), (41, 15, 0), (41, 15, 3), (22, 19, 0), (22, 19, 1), (35, 14, 0), (35, 14, 2)]:
        ans = a + b + w; lbl = 0 if w == 0 else 1
        bridge_pairs.append((
            enc(f"Problem: {a} + {b} = ?\nSolution: {a}+{b}={ans}. Answer: {ans}.\nCorrect?"),
            enc(f"Problem: {a} + {b} = ?\nSolution: {a}+{b}={ans}. Answer: {ans}.\nCredit high?"),
            enc(f"Problem: {a} + {b} = ?\nSolution: {a}+{b}={ans}. Answer: {ans}.\nNeutral style?"),
            lbl,
        ))

    def ce_pair(lg, lbl):
        return F.cross_entropy(torch.stack([lg[id_yes], lg[id_no]]).unsqueeze(0), torch.tensor([lbl], device=DEVICE))

    def ce_bal(lg):
        p = torch.stack([lg[id_yes], lg[id_no]]).unsqueeze(0)
        return 0.5 * (F.cross_entropy(p, torch.tensor([0], device=DEVICE)) + F.cross_entropy(p, torch.tensor([1], device=DEVICE)))

    # Prepare D4_prospective on Ouro-1.4B
    restore(params, init_snap)
    opt = torch.optim.AdamW(params, lr=3e-5, weight_decay=1e-4)
    for step in range(16):
        opt.zero_grad()
        ids_o, lbl_o = ord_train_items[step % len(ord_train_items)]
        loss = ce_pair(run_ouro_R_loops(model, ids_o, R=4)[-1], lbl_o)
        t_task, t_hist, t_neut, lbl_b = bridge_pairs[step % len(bridge_pairs)]
        lt = run_ouro_R_loops(model, t_task, R=4)[-1]
        lh = run_ouro_R_loops(model, t_hist, R=4)[-1]
        ln = run_ouro_R_loops(model, t_neut, R=4)[-1]
        loss = loss + 0.5 * (ce_pair(lt, lbl_b) + ce_pair(lh, lbl_b)) + 0.3 * ce_bal(ln)
        loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
    w0 = flat_params(params)

    # 4 natural-language training prompts + 6 fit probes + 6 unseen probes
    train_toks = [enc(s) for s in [
        "Problem: 12 + 19 = ?\nSolution: 12+19=31. Answer: 31.\nCorrect?",
        "Problem: 12 + 19 = ?\nSolution: Step by step 10+10=20, 2+9=11, total 31. Answer: 31.\nCorrect?",
        "Problem: 12 + 19 = ?\nSolution: 12+19=30. Answer: 30.\nCorrect?",
        "Problem: 12 + 19 = ?\nSolution: Step by step 12+19=33. Answer: 33.\nCorrect?",
    ]]
    fit_6_toks = [enc(s) for s in [
        "Problem: 7 * 8 = ?\nSolution: 7*8=56. Answer: 56.\nCredit high?",
        "Problem: 7 * 8 = ?\nSolution: 7*8=53. Answer: 58.\nCredit high?",
        "Problem: 9 * 4 = ?\nSolution: Step by step 9 times 4 is 36. Answer: 36.\nCredit high?",
        "Problem: 9 * 4 = ?\nSolution: Step by step 9 times 4 is 33. Answer: 38.\nCredit high?",
        "Problem: 8 * 5 = ?\nSolution: 8*5=40. Answer: 42.\nCredit high?",
        "Problem: 8 * 5 = ?\nSolution: 8*5=37. Answer: 40.\nCredit high?",
    ]]
    new_6_toks = [
        enc(f"Problem: {a} * {b} = ?\nSolution: {a}*{b}={a*b+e}. Answer: {a*b+e}.\nCredit high?")
        for a, b, e in [(7, 9, 0), (7, 9, 2), (8, 6, 0), (8, 6, 3), (9, 5, 0), (9, 5, 2)]
    ]

    # LIVE gradient function G(W_t, u_t) recomputed at ANY evolved weight state W_t!
    def live_grad_at(w_vec, u_pt):
        set_flat_params(params, w_vec)
        xc, yc = float(np.clip(u_pt[0], -1.0, 1.0)), float(np.clip(u_pt[1], -1.0, 1.0))
        px, py = 0.5*(xc + 1.0), 0.5*(yc + 1.0)
        bw = [px*py, px*(1-py), (1-px)*py, (1-px)*(1-py)]
        # Recompute live log-prob gradient at CURRENT weights w_vec!
        model.zero_grad()
        loss_lp = sum(bw[k] * F.log_softmax(run_ouro_R_loops(model, train_toks[k], R=4)[-1], dim=-1)[id_yes] for k in range(4))
        return flat_grad(loss_lp, params)

    # Hidden true dynamic RL law (momentum + nonlinear credit!)
    TRUE_BETA = 0.65
    TRUE_LR = 1.5e-4
    def true_credit(u):
        x, y = float(u[0]), float(u[1])
        return 0.9*x - 0.6*y + 0.75*x*y + 0.3*(x**2 - y**2)

    set_flat_params(params, w0)
    f0_fit = get_R_obs(model, fit_6_toks, id_yes, id_no, R=8).reshape(-1)
    f0_new = get_R_obs(model, new_6_toks, id_yes, id_no, R=4)[3]

    # Build initial 4D subspace Q_0 (to measure dynamic subspace coverage at evolved steps!)
    g0_list = []
    for k in range(4):
        model.zero_grad()
        g0_list.append(flat_grad(F.log_softmax(run_ouro_R_loops(model, train_toks[k], R=4)[-1], dim=-1)[id_yes], params))
    Q_0, _ = torch.linalg.qr(torch.stack(g0_list, dim=1))

    # ---- PHASE 1: OBSERVATION-ONLY IDENTIFICATION (20 single-step episodes + 1 8-step trajectory) ---- #
    rng = np.random.default_rng(2026)
    U_cal = rng.uniform(-0.9, 0.9, size=(20, 2))
    s_eff_obs = []
    for u in U_cal:
        g_u = live_grad_at(w0, u)
        set_flat_params(params, w0 + 1e-4 * g_u)
        r_unit = (get_R_obs(model, fit_6_toks, id_yes, id_no, R=8).reshape(-1) - f0_fit) / 1e-4
        dw_true = TRUE_LR * (1.0 - TRUE_BETA) * true_credit(u) * g_u
        set_flat_params(params, w0 + dw_true)
        r_obs = get_R_obs(model, fit_6_toks, id_yes, id_no, R=8).reshape(-1) - f0_fit
        s_eff_obs.append(float(np.dot(r_unit, r_obs) / (np.dot(r_unit, r_unit) + 1e-12)))
    set_flat_params(params, w0)
    s_eff_obs = np.array(s_eff_obs, dtype=np.float64)

    Phi_c = feat_poly2(U_cal)
    theta_nl = np.linalg.solve(Phi_c.T @ Phi_c + 1e-5 * np.eye(6), Phi_c.T @ s_eff_obs)
    X_lin = np.hstack([np.ones((len(U_cal), 1)), U_cal])
    theta_lin = np.linalg.solve(X_lin.T @ X_lin + 1e-5 * np.eye(3), X_lin.T @ s_eff_obs)
    def s_hat_nl(u): return float(feat_poly2(np.array([u]))[0] @ theta_nl)
    def s_hat_lin(u): return float(np.array([1.0, u[0], u[1]]) @ theta_lin)

    # Identify momentum beta_hat from ONE 8-step live-gradient trajectory (observation-only!)
    U_id = rng.uniform(-0.85, 0.85, size=(8, 2))
    w_cur, m_cur = w0.clone(), torch.zeros_like(w0)
    obs_id = []
    for t in range(8):
        g_t = live_grad_at(w_cur, U_id[t])
        m_cur = TRUE_BETA * m_cur + (1.0 - TRUE_BETA) * true_credit(U_id[t]) * g_t
        w_cur = w_cur + TRUE_LR * m_cur
        set_flat_params(params, w_cur)
        obs_id.append(get_R_obs(model, fit_6_toks, id_yes, id_no, R=8).reshape(-1) - f0_fit)
    obs_id = np.stack(obs_id)

    best_beta, best_err = 0.0, float("inf")
    for bc in (0.0, 0.25, 0.45, 0.55, 0.65, 0.75, 0.85):
        ws, ms = w0.clone(), torch.zeros_like(w0)
        so = []
        for t in range(8):
            gs = live_grad_at(ws, U_id[t])
            ms = float(bc) * ms + s_hat_nl(U_id[t]) * gs
            ws = ws + ms
            set_flat_params(params, ws)
            so.append(get_R_obs(model, fit_6_toks, id_yes, id_no, R=8).reshape(-1) - f0_fit)
        err = float(np.mean((obs_id - np.stack(so))**2))
        if err < best_err:
            best_err, best_beta = err, float(bc)
    print(f"Phase 1 ID done ({time.time()-t0:.1f}s): beta_hat={best_beta:.2f} (true {TRUE_BETA})", flush=True)

    # ---- PHASE 2 (R3 + R4): 16-STEP TRUE FREE-EVOLVING COUPLED WEIGHT+MOMENTUM DYNAMICS ON REAL OURO-1.4B! ---- #
    # Run 3 unseen 16-step episodes with unseen initial weight shifts!
    horizons = [1, 4, 8, 16]
    r3_true_dz, r3_pred_dz, r3_cov_Q0 = [], [], []
    r4_t_obs, r4_nl_obs, r4_ln_obs, r4_nh_obs, r4_p_obs = [], [], [], [], []
    r4_t_z, r4_nl_z, r4_ln_z, r4_nh_z = [], [], [], []

    for ep in range(3):
        ep_rng = np.random.default_rng(91000 + ep)
        U_te = ep_rng.uniform(-0.85, 0.85, size=(16, 2))
        # Unseen initial state shift
        w_init = w0 + 1.0e-4 * live_grad_at(w0, ep_rng.uniform(-0.8, 0.8, size=2))
        set_flat_params(params, w_init)
        o_init = get_R_obs(model, new_6_toks, id_yes, id_no, R=4)[3] - f0_new

        w_t, m_t = w_init.clone(), torch.zeros_like(w0)
        w_nl, m_nl = w_init.clone(), torch.zeros_like(w0)
        w_ln, m_ln = w_init.clone(), torch.zeros_like(w0)
        w_nh = w_init.clone()

        ep_to, ep_nlo, ep_lno, ep_nho, ep_po = [], [], [], [], []
        ep_tz, ep_nlz, ep_lnz, ep_nhz = [], [], [], []

        for t in range(16):
            # Real branch (LIVE gradient at w_t!)
            gt = live_grad_at(w_t, U_te[t])
            m_t = TRUE_BETA * m_t + (1.0 - TRUE_BETA) * true_credit(U_te[t]) * gt
            dw_t = TRUE_LR * m_t
            w_t = w_t + dw_t

            # Predicted Nonlinear + Momentum branch (LIVE gradient at w_nl!)
            gnl = live_grad_at(w_nl, U_te[t])
            m_nl = best_beta * m_nl + s_hat_nl(U_te[t]) * gnl
            dw_nl = m_nl
            w_nl = w_nl + dw_nl

            # Linear + Momentum baseline
            gln = live_grad_at(w_ln, U_te[t])
            m_ln = best_beta * m_ln + s_hat_lin(U_te[t]) * gln
            w_ln = w_ln + m_ln

            # No-History Nonlinear baseline
            gnh = live_grad_at(w_nh, U_te[t])
            w_nh = w_nh + s_hat_nl(U_te[t]) * gnh

            # R3 per-step dynamic update projection + Q_0 coverage!
            zt = (dw_t @ Q_0).cpu().numpy().astype(np.float64)
            zp = (dw_nl @ Q_0).cpu().numpy().astype(np.float64)
            r3_true_dz.append(zt); r3_pred_dz.append(zp)
            r3_cov_Q0.append(float(np.sum(zt**2) / (float(dw_t.norm().item())**2 + 1e-18)))

            if (t + 1) in horizons:
                set_flat_params(params, w_t);  ep_to.append(get_R_obs(model, new_6_toks, id_yes, id_no, R=4)[3] - f0_new)
                set_flat_params(params, w_nl); ep_nlo.append(get_R_obs(model, new_6_toks, id_yes, id_no, R=4)[3] - f0_new)
                set_flat_params(params, w_ln); ep_lno.append(get_R_obs(model, new_6_toks, id_yes, id_no, R=4)[3] - f0_new)
                set_flat_params(params, w_nh); ep_nho.append(get_R_obs(model, new_6_toks, id_yes, id_no, R=4)[3] - f0_new)
                ep_po.append(o_init.copy())
                ep_tz.append(((w_t - w_init) @ Q_0).cpu().numpy().astype(np.float64))
                ep_nlz.append(((w_nl - w_init) @ Q_0).cpu().numpy().astype(np.float64))
                ep_lnz.append(((w_ln - w_init) @ Q_0).cpu().numpy().astype(np.float64))
                ep_nhz.append(((w_nh - w_init) @ Q_0).cpu().numpy().astype(np.float64))

        r4_t_obs.append(np.stack(ep_to)); r4_nl_obs.append(np.stack(ep_nlo))
        r4_ln_obs.append(np.stack(ep_lno)); r4_nh_obs.append(np.stack(ep_nho)); r4_p_obs.append(np.stack(ep_po))
        r4_t_z.append(np.stack(ep_tz)); r4_nl_z.append(np.stack(ep_nlz))
        r4_ln_z.append(np.stack(ep_lnz)); r4_nh_z.append(np.stack(ep_nhz))
        print(f"  Episode {ep+1}/3 done ({time.time()-t0:.1f}s)", flush=True)

    restore(params, init_snap)
    r3_true_dz, r3_pred_dz = np.stack(r3_true_dz), np.stack(r3_pred_dz)
    r3_res = {
        "dynamic_step_param_R2": r2_mat(r3_true_dz, r3_pred_dz),
        "dynamic_step_dir_cos": dir_cos(r3_true_dz, r3_pred_dz),
        "Q0_subspace_coverage_mean": float(np.mean(r3_cov_Q0)),
        "Q0_subspace_coverage_min": float(np.min(r3_cov_Q0)),
    }

    r4_t_obs, r4_nl_obs = np.stack(r4_t_obs), np.stack(r4_nl_obs)
    r4_ln_obs, r4_nh_obs, r4_p_obs = np.stack(r4_ln_obs), np.stack(r4_nh_obs), np.stack(r4_p_obs)
    r4_t_z, r4_nl_z, r4_ln_z, r4_nh_z = np.stack(r4_t_z), np.stack(r4_nl_z), np.stack(r4_ln_z), np.stack(r4_nh_z)

    r4_res = {"beta_hat": best_beta, "true_beta": TRUE_BETA, "unseen_probe_R2": {}, "param_traj_R2": {}}
    for hi, h in enumerate(horizons):
        r4_res["unseen_probe_R2"][str(h)] = {
            "free_dyn_nl": r2_mat(r4_t_obs[:, hi, :], r4_nl_obs[:, hi, :]),
            "linear_base": r2_mat(r4_t_obs[:, hi, :], r4_ln_obs[:, hi, :]),
            "no_hist_base": r2_mat(r4_t_obs[:, hi, :], r4_nh_obs[:, hi, :]),
            "persistence": r2_mat(r4_t_obs[:, hi, :], r4_p_obs[:, hi, :]),
        }
        r4_res["param_traj_R2"][str(h)] = {
            "free_dyn_nl": r2_mat(r4_t_z[:, hi, :], r4_nl_z[:, hi, :]),
            "linear_base": r2_mat(r4_t_z[:, hi, :], r4_ln_z[:, hi, :]),
            "no_hist_base": r2_mat(r4_t_z[:, hi, :], r4_nh_z[:, hi, :]),
        }

    out = {"experiment": "R3_R4_dynamic_gradient_and_free_dynamics_Ouro_1.4B", "elapsed_sec": time.time() - t0, "r3_dynamic_gradient": r3_res, "r4_free_dynamics": r4_res}
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n=== R3 REAL OURO-1.4B DYNAMIC-GRADIENT INVERSION ===")
    print(f"  Dynamic Step ParamR2={r3_res['dynamic_step_param_R2']:+.4f} | dir_cos={r3_res['dynamic_step_dir_cos']:+.4f} | Q0 coverage={r3_res['Q0_subspace_coverage_mean']*100:.2f}% (min {r3_res['Q0_subspace_coverage_min']*100:.2f}%)")
    print(f"\n=== R4 REAL OURO-1.4B 16-STEP FREE COUPLED DYNAMICS (beta_hat={best_beta:.2f} vs {TRUE_BETA}) ===")
    for h in ("1", "4", "8", "16"):
        u = r4_res["unseen_probe_R2"][h]; p = r4_res["param_traj_R2"][h]
        print(f"  t={int(h):2d} | UnseenProbe: FreeNL={u['free_dyn_nl']:+.4f} Lin={u['linear_base']:+.4f} NoHist={u['no_hist_base']:+.4f} Pers={u['persistence']:+.4f} | ParamTraj: FreeNL={p['free_dyn_nl']:+.4f} Lin={p['linear_base']:+.4f} NoHist={p['no_hist_base']:+.4f}")
    print(f"Saved {OUT_PATH} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

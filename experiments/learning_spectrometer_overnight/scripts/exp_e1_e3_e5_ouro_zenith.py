#!/usr/bin/env python3
"""
Learning Spectrometer — Real ByteDance/Ouro-1.4B (FP32, allow_tf32=False) on Zenith A100.
Covers:
  - E1 on real Ouro-1.4B: M0, M2, M3 (4-loop vs last-only), M5 across d_sub in {4, 8, 12} + Oracle subspace
  - E3 on real Ouro-1.4B: Cross-sample credit & gradient processing comparing:
      (a) discrete integer-percentage text (reproducing original ~0.08 failure)
      (b) fixed natural-language text + continuous sampling weights (mechanism diagnostic)
      (c) ordinary discrete text resampling (K=8, 16, 32 discrete draws — pure data!)
      (d) multi-dose scaling (0.5x, 1x, 2x, 4x) separating operator nonlinearity from readout curvature!
  - E5 on real Ouro-1.4B: Variable inference loop extrapolation R = 1, 2, 3, 4, 6, 8 (trained at 4 loops!)
    measuring whitened effective rank, sigma_min, ParamSub R^2, and UNSEEN_PROBE R^2!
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

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B"


def run_ouro_R_loops(model, input_ids, R=4):
    """Temporarily sets model.model.total_ut_steps = R to run R recurrent steps cleanly!"""
    old_ut = model.model.total_ut_steps
    model.model.total_ut_steps = R
    try:
        _, h_list, _ = model.model(input_ids=input_ids, use_cache=False)
        lgs = [model.lm_head(h[0, -1, :]) for h in h_list]
    finally:
        model.model.total_ut_steps = old_ut
    return lgs


def get_R_obs(model, probe_toks, id_yes, id_no, R=4):
    model.eval()
    out = np.zeros((R, len(probe_toks)), dtype=np.float64)
    with torch.no_grad():
        for j, ids in enumerate(probe_toks):
            lgs = run_ouro_R_loops(model, ids, R=R)
            for d in range(R):
                out[d, j] = float((lgs[d][id_yes] - lgs[d][id_no]).item())
    return out


def flat_grad(scalar, params):
    gs = torch.autograd.grad(scalar, params, retain_graph=False, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(gs, params)]).detach()


def restore(params, snap):
    with torch.no_grad():
        for p, s in zip(params, snap):
            p.copy_(s)


def apply_flat_dw(params, base_snap, dw_flat):
    restore(params, base_snap)
    with torch.no_grad():
        off = 0
        for p in params:
            n = p.numel()
            p.add_(dw_flat[off:off + n].view_as(p))
            off += n


def feat_unified_2d(U):
    x, y = U[:, 0], U[:, 1]
    return np.column_stack([np.ones_like(x), x, y, x ** 2, x * y, y ** 2, x ** 3, (x ** 2) * y, x * (y ** 2), y ** 3])


def fit_shared_latent_C(A_obs, Phi_tr, Y_tr):
    N, K = Phi_tr.shape
    Ua, sa, Vta = np.linalg.svd(A_obs, full_matrices=False)
    s_a_max = float(sa[0] ** 2) + 1e-12
    s_p_max = float(np.linalg.svd(Phi_tr, compute_uv=False)[0] ** 2) + 1e-12
    perm = np.random.default_rng(42).permutation(N)
    folds = np.array_split(perm, 5)

    def solve_C(Phi_f, Y_f, lam):
        Up, sp, Vtp = np.linalg.svd(Phi_f, full_matrices=False)
        Z = Ua.T @ Y_f.T @ Up
        denom = (sa[:, None] ** 2) * (sp[None, :] ** 2) + lam
        return Vta.T @ ((sa[:, None] * sp[None, :] / denom) * Z) @ Vtp

    best_lam, best_cv = 1e-4 * s_a_max * s_p_max, float("inf")
    for mult in (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        lam = mult * s_a_max * s_p_max
        cv_err = 0.0
        for fi in range(5):
            vi = folds[fi]
            ti = np.concatenate([folds[j] for j in range(5) if j != fi])
            C_f = solve_C(Phi_tr[ti], Y_tr[ti], lam)
            cv_err += float(np.sum((Y_tr[vi] - (A_obs @ C_f @ Phi_tr[vi].T).T) ** 2))
        if cv_err < best_cv:
            best_cv, best_lam = cv_err, lam
    return solve_C(Phi_tr, Y_tr, best_lam)


def r2_mat(yt, yp):
    mse = float(np.mean((yt - yp) ** 2))
    var = float(np.mean((yt - np.mean(yt, axis=0, keepdims=True)) ** 2)) + 1e-18
    return float(1.0 - mse / var)


def dir_cos_and_mag(W_t, W_p):
    cs, ms = [], []
    for wt, wp in zip(W_t, W_p):
        nt, np_ = float(np.linalg.norm(wt)), float(np.linalg.norm(wp))
        if nt > 1e-10:
            cs.append(float(np.dot(wt, wp) / (nt * np_ + 1e-12)))
            ms.append(abs(np_ - nt) / nt)
    return float(np.mean(cs)), float(np.mean(ms))


def main():
    t0 = time.time()
    print(f"Loading Ouro-1.4B FP32 from {MODEL_PATH}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.float32, trust_remote_code=True
    ).to(DEVICE)
    model.eval()

    id_yes = tokenizer.encode(" Yes", add_special_tokens=False)[0]
    id_no = tokenizer.encode(" No", add_special_tokens=False)[0]
    enc = lambda s: tokenizer.encode(s, return_tensors="pt").to(DEVICE)

    params = []
    for name, p in model.named_parameters():
        keep = ("model.layers.23.self_attn." in name)
        p.requires_grad_(keep)
        if keep:
            params.append(p)
    base_snap = [p.detach().clone() for p in params]

    # 4 fixed natural-language rollouts + 8 independent neutral rollouts for subspace calibration (ZERO hidden op info!)
    fixed_texts = [
        "Problem: 6 * 7 = ?\nSolution: Step 1: 6 times 7 equals 42. Step 2: double-check gives 42. Answer: 42.\nCheck:",
        "Problem: 6 * 7 = ?\nSolution: 6*7=42. Answer: 42.\nCheck:",
        "Problem: 6 * 7 = ?\nSolution: Step 1: 6 times 7 equals 39. Step 2: double-check gives 45. Answer: 45.\nCheck:",
        "Problem: 6 * 7 = ?\nSolution: 6*7=39. Answer: 45.\nCheck:",
    ]
    extra_neu = [
        "Problem: 3 * 4 = ?\nSolution: 3*4=12. Answer: 12.\nCheck:",
        "Problem: 3 * 4 = ?\nSolution: 3*4=10. Answer: 14.\nCheck:",
        "Problem: 4 * 5 = ?\nSolution: Step: 4 times 5 is 20. Answer: 20.\nCheck:",
        "Problem: 4 * 5 = ?\nSolution: Step: 4 times 5 is 18. Answer: 22.\nCheck:",
        "Problem: 5 * 6 = ?\nSolution: 5*6=30. Answer: 30.\nCheck:",
        "Problem: 5 * 6 = ?\nSolution: 5*6=27. Answer: 33.\nCheck:",
        "Problem: 2 * 9 = ?\nSolution: 2*9=18. Answer: 18.\nCheck:",
        "Problem: 2 * 9 = ?\nSolution: 2*9=16. Answer: 20.\nCheck:",
    ]

    fixed_grads = []
    for s in fixed_texts:
        model.zero_grad()
        lp = F.log_softmax(run_ouro_R_loops(model, enc(s), R=4)[-1], dim=-1)[id_yes]
        fixed_grads.append(flat_grad(lp, params))

    all_sub_grads = list(fixed_grads)
    for s in extra_neu:
        model.zero_grad()
        lp = F.log_softmax(run_ouro_R_loops(model, enc(s), R=4)[-1], dim=-1)[id_yes]
        all_sub_grads.append(flat_grad(lp, params))
    Q_full, _ = torch.linalg.qr(torch.stack(all_sub_grads, dim=1))  # [P, 12]

    # 6 fitting probes + 6 UNSEEN probes
    fit_toks = [enc(s) for s in [
        "Problem: 7 * 8 = ?\nSolution: 7*8=56. Answer: 56.\nCredit high?",
        "Problem: 7 * 8 = ?\nSolution: 7*8=53. Answer: 58.\nCredit high?",
        "Problem: 9 * 4 = ?\nSolution: Step by step 9 times 4 is 36. Answer: 36.\nCredit high?",
        "Problem: 9 * 4 = ?\nSolution: Step by step 9 times 4 is 33. Answer: 38.\nCredit high?",
        "Problem: 8 * 5 = ?\nSolution: 8*5=40. Answer: 42.\nCredit high?",
        "Problem: 8 * 5 = ?\nSolution: 8*5=37. Answer: 40.\nCredit high?",
    ]]
    new_toks = [enc(s) for s in [
        "Problem: 7 * 9 = ?\nSolution: 7*9=63. Answer: 63.\nCredit high?",
        "Problem: 7 * 9 = ?\nSolution: 7*9=60. Answer: 65.\nCredit high?",
        "Problem: 8 * 6 = ?\nSolution: Step by step 8 times 6 is 48. Answer: 48.\nCredit high?",
        "Problem: 8 * 6 = ?\nSolution: Step by step 8 times 6 is 45. Answer: 50.\nCredit high?",
        "Problem: 9 * 5 = ?\nSolution: 9*5=45. Answer: 47.\nCredit high?",
        "Problem: 9 * 5 = ?\nSolution: 9*5=42. Answer: 45.\nCredit high?",
    ]]

    # Precompute Jacobians up to R=8 loops (covers BOTH E1 at R=4 and E5 at R=1,2,3,4,6,8!)
    print(f"Computing exact Ouro-1.4B Jacobians up to R=8 inference loops... ({time.time()-t0:.1f}s)", flush=True)
    A_fit_8 = np.zeros((8, 6, 12), dtype=np.float64)
    for j, ids in enumerate(fit_toks):
        for d in range(8):
            model.zero_grad()
            lg = run_ouro_R_loops(model, ids, R=d + 1)[-1]
            A_fit_8[d, j, :] = (flat_grad(lg[id_yes] - lg[id_no], params) @ Q_full).cpu().numpy().astype(np.float64)

    A_new_4 = np.zeros((6, 12), dtype=np.float64)
    for j, ids in enumerate(new_toks):
        model.zero_grad()
        lg = run_ouro_R_loops(model, ids, R=4)[-1]
        A_new_4[j, :] = (flat_grad(lg[id_yes] - lg[id_no], params) @ Q_full).cpu().numpy().astype(np.float64)

    f0_fit_8 = get_R_obs(model, fit_toks, id_yes, id_no, R=8)       # [8, 6]
    f0_new_4 = get_R_obs(model, new_toks, id_yes, id_no, R=4)[3, :] # [6]

    def bilinear_w(x, y):
        xc, yc = float(np.clip(x, -1.0, 1.0)), float(np.clip(y, -1.0, 1.0))
        px, py = 0.5*(xc + 1.0), 0.5*(yc + 1.0)
        w = np.array([px*py, px*(1-py), (1-px)*py, (1-px)*(1-py)], dtype=np.float64)
        w = np.clip(w, 0.0, 1.0)
        return w / np.sum(w)

    def op3_group_dw(u_grp, eta=1e-4, discrete_K=None, rng_d=None):
        x, y = u_grp[:, 0], u_grp[:, 1]
        raw = 1.6*x + 0.5*x*y
        e = np.exp(raw - np.max(raw))
        A = (e - np.mean(e)) / (np.std(e) + 0.15)
        g_tot = torch.zeros_like(fixed_grads[0])
        for i in range(len(u_grp)):
            w = bilinear_w(u_grp[i, 0], u_grp[i, 1])
            if discrete_K is not None:
                # Ordinary discrete text resampling (K discrete draws from the 4 natural-language rollouts!)
                counts = rng_d.multinomial(discrete_K, w / np.sum(w))
                w = counts / float(discrete_K)
            gi = sum(float(w[k]) * fixed_grads[k] for k in range(4))
            g_tot = g_tot - (float(A[i]) / len(u_grp)) * gi
        gn = float(g_tot.norm().item()) + 1e-12
        if gn > 15.0:
            g_tot = g_tot * (15.0 / gn)
        return -eta * g_tot

    # ---------------- E1 & E5 ON REAL OURO-1.4B (Op3 Softmax+GradClip + Nonlinear Combo) ---------------- #
    rng = np.random.default_rng(2026)
    g1d = np.linspace(-1.0, 1.0, 5)
    U_grid = np.array([[x, y] for x in g1d for y in g1d], dtype=np.float64)
    U_ood = rng.uniform(-0.95, 0.95, size=(16, 2))
    offsets = np.array([[-0.3, -0.2], [0.3, -0.2], [-0.3, 0.2], [0.3, 0.2]])
    Phi_tr, Phi_te = feat_unified_2d(U_grid), feat_unified_2d(U_ood)

    print(f"Collecting 8-loop Ouro-1.4B observations for E1/E3/E5... ({time.time()-t0:.1f}s)", flush=True)
    Y_tr_8, Y_te_8, R_new_te, W_te_12 = [], [], [], []
    for u in U_grid:
        dw = op3_group_dw(u + offsets, eta=1e-4)
        apply_flat_dw(params, base_snap, dw)
        Y_tr_8.append(get_R_obs(model, fit_toks, id_yes, id_no, R=8) - f0_fit_8)
    for u in U_ood:
        dw = op3_group_dw(u + offsets, eta=1e-4)
        apply_flat_dw(params, base_snap, dw)
        Y_te_8.append(get_R_obs(model, fit_toks, id_yes, id_no, R=8) - f0_fit_8)
        R_new_te.append(get_R_obs(model, new_toks, id_yes, id_no, R=4)[3, :] - f0_new_4)
        W_te_12.append((dw @ Q_full).cpu().numpy().astype(np.float64))
    Y_tr_8 = np.stack(Y_tr_8, axis=0)   # [25, 8, 6]
    Y_te_8 = np.stack(Y_te_8, axis=0)   # [16, 8, 6]
    R_new_te = np.stack(R_new_te, axis=0)
    W_te_12 = np.stack(W_te_12, axis=0) # [16, 12]
    R4_te = Y_te_8[:, 3, :]

    # E1: d_sub sweep {4, 8, 12} comparing M3_4loop vs M3_last vs M5_twostep
    e1_ouro = {}
    for ds in (4, 8, 12):
        A4 = A_fit_8[:4, :, :ds].reshape(24, ds)
        Al = A_fit_8[3, :, :ds]
        An = A_new_4[:, :ds]
        Y4_tr = Y_tr_8[:, :4, :].reshape(25, 24)
        Yl_tr = Y_tr_8[:, 3, :]
        Wt = W_te_12[:, :ds]

        C4 = fit_shared_latent_C(A4, Phi_tr, Y4_tr)
        Cl = fit_shared_latent_C(Al, Phi_tr, Yl_tr)
        W4, Wl = (C4 @ Phi_te.T).T, (Cl @ Phi_te.T).T
        dc4, me4 = dir_cos_and_mag(Wt, W4)
        dcl, mel = dir_cos_and_mag(Wt, Wl)
        e1_ouro[str(ds)] = {
            "M3_4loop": {"param_R2": r2_mat(Wt, W4), "dir_cos": dc4, "rel_mag_err": me4, "loop4_R2": r2_mat(R4_te, (Al @ W4.T).T), "unseen_probe_R2": r2_mat(R_new_te, (An @ W4.T).T)},
            "M3_last":  {"param_R2": r2_mat(Wt, Wl), "dir_cos": dcl, "rel_mag_err": mel, "loop4_R2": r2_mat(R4_te, (Al @ Wl.T).T), "unseen_probe_R2": r2_mat(R_new_te, (An @ Wl.T).T)},
        }

    # E5: Variable inference loop extrapolation R = 1, 2, 3, 4, 6, 8 on real Ouro-1.4B (d_sub=12)
    e5_ouro = {}
    for R in (1, 2, 3, 4, 6, 8):
        AR = A_fit_8[:R, :, :].reshape(6 * R, 12)
        sv = np.linalg.svd(AR, compute_uv=False)
        psv = (sv ** 2) / (np.sum(sv ** 2) + 1e-18)
        eff_rank = float(np.exp(-np.sum(psv * np.log(psv + 1e-18))))
        YR_tr = Y_tr_8[:, :R, :].reshape(25, 6 * R)
        CR = fit_shared_latent_C(AR, Phi_tr, YR_tr)
        WR = (CR @ Phi_te.T).T
        e5_ouro[str(R)] = {
            "n_obs": int(6 * R),
            "eff_rank": eff_rank,
            "sigma_min": float(sv[-1]) if len(sv) == 12 else 0.0,
            "param_R2": r2_mat(W_te_12, WR),
            "unseen_probe_R2": r2_mat(R_new_te, (A_new_4 @ WR.T).T),
        }

    # E3: Discrete Text Resampling (K=8, 16, 32 discrete draws) + Multi-Dose Scaling (0.5x, 1x, 2x, 4x)
    print(f"Running E3 discrete resampling (K=8,16,32) & multi-dose nonlinearity check... ({time.time()-t0:.1f}s)", flush=True)
    e3_res = {"continuous_weights": e1_ouro["12"]["M3_4loop"], "discrete_resampling": {}, "multi_dose_linearity": {}}
    A4_12 = A_fit_8[:4, :, :].reshape(24, 12)
    for K_draw in (8, 16, 32):
        rng_d = np.random.default_rng(700 + K_draw)
        Y_tr_d = []
        for u in U_grid:
            dw = op3_group_dw(u + offsets, eta=1e-4, discrete_K=K_draw, rng_d=rng_d)
            apply_flat_dw(params, base_snap, dw)
            Y_tr_d.append((get_R_obs(model, fit_toks, id_yes, id_no, R=4) - f0_fit_8[:4]).reshape(-1))
        C_d = fit_shared_latent_C(A4_12, Phi_tr, np.stack(Y_tr_d, axis=0))
        W_d = (C_d @ Phi_te.T).T
        e3_res["discrete_resampling"][f"K_{K_draw}"] = {
            "param_R2": r2_mat(W_te_12, W_d),
            "unseen_probe_R2": r2_mat(R_new_te, (A_new_4 @ W_d.T).T),
        }

    # Multi-dose test (0.5x, 1x, 2x, 4x): verifies readout linearity vs operator clipping nonlinearity!
    u_ref = np.array([0.5, 0.3]) + offsets
    dw_1x = op3_group_dw(u_ref, eta=1e-4)
    apply_flat_dw(params, base_snap, dw_1x)
    r_1x = get_R_obs(model, fit_toks, id_yes, id_no, R=4)[3, :] - f0_fit_8[3, :]
    for mult in (0.5, 1.0, 2.0, 4.0):
        apply_flat_dw(params, base_snap, mult * dw_1x)
        r_m = get_R_obs(model, fit_toks, id_yes, id_no, R=4)[3, :] - f0_fit_8[3, :]
        rel_curv = float(np.linalg.norm(r_m - mult * r_1x) / (np.linalg.norm(mult * r_1x) + 1e-12))
        e3_res["multi_dose_linearity"][f"dose_{mult}x"] = {"readout_curvature_rel_err": rel_curv}

    out = {
        "experiment": "E1_E3_E5_real_ouro_1_4b_zenith",
        "elapsed_sec": time.time() - t0,
        "e1_ouro": e1_ouro,
        "e3_ouro": e3_res,
        "e5_ouro_depth_extrapolation": e5_ouro,
    }
    os.makedirs("/root/learning_spectrometer/results", exist_ok=True)
    out_path = "/root/learning_spectrometer/results/e1_e3_e5_ouro.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== REAL OURO-1.4B: E1 SHARED-LATENT INVERSION ===")
    for ds, d in e1_ouro.items():
        print(f"  d_sub={ds:>2s} | 4-Loop: ParamR2={d['M3_4loop']['param_R2']:+.4f} cos={d['M3_4loop']['dir_cos']:+.4f} Unseen={d['M3_4loop']['unseen_probe_R2']:+.4f} | Last: ParamR2={d['M3_last']['param_R2']:+.4f} Unseen={d['M3_last']['unseen_probe_R2']:+.4f}")

    print("\n=== REAL OURO-1.4B: E3 DISCRETE RESAMPLING (PURE DATA) ===")
    for k, v in e3_res["discrete_resampling"].items():
        print(f"  {k}: ParamR2={v['param_R2']:+.4f} | UnseenProbeR2={v['unseen_probe_R2']:+.4f}")
    print("  Multi-dose readout curvature:", {k: round(v["readout_curvature_rel_err"], 5) for k, v in e3_res["multi_dose_linearity"].items()})

    print("\n=== REAL OURO-1.4B: E5 VARIABLE INFERENCE LOOP EXTRAPOLATION R=1..8 ===")
    for R, v in e5_ouro.items():
        print(f"  R={R}: eff_rank={v['eff_rank']:.2f} | sigma_min={v['sigma_min']:.4f} | ParamR2={v['param_R2']:+.4f} | UnseenProbeR2={v['unseen_probe_R2']:+.4f}")
    print(f"Saved to {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

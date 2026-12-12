#!/usr/bin/env python3
"""
Revision Experiment 3 (huawei-current GPU1, Ouro-1.4B FP32):
  Part A: Fig. 2d 2x2 Factorial Ablation (Preparation {D0, D4} x Estimator {Direct Output, Calibrated Latent Inversion})
          on BOTH additive_zero_xy (I_U = 0) AND interactive_cubic (I_U != 0).
          Explicitly resolves why D4 direct output ratio (0.006) < latent inverted ratio (0.085) on zero-interaction,
          while showing calibrated latent inversion is STILL essential on non-zero interactive rules!
  Part B: Out-of-subspace perturbation (w_perp != 0) robustness test:
          Inject real unseen-domain orthogonal gradients w_perp with ||w_perp|| / ||V z|| in {0, 0.25, 0.5, 1.0, 2.0}
          and measure leakage ||J w_perp|| / ||J V z|| and recovery R^2 degradation for D0 vs D4.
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

MODEL_PATH = "/home/ma-user/.cache/modelscope_ouro/models/ByteDance--Ouro-1.4B/snapshots/master"
OUT_PATH = "/home/ma-user/revision_audit_20261206/results/rev3_fig2d_factorial_and_wperp.json"
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
DEVICE = torch.device("cuda:1")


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


def apply_flat_dw(params, base_snap, dw_flat):
    restore(params, base_snap)
    with torch.no_grad():
        off = 0
        for p in params:
            n = p.numel()
            p.add_(dw_flat[off:off + n].view_as(p))
            off += n


def feat_taylor3(U):
    x, y = U[:, 0], U[:, 1]
    return np.column_stack([
        np.ones_like(x), x, y,
        0.5 * (x**2), x * y, 0.5 * (y**2),
        (x**3) / 6.0, 0.5 * (x**2) * y, 0.5 * x * (y**2), (y**3) / 6.0,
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
    for mult in (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0):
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


def cos_1d(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    t0 = time.time()
    print(f"Loading Ouro-1.4B FP32 from {MODEL_PATH} on {DEVICE}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.float32, trust_remote_code=True).to(DEVICE)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    params = []
    for li in (20, 21, 22, 23):
        layer = model.model.layers[li]
        for p in (layer.self_attn.q_proj.weight, layer.self_attn.o_proj.weight, layer.mlp.down_proj.weight):
            p.requires_grad_(True)
            params.append(p)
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
        ans = a + b + w
        lbl = 0 if w == 0 else 1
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

    def train_arm(regime, n_steps=16, lr=3e-5):
        restore(params, init_snap)
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        for step in range(n_steps):
            opt.zero_grad()
            ids_o, lbl_o = ord_train_items[step % len(ord_train_items)]
            loss = ce_pair(run_ouro_R_loops(model, ids_o, R=4)[-1], lbl_o)
            t_task, t_hist, t_neut, lbl_b = bridge_pairs[step % len(bridge_pairs)]
            if regime == "D0_plain":
                ids_o2, lbl_o2 = ord_train_items[(step + 5) % len(ord_train_items)]
                loss = loss + ce_pair(run_ouro_R_loops(model, ids_o2, R=4)[-1], lbl_o2)
            elif regime == "D4_prospective":
                lt = run_ouro_R_loops(model, t_task, R=4)[-1]
                lh = run_ouro_R_loops(model, t_hist, R=4)[-1]
                ln = run_ouro_R_loops(model, t_neut, R=4)[-1]
                loss = loss + 0.5 * (ce_pair(lt, lbl_b) + ce_pair(lh, lbl_b)) + 0.3 * ce_bal(ln)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        return snapshot(params)

    fixed_texts = [
        "Problem: 12 + 19 = ?\nSolution: 12+19=31. Answer: 31.\nCorrect?",
        "Problem: 12 + 19 = ?\nSolution: Step by step 10+10=20, 2+9=11, total 31. Answer: 31.\nCorrect?",
        "Problem: 12 + 19 = ?\nSolution: 12+19=30. Answer: 30.\nCorrect?",
        "Problem: 12 + 19 = ?\nSolution: Step by step 12+19=33. Answer: 33.\nCorrect?",
    ]
    fit_6_toks = [enc(s) for s in [
        "Problem: 7 * 8 = ?\nSolution: 7*8=56. Answer: 56.\nCredit high?",
        "Problem: 7 * 8 = ?\nSolution: 7*8=53. Answer: 58.\nCredit high?",
        "Problem: 9 * 4 = ?\nSolution: Step by step 9 times 4 is 36. Answer: 36.\nCredit high?",
        "Problem: 9 * 4 = ?\nSolution: Step by step 9 times 4 is 33. Answer: 38.\nCredit high?",
        "Problem: 8 * 5 = ?\nSolution: 8*5=40. Answer: 42.\nCredit high?",
        "Problem: 8 * 5 = ?\nSolution: 8*5=37. Answer: 40.\nCredit high?",
    ]]

    unseen_domain_texts = [
        "The discovery of the cosmic microwave background radiation provided strong evidence for the Big Bang.",
        "Photosynthesis converts sunlight into chemical energy inside plant chloroplasts.",
        "The Treaty of Westphalia established the modern principle of state sovereignty in Europe.",
        "Coral reefs are among the most biodiverse marine ecosystems on Earth.",
        "Antibiotics target essential bacterial processes such as cell wall synthesis.",
        "Tectonic plates move slowly over the Earth's asthenosphere, causing earthquakes.",
        "The human hippocampus plays a critical role in consolidating short-term memories.",
        "Maxwell's equations unify electricity and magnetism into a single classical theory.",
    ]

    snaps = {arm: train_arm(arm) for arm in ("D0_plain", "D4_prospective")}

    # =====================================================================
    # PART A: 2x2 FACTORIAL ABLATION FOR FIG 2d (Prep x Inversion)
    # =====================================================================
    g1d = np.linspace(-0.9, 0.9, 5)
    U_grid = np.array([[x, y] for x in g1d for y in g1d], dtype=np.float64)
    U_ood = np.random.default_rng(2026).uniform(-0.85, 0.85, size=(12, 2))
    Phi_tr, Phi_te = feat_taylor3(U_grid), feat_taylor3(U_ood)

    factorial_res = {}
    wperp_res = {}

    for arm in ("D0_plain", "D4_prospective"):
        restore(params, snaps[arm])
        gs = []
        for s in fixed_texts:
            model.zero_grad()
            gs.append(flat_grad(F.log_softmax(run_ouro_R_loops(model, enc(s), R=4)[-1], dim=-1)[id_yes], params))
        Q_4, _ = torch.linalg.qr(torch.stack(gs, dim=1))

        A_obs = np.zeros((48, 4), dtype=np.float64)
        for j in range(6):
            for d in range(8):
                model.zero_grad()
                lg = run_ouro_R_loops(model, fit_6_toks[j], R=d + 1)[-1]
                A_obs[d*6 + j, :] = (flat_grad(lg[id_yes] - lg[id_no], params) @ Q_4).cpu().numpy().astype(np.float64)
        f0 = get_R_obs(model, fit_6_toks, id_yes, id_no, R=8)

        # ---- Part A: Factorial on additive_zero_xy AND interactive_cubic ----
        arm_fac = {}
        for op_kind in ("additive_zero_xy", "interactive_cubic"):
            def dw_fn(u):
                x, y = float(u[0]), float(u[1])
                if op_kind == "additive_zero_xy":
                    c0 = 1.0*x + 0.5*(x**2) + 0.35*(x**3)
                    c1 = -0.8*y + 0.4*(y**2)
                    c2 = 0.0
                    c3 = -0.5*x + 0.4*y
                else:
                    c0 = 1.0*x + 0.5*(x**2) + 0.9*x*y + 0.35*(x**3)
                    c1 = -0.8*y + 0.4*(y**2) - 0.7*x*y + 0.45*(x**2)*y
                    c2 = 0.6*x*y + 0.3*x*(y**2)
                    c3 = -0.5*x + 0.4*y
                return c0*gs[0] + c1*gs[1] + c2*gs[2] + c3*gs[3]

            dws_tr = [dw_fn(u) for u in U_grid]
            rms = float(np.sqrt(np.mean([float(d.norm().item())**2 for d in dws_tr]))) + 1e-12
            scale = 0.015 / rms
            dws_tr = [d * scale for d in dws_tr]
            Wt_tr = np.stack([(d @ Q_4).cpu().numpy().astype(np.float64) for d in dws_tr])

            # True Taylor derivatives at (0,0) in Q_4 coords
            C_true = (np.linalg.pinv(Phi_tr) @ Wt_tr).T  # exact since cubic is in span(Phi_tr)
            true_dx, true_dxy = C_true[:, 1], C_true[:, 4]
            true_ratio = float(np.linalg.norm(true_dxy) / (np.linalg.norm(true_dx) + 1e-12))

            Y_tr = []
            for dw in dws_tr:
                apply_flat_dw(params, snaps[arm], dw)
                Y_tr.append((get_R_obs(model, fit_6_toks, id_yes, id_no, R=8) - f0).reshape(-1))
            restore(params, snaps[arm])
            Y_tr = np.stack(Y_tr)

            # 1) Direct output Taylor fit (NO Stage-1 latent inversion: fit Phi directly to Y_tr!)
            C_out = (np.linalg.pinv(Phi_tr) @ Y_tr).T  # [48, 10]
            out_dx, out_dxy = C_out[:, 1], C_out[:, 4]
            direct_grid_ratio = float(np.linalg.norm(out_dxy) / (np.linalg.norm(out_dx) + 1e-12))

            # 2) Direct output 4-corner FD at h=0.25 (matching p1_p2_ouro)
            h_fd = 0.25
            def obs_48(u):
                apply_flat_dw(params, snaps[arm], dw_fn(u) * scale)
                return (get_R_obs(model, fit_6_toks, id_yes, id_no, R=8) - f0).reshape(-1)
            r_pp, r_pm, r_mp, r_mm = obs_48([h_fd, h_fd]), obs_48([h_fd, -h_fd]), obs_48([-h_fd, h_fd]), obs_48([-h_fd, -h_fd])
            r_px, r_mx = obs_48([h_fd, 0.0]), obs_48([-h_fd, 0.0])
            restore(params, snaps[arm])
            fd_dxy = (r_pp - r_pm - r_mp + r_mm) / (4 * h_fd**2)
            fd_dx = (r_px - r_mx) / (2 * h_fd)
            direct_fd_ratio = float(np.linalg.norm(fd_dxy) / (np.linalg.norm(fd_dx) + 1e-12))

            # 3) Calibrated latent inversion (Stage 1 + Stage 2)
            C_lat = fit_shared_latent_C(A_obs, Phi_tr, Y_tr)
            lat_dx, lat_dxy = C_lat[:, 1], C_lat[:, 4]
            latent_ratio = float(np.linalg.norm(lat_dxy) / (np.linalg.norm(lat_dx) + 1e-12))

            # Also check exact linear pushforward J_f * true_dxy vs J_f * true_dx (Jacobian anisotropy bias!)
            lin_out_ratio = float(np.linalg.norm(A_obs @ true_dxy) / (np.linalg.norm(A_obs @ true_dx) + 1e-12))

            arm_fac[op_kind] = {
                "true_xy_to_dx_ratio": true_ratio,
                "lin_Jf_anisotropy_ratio": lin_out_ratio,
                "direct_fd_ratio": direct_fd_ratio,
                "direct_grid_ratio": direct_grid_ratio,
                "latent_inv_ratio": latent_ratio,
                "direct_grid_rel_err": float(abs(direct_grid_ratio - true_ratio) / (true_ratio + 1e-12)) if true_ratio > 1e-4 else direct_grid_ratio,
                "latent_inv_rel_err": float(abs(latent_ratio - true_ratio) / (true_ratio + 1e-12)) if true_ratio > 1e-4 else latent_ratio,
                "latent_dxy_cos": cos_1d(true_dxy, lat_dxy) if true_ratio > 1e-4 else None,
            }
            print(f"[{arm}] {op_kind:18s} | true={true_ratio:.4f} | Jf_aniso={lin_out_ratio:.4f} | direct_FD={direct_fd_ratio:.4f} | direct_grid={direct_grid_ratio:.4f} | latent_inv={latent_ratio:.4f}", flush=True)
        factorial_res[arm] = arm_fac

        # ---- Part B: Out-of-subspace perturbation w_perp != 0 ----
        restore(params, snaps[arm])
        perp_grads = []
        for txt in unseen_domain_texts:
            model.zero_grad()
            ids = enc(txt)
            model.model.total_ut_steps = 4
            loss = model(input_ids=ids, labels=ids, use_cache=False).loss
            g = flat_grad(loss, params)
            # Orthogonalize strictly against Q_4
            g_perp = g - Q_4 @ (Q_4.T @ g)
            g_perp = g_perp / (g_perp.norm() + 1e-12)
            perp_grads.append(g_perp)

        # Build base cubic updates
        def raw_cubic(u):
            x, y = float(u[0]), float(u[1])
            c0 = 1.0*x + 0.5*(x**2) + 0.9*x*y + 0.35*(x**3)
            c1 = -0.8*y + 0.4*(y**2) - 0.7*x*y + 0.45*(x**2)*y
            c2 = 0.6*x*y + 0.3*x*(y**2)
            c3 = -0.5*x + 0.4*y
            return c0*gs[0] + c1*gs[1] + c2*gs[2] + c3*gs[3]

        dws_tr_base = [raw_cubic(u) for u in U_grid]
        dws_te_base = [raw_cubic(u) for u in U_ood]
        rms = float(np.sqrt(np.mean([float(d.norm().item())**2 for d in dws_tr_base]))) + 1e-12
        scale = 0.015 / rms
        dws_tr_base = [d * scale for d in dws_tr_base]
        dws_te_base = [d * scale for d in dws_te_base]
        Wt_te = np.stack([(d @ Q_4).cpu().numpy().astype(np.float64) for d in dws_te_base])

        # Precompute random linear combinations of perp_grads for each calibration point
        rng_p = np.random.default_rng(777)
        wperp_unit = []
        for i in range(len(U_grid)):
            coeffs = rng_p.normal(size=len(perp_grads))
            wp = sum(float(coeffs[k]) * perp_grads[k] for k in range(len(perp_grads)))
            wp = wp - Q_4 @ (Q_4.T @ wp)
            wp = wp / (wp.norm() + 1e-12)
            wperp_unit.append(wp)

        arm_wp = {}
        for ratio in (0.0, 0.25, 0.5, 1.0, 2.0):
            Y_tr_p = []
            sig_norms, leak_norms = [], []
            for i, dw_b in enumerate(dws_tr_base):
                b_norm = float(dw_b.norm().item())
                dw_tot = dw_b + (ratio * b_norm) * wperp_unit[i]
                apply_flat_dw(params, snaps[arm], dw_tot)
                y_tot = (get_R_obs(model, fit_6_toks, id_yes, id_no, R=8) - f0).reshape(-1)
                Y_tr_p.append(y_tot)
                if ratio > 0.0 and i < 8:
                    apply_flat_dw(params, snaps[arm], dw_b)
                    y_sig = (get_R_obs(model, fit_6_toks, id_yes, id_no, R=8) - f0).reshape(-1)
                    sig_norms.append(float(np.linalg.norm(y_sig)))
                    leak_norms.append(float(np.linalg.norm(y_tot - y_sig)))
            restore(params, snaps[arm])
            C_hat = fit_shared_latent_C(A_obs, Phi_tr, np.stack(Y_tr_p))
            Wp_te = (C_hat @ Phi_te.T).T
            r2_v = r2_mat(Wt_te, Wp_te)
            rel_v = float(np.mean(np.linalg.norm(Wt_te - Wp_te, axis=1)) / (np.mean(np.linalg.norm(Wt_te, axis=1)) + 1e-12))
            leak_ratio = float(np.mean(leak_norms) / (np.mean(sig_norms) + 1e-12)) if ratio > 0.0 else 0.0
            arm_wp[str(ratio)] = {"param_R2": r2_v, "rel_l2_err": rel_v, "output_leakage_ratio": leak_ratio}
            print(f"[{arm}] w_perp/Vz = {ratio:4.2f} | R2={r2_v:+.4f}, relErr={rel_v*100:5.1f}%, leakage ||Jw_perp||/||JVz||={leak_ratio:.4f}", flush=True)
        wperp_res[arm] = arm_wp

    out = {
        "experiment": "Rev3_Fig2d_Factorial_And_Wperp_Ouro_1.4B",
        "elapsed_sec": time.time() - t0,
        "fig2d_factorial": factorial_res,
        "w_perp_robustness": wperp_res,
    }
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {OUT_PATH} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

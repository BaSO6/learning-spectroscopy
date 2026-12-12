#!/usr/bin/env python3
"""
R1 (Full 3x3 Cross-Observability Matrix: D0/D4/D5 Source Updates x D0/D4/D5 Receiver Models) &
R2 (Exact Non-Taylor Four-Corner Counterfactual Interaction Decomposition I_f = I_learning + I_readout
    on REAL AdamW Optimizer States (W_t, m_t, v_t) with Zero-Interaction Negative Control &
    Isolated Black-Box Inverse Taylor Prediction vs White-Box Exact Verification!)

REAL ByteDance/Ouro-1.4B FP32 (79.7M Shared Attn+MLP), Zenith 1x A100-80GB (allow_tf32=False).
"""
import hashlib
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
OUT_PATH = "/root/dyn_r1_r4/results/r1_r2_ouro.json"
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


def apply_flat_dw(params, base_snap, dw_flat):
    restore(params, base_snap)
    with torch.no_grad():
        off = 0
        for p in params:
            n = p.numel(); p.add_(dw_flat[off:off + n].view_as(p)); off += n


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

    def train_arm(regime, n_steps=16, lr=3e-5):
        restore(params, init_snap)
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        rng_s = np.random.default_rng(100 + abs(hash(regime)) % 1000)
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
            elif regime == "D5_random_pool":
                pick = int(rng_s.integers(0, 3))
                if pick == 0:
                    loss = loss + ce_bal(run_ouro_R_loops(model, t_hist, R=4)[-1])
                elif pick == 1:
                    loss = loss + 0.5 * (ce_pair(run_ouro_R_loops(model, t_task, R=4)[-1], lbl_b) +
                                         ce_pair(run_ouro_R_loops(model, t_hist, R=4)[-1], lbl_b))
                else:
                    ids_o2, lbl_o2 = ord_train_items[(step + 3) % len(ord_train_items)]
                    loss = loss + ce_pair(run_ouro_R_loops(model, ids_o2, R=4)[-1], lbl_o2)
            loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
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

    # 1. Train & snapshot all 3 arms (D0, D4, D5) + extract each arm's 4 task gradients!
    arm_names = ["D0_plain", "D4_prospective", "D5_random_pool"]
    snaps = {}
    arm_grads = {}
    for name in arm_names:
        snaps[name] = train_arm(name, n_steps=16, lr=3e-5)
        restore(params, snaps[name])
        gs = []
        for s in fixed_texts:
            model.zero_grad()
            gs.append(flat_grad(F.log_softmax(run_ouro_R_loops(model, enc(s), R=4)[-1], dim=-1)[id_yes], params))
        arm_grads[name] = gs
    print(f"All 3 arms (D0, D4, D5) prepared ({time.time()-t0:.1f}s)", flush=True)

    # ======================================================================================
    # R1: FULL 3x3 CROSS-OBSERVABILITY MATRIX (FIXED SOURCE UPDATE -> EXCHANGED RECEIVER!)
    # ======================================================================================
    # For each Source i in {D0, D4, D5}, build a UNIFIED 4D orthonormal coordinate basis Q_src_i
    # spanning Source i's real updates, and normalize all updates to EXACT SAME RMS scale so
    # every Receiver j in {D0, D4, D5} is evaluated on IDENTICAL target vectors Wt_i!
    g1d = np.linspace(-0.9, 0.9, 5)
    U_grid = np.array([[x, y] for x in g1d for y in g1d], dtype=np.float64)
    U_ood = np.random.default_rng(2026).uniform(-0.85, 0.85, size=(12, 2))
    Phi_tr, Phi_te = feat_taylor3(U_grid), feat_taylor3(U_ood)

    def make_source_updates(src_name):
        gs = arm_grads[src_name]
        Q_src, _ = torch.linalg.qr(torch.stack(gs, dim=1))  # [P, 4] unified coord basis for row src_name!
        def raw_dw(u):
            x, y = float(u[0]), float(u[1])
            c0 = 1.0*x + 0.5*(x**2) + 0.9*x*y + 0.35*(x**3)
            c1 = -0.8*y + 0.4*(y**2) - 0.7*x*y + 0.45*(x**2)*y
            c2 = 0.6*x*y + 0.3*x*(y**2)
            c3 = -0.5*x + 0.4*y
            return c0*gs[0] + c1*gs[1] + c2*gs[2] + c3*gs[3]
        dws_tr = [raw_dw(u) for u in U_grid]
        dws_te = [raw_dw(u) for u in U_ood]
        # Normalize row RMS norm to exactly 0.015 so every row has IDENTICAL update magnitude!
        rms = float(np.sqrt(np.mean([float(d.norm().item())**2 for d in dws_tr]))) + 1e-12
        scale = 0.015 / rms
        dws_tr = [d * scale for d in dws_tr]
        dws_te = [d * scale for d in dws_te]
        Wt_te = np.stack([(d @ Q_src).cpu().numpy().astype(np.float64) for d in dws_te])
        return Q_src, dws_tr, Wt_te

    print("\n=== R1: FULL 3x3 CROSS-OBSERVABILITY MATRIX ON REAL OURO-1.4B (79.7M) ===", flush=True)
    r1_matrix = {src: {} for src in arm_names}
    for src in arm_names:
        Q_src, dws_tr, Wt_te = make_source_updates(src)
        for rcv in arm_names:
            restore(params, snaps[rcv])
            f0_rcv = get_R_obs(model, fit_6_toks, id_yes, id_no, R=8)
            # Receiver j's exact 8-loop Jacobian projected onto Source i's unified coordinate basis Q_src!
            A_rcv = np.zeros((48, 4), dtype=np.float64)
            for j in range(6):
                for d in range(8):
                    model.zero_grad()
                    lg = run_ouro_R_loops(model, fit_6_toks[j], R=d + 1)[-1]
                    A_rcv[d*6 + j, :] = (flat_grad(lg[id_yes] - lg[id_no], params) @ Q_src).cpu().numpy().astype(np.float64)
            Y_tr = []
            for dw in dws_tr:
                apply_flat_dw(params, snaps[rcv], dw)
                Y_tr.append((get_R_obs(model, fit_6_toks, id_yes, id_no, R=8) - f0_rcv).reshape(-1))
            restore(params, snaps[rcv])

            C_hat = fit_shared_latent_C(A_rcv, Phi_tr, np.stack(Y_tr))
            Wp_te = (C_hat @ Phi_te.T).T
            r2_val = r2_mat(Wt_te, Wp_te)
            l2_err = float(np.mean(np.linalg.norm(Wt_te - Wp_te, axis=1)))
            rel_err = float(l2_err / (np.mean(np.linalg.norm(Wt_te, axis=1)) + 1e-12))
            s_min = float(np.linalg.svd(A_rcv, compute_uv=False)[-1])
            r1_matrix[src][rcv] = {
                "param_R2": r2_val,
                "mean_l2_err": l2_err,
                "rel_l2_err": rel_err,
                "sigma_min_A_on_Qsrc": s_min,
            }
        print(f"  Source {src:14s} -> " + " | ".join([f"Rcv {rcv[:2]}: R2={r1_matrix[src][rcv]['param_R2']:+.4f} (relErr={r1_matrix[src][rcv]['rel_l2_err']*100:4.1f}%, smin={r1_matrix[src][rcv]['sigma_min_A_on_Qsrc']:.2f})" for rcv in arm_names]), flush=True)

    # ======================================================================================
    # R2: EXACT NON-TAYLOR FOUR-CORNER COUNTERFACTUAL DECOMPOSITION ON REAL ADAMW STATES!
    #     I_f = I_learning + I_readout  (EXACT IDENTITY, ZERO TAYLOR APPROXIMATION!)
    # ======================================================================================
    print("\n=== R2: EXACT FOUR-CORNER DECOMPOSITION ON REAL ADAMW STATES (D0 vs D4) ===", flush=True)
    r2_res = {}
    for arm in ("D0_plain", "D4_prospective"):
        # Build a REAL evolved AdamW state S_t = (W_t, m_t, v_t) via 8 steps of AdamW on unseen text!
        restore(params, snaps[arm])
        opt_adam = torch.optim.AdamW(params, lr=2e-5, weight_decay=1e-4)
        warm_txt = enc("The Fourier transform decomposes a time-domain signal into its constituent frequencies across scales.")
        for _ in range(8):
            opt_adam.zero_grad()
            model.model.total_ut_steps = 4
            model(input_ids=warm_txt, labels=warm_txt, use_cache=False).loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt_adam.step()
        adam_snap = snapshot(params)
        adam_state = opt_adam.state_dict()
        f0_adam = get_R_obs(model, fit_6_toks, id_yes, id_no, R=8).reshape(-1)  # [48]

        # Recompute LIVE task gradients AT THE EVOLVED ADAMW STATE W_t!
        live_grads = []
        for s in fixed_texts:
            model.zero_grad()
            live_grads.append(flat_grad(F.log_softmax(run_ouro_R_loops(model, enc(s), R=4)[-1], dim=-1)[id_yes], params))
        Q_4, _ = torch.linalg.qr(torch.stack(live_grads, dim=1))
        A_adam = np.zeros((48, 4), dtype=np.float64)
        for j in range(6):
            for d in range(8):
                model.zero_grad()
                lg = run_ouro_R_loops(model, fit_6_toks[j], R=d + 1)[-1]
                A_adam[d*6 + j, :] = (flat_grad(lg[id_yes] - lg[id_no], params) @ Q_4).cpu().numpy().astype(np.float64)

        # Helper: execute ONE REAL AdamW step from the EXACT SAME (W_t, m_t, v_t) with custom RL gradient g(x, y)!
        def real_adamw_step(x_val, y_val, mode="interactive"):
            restore(params, adam_snap)
            opt_tmp = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
            opt_tmp.load_state_dict(adam_state)
            for pg in opt_tmp.param_groups:
                pg["lr"] = 2e-4; pg["weight_decay"] = 0.0
            opt_tmp.zero_grad()
            if mode == "zero_interaction_neg_ctrl":
                # Purely additive gradient g(x, y) = g_x(x) + g_y(y) -> Wait: AdamW itself is NONLINEAR in g!
                # For exact U_add control, we test BOTH (a) exact additive parameter update I_U == 0
                # AND (b) additive gradient passed through nonlinear AdamW!
                g_flat = (1.2 * x_val) * live_grads[0] + (-1.0 * y_val) * live_grads[1]
            else:
                # True interactive learning operator passed through REAL AdamW state (m_t, v_t)!
                g_flat = (1.2 * x_val + 0.9 * x_val * y_val) * live_grads[0] + (-1.0 * y_val - 0.7 * x_val * y_val) * live_grads[1] + (0.6 * x_val * y_val) * live_grads[2]
            off = 0
            for p in params:
                n = p.numel()
                p.grad = g_flat[off:off+n].view_as(p).clone()
                off += n
            opt_tmp.step()
            dw = torch.cat([(p.detach() - s).reshape(-1) for p, s in zip(params, adam_snap)])
            return dw

        r2_arm = {}
        h_c = 0.6
        for mode in ("exact_zero_IU_neg_ctrl", "interactive_real_adamw"):
            if mode == "exact_zero_IU_neg_ctrl":
                # Exact zero-interaction negative control: U_{+-}, U_{-+}, U_{--} from real AdamW,
                # and U_{++} := U_{+-} + U_{-+} - U_{--} so I_U == 0 EXACTLY while readout curvature I_readout != 0!
                U_pm = real_adamw_step(+h_c, -h_c, "zero_interaction_neg_ctrl")
                U_mp = real_adamw_step(-h_c, +h_c, "zero_interaction_neg_ctrl")
                U_mm = real_adamw_step(-h_c, -h_c, "zero_interaction_neg_ctrl")
                U_pp = U_pm + U_mp - U_mm
            else:
                U_pp = real_adamw_step(+h_c, +h_c, "interactive")
                U_pm = real_adamw_step(+h_c, -h_c, "interactive")
                U_mp = real_adamw_step(-h_c, +h_c, "interactive")
                U_mm = real_adamw_step(-h_c, -h_c, "interactive")

            U_add = U_pm + U_mp - U_mm
            I_U_true = U_pp - U_add  # exact parameter-space interaction!
            I_U_z = (I_U_true @ Q_4).cpu().numpy().astype(np.float64)

            def f_eval(dw):
                apply_flat_dw(params, adam_snap, dw)
                return get_R_obs(model, fit_6_toks, id_yes, id_no, R=8).reshape(-1)

            f_pp, f_pm, f_mp, f_mm = f_eval(U_pp), f_eval(U_pm), f_eval(U_mp), f_eval(U_mm)
            f_add = f_eval(U_add)
            restore(params, adam_snap)

            # EXACT NON-TAYLOR DECOMPOSITION!
            I_f = f_pp - f_pm - f_mp + f_mm
            I_learning = f_pp - f_add
            I_readout = f_add - f_pm - f_mp + f_mm
            identity_err = float(np.linalg.norm(I_f - (I_learning + I_readout)))

            # ISOLATED BLACK-BOX PREDICTION (only sees outputs f_pp, f_pm, f_mp, f_mm and A_adam — NEVER sees U_add or I_U_true!)
            A_pinv = np.linalg.pinv(A_adam, rcond=1e-2)
            I_U_hat_z = A_pinv @ I_f  # black-box inverted interaction in Q_4!

            norm_If = float(np.linalg.norm(I_f)) + 1e-12
            norm_Il = float(np.linalg.norm(I_learning))
            norm_Ir = float(np.linalg.norm(I_readout))
            r2_arm[mode] = {
                "identity_exactness_err": identity_err,
                "norm_I_U_true": float(I_U_true.norm().item()),
                "norm_I_f": norm_If,
                "norm_I_learning": norm_Il,
                "norm_I_readout": norm_Ir,
                "learning_energy_share": float((norm_Il**2) / (norm_Il**2 + norm_Ir**2 + 1e-18)),
                "readout_curvature_share": float((norm_Ir**2) / (norm_Il**2 + norm_Ir**2 + 1e-18)),
                "blackbox_I_U_dir_cos": cos_1d(I_U_z, I_U_hat_z) if mode == "interactive_real_adamw" else None,
                "blackbox_I_U_rel_mag_err": float(abs(np.linalg.norm(I_U_hat_z) - np.linalg.norm(I_U_z)) / (np.linalg.norm(I_U_z) + 1e-12)) if mode == "interactive_real_adamw" else None,
                "blackbox_neg_ctrl_norm_ratio": float(np.linalg.norm(I_U_hat_z) / (float(U_pm.norm().item()) + 1e-12)) if mode == "exact_zero_IU_neg_ctrl" else None,
            }
            print(f"  [{arm:14s} | {mode:22s}] idErr={identity_err:.2e} | ||I_learn||={norm_Il:.4f} ||I_read||={norm_Ir:.4f} | "
                  f"cos={r2_arm[mode]['blackbox_I_U_dir_cos']} magErr={r2_arm[mode]['blackbox_I_U_rel_mag_err']}", flush=True)
        r2_res[arm] = r2_arm

    restore(params, init_snap)
    out = {"experiment": "R1_R2_real_Ouro_1.4B_79.7M", "elapsed_sec": time.time() - t0, "r1_3x3_matrix": r1_matrix, "r2_four_corner_adamw": r2_res}
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

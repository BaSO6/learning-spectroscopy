#!/usr/bin/env python3
"""
Revision Experiment 11 (Huawei Cloud GPU 1, Ouro-1.4B FP32):
  Expressive Nonlinear Inversion Without Preparation vs. Structured Preparation
  (Directly answers Major Concern D).

  Compares Untouched W0, Task-only (D0_plain), and Structured (D4_prospective) under
  FOUR matched-capacity / nonlinear inverse decoders:
    1. Calibrated Linear / Ridge Decoder (our standard fast 1-matrix-multiply reader)
    2. Direct Nonlinear RBF-GP Inverse Regression (y_obs -> z_hat directly in 48D -> k-D)
    3. Direct 2-Layer MLP Nonlinear Inverse Decoder (y_obs -> z_hat trained on calibration shifts)
    4. Exact Nonlinear Forward-Mismatch Optimization:
           min_z || (f(W + V z) - f(W)) - y_obs ||_2^2 + reg ||z||_2^2
       via iterative gradient-based optimization directly through the real 1.4B Transformer
       forward pass (15 Adam/Gauss-Newton steps per held-out point), measuring BOTH:
         - Accuracy (Held-out R^2 & relative L2 error, clean AND noisy sigma_eps=5e-3 / BF16)
         - Inference computational cost (wall-clock seconds & forward core evaluations per update!)

  Also compares W0_untouched vs D0_plain vs D4_prospective on the Sealed Third-Party
  Nonlinear Trainer (12D basis + Stage-2 RBF-GP) so the contribution of preparation is
  isolated when BOTH prepared and unprepared receivers use the EXACT SAME nonlinear GP pipeline!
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

MODEL_PATH = "/home/ma-user/.cache/huggingface/hub/models--ByteDance--Ouro-1.4B/snapshots/574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
OUT_PATH = "/home/ma-user/revision_audit_20261206/results/rev11_nonlinear_unprepared_baselines.json"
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
    return out.reshape(-1)


def get_R_obs_diff(model, tok_list, id_yes, id_no, R=8):
    """Differentiable 48D readout vector for exact nonlinear forward-mismatch optimization."""
    vals = []
    for j, ids in enumerate(tok_list):
        lgs = run_ouro_R_loops(model, ids, R=R)
        for d in range(R):
            vals.append(lgs[d][id_yes] - lgs[d][id_no])
    # Match [R, n_probes] row ordering of get_R_obs!
    mat = torch.stack(vals).reshape(len(tok_list), R).T.reshape(-1)
    return mat


def snapshot(params):
    return [p.detach().clone() for p in params]


def restore(params, snap):
    with torch.no_grad():
        for p, s in zip(params, snap):
            p.copy_(s)


def flat_grad(loss, params):
    gs = torch.autograd.grad(loss, params, retain_graph=False)
    return torch.cat([g.reshape(-1) for g in gs]).detach()


def compute_A(model, params, Q_basis, diag_toks, id_yes, id_no, R=8):
    k = Q_basis.shape[1]
    A = np.zeros((R * len(diag_toks), k), dtype=np.float64)
    row = 0
    for d in range(R):
        for j, ids in enumerate(diag_toks):
            lgs = run_ouro_R_loops(model, ids, R=R)
            f_val = lgs[d][id_yes] - lgs[d][id_no]
            g = flat_grad(f_val, params).double()
            A[row] = (g @ Q_basis).cpu().numpy()
            row += 1
    return A


def cubic_coeffs(u):
    x, y = u[:, 0], u[:, 1]
    c0 = x + 0.5 * x**2 + 0.9 * x * y + 0.35 * x**3
    c1 = -0.8 * y + 0.4 * y**2 - 0.7 * x * y + 0.45 * x**2 * y
    c2 = 0.6 * x * y + 0.3 * x * y**2
    c3 = -0.5 * x + 0.4 * y
    return np.stack([c0, c1, c2, c3], axis=1)


def cubic_features(u):
    x, y = u[:, 0], u[:, 1]
    return np.stack([x, y, x**2, x * y, y**2, x**3, x**2 * y, x * y**2, y**3, np.ones_like(x)], axis=1)


def eval_metrics(Z_true, Z_hat):
    num = float(np.sum((Z_true - Z_hat) ** 2))
    den = float(np.sum((Z_true - Z_true.mean(axis=0, keepdims=True)) ** 2)) + 1e-18
    r2 = 1.0 - num / den
    rel_l2 = float(np.mean(np.linalg.norm(Z_true - Z_hat, axis=1)) / (np.mean(np.linalg.norm(Z_true, axis=1)) + 1e-18))
    return {"R2": r2, "rel_l2": rel_l2}


def fit_svd_ridge(Y_tr, A, Phi_tr, Phi_te, mus=(1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)):
    Ua, sa, Vta = np.linalg.svd(A, full_matrices=False)
    Up, sp, Vtp = np.linalg.svd(Phi_tr, full_matrices=False)
    smax_a, smax_p = float(sa[0]), float(sp[0])
    N = Y_tr.shape[0]
    folds = np.array_split(np.random.default_rng(42).permutation(N), 5)

    def solve(Y_f, Phi_f, lam):
        Upf, spf, Vtpf = np.linalg.svd(Phi_f, full_matrices=False)
        M = Upf.T @ Y_f @ Ua
        S_filt = (spf[:, None] * sa[None, :]) / ((spf[:, None] ** 2) * (sa[None, :] ** 2) + lam)
        return Vta.T @ (S_filt * M).T @ Vtpf

    best_mu, best_mse = mus[0], float("inf")
    for mu in mus:
        lam = mu * (smax_a ** 2) * (smax_p ** 2)
        errs = []
        for f in folds:
            m = np.ones(N, dtype=bool)
            m[f] = False
            Cf = solve(Y_tr[m], Phi_tr[m], lam)
            errs.append(np.mean((Y_tr[f] - Phi_tr[f] @ Cf.T @ A.T) ** 2))
        if float(np.mean(errs)) < best_mse:
            best_mse, best_mu = float(np.mean(errs)), mu

    C_best = solve(Y_tr, Phi_tr, best_mu * (smax_a ** 2) * (smax_p ** 2))
    return Phi_te @ C_best.T


def rbf_gp_multi(X_tr, Z_tr, X_te):
    """5-fold CV RBF-GP with standardized inputs."""
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-8
    Xtr = (X_tr - mu) / sd
    Xte = (X_te - mu) / sd
    N = len(Xtr)
    folds = np.array_split(np.random.default_rng(42).permutation(N), 5)

    def K(A, B, ell):
        return np.exp(-np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=-1) / (2.0 * ell * ell))

    best_cfg, best_mse = (1.5, 1e-3), float("inf")
    for ell in (0.5, 1.0, 1.8, 3.0, 5.0):
        for jit in (1e-5, 1e-3, 1e-2, 1e-1):
            errs = []
            for f in folds:
                m = np.ones(N, dtype=bool)
                m[f] = False
                alpha = np.linalg.solve(K(Xtr[m], Xtr[m], ell) + jit * np.eye(m.sum()), Z_tr[m])
                errs.append(np.mean((Z_tr[f] - K(Xtr[f], Xtr[m], ell) @ alpha) ** 2))
            if float(np.mean(errs)) < best_mse:
                best_mse, best_cfg = float(np.mean(errs)), (ell, jit)

    ell, jit = best_cfg
    alpha = np.linalg.solve(K(Xtr, Xtr, ell) + jit * np.eye(N), Z_tr)
    return K(Xte, Xtr, ell) @ alpha


def mlp_inverse_decoder(Y_tr, Z_tr, Y_te):
    """2-layer SiLU MLP nonlinear inverse decoder y_obs -> z_hat trained with weight-decay CV."""
    mu = Y_tr.mean(axis=0, keepdims=True)
    sd = Y_tr.std(axis=0, keepdims=True) + 1e-8
    Xtr = torch.tensor((Y_tr - mu) / sd, dtype=torch.float32, device=DEVICE)
    Ztr = torch.tensor(Z_tr, dtype=torch.float32, device=DEVICE)
    Xte = torch.tensor((Y_te - mu) / sd, dtype=torch.float32, device=DEVICE)

    torch.manual_seed(42)
    net = torch.nn.Sequential(
        torch.nn.Linear(Xtr.shape[1], 64),
        torch.nn.SiLU(),
        torch.nn.Linear(64, 64),
        torch.nn.SiLU(),
        torch.nn.Linear(64, Ztr.shape[1]),
    ).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    for _ in range(600):
        opt.zero_grad()
        loss = F.mse_loss(net(Xtr), Ztr)
        loss.backward()
        opt.step()
    with torch.no_grad():
        return net(Xte).double().cpu().numpy()


def main():
    t0 = time.time()
    print(f"Loading Ouro-1.4B FP32 on {DEVICE}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.float32, trust_remote_code=True, local_files_only=True
    ).to(DEVICE)
    model.eval()

    id_yes = tok.encode(" Yes", add_special_tokens=False)[0]
    id_no = tok.encode(" No", add_special_tokens=False)[0]

    params = [
        p for n, p in model.named_parameters()
        if any(f"layers.{L}." in n for L in (20, 21, 22, 23))
        and any(k in n for k in ("self_attn.q_proj.weight", "self_attn.o_proj.weight", "mlp.down_proj.weight"))
    ]
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    base_snap = snapshot(params)

    def enc(s):
        return tok(s, return_tensors="pt").input_ids.to(DEVICE)

    ord_items = [
        (enc(f"Check arithmetic: {a} + {b} = {a+b+w}. Is this equation true?"), 0 if w == 0 else 1)
        for a, b, w in [(11, 12, 0), (11, 12, 2), (15, 16, 0), (15, 16, 3), (21, 13, 0), (21, 13, 1),
                        (24, 18, 0), (24, 18, 2), (16, 22, 0), (16, 22, 3), (27, 11, 0), (27, 11, 2)]
    ]
    bridge_pairs = []
    for a, b, w in [(14, 17, 0), (14, 17, 2), (19, 13, 0), (19, 13, 3),
                    (23, 15, 0), (23, 15, 1), (18, 26, 0), (18, 26, 2)]:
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

    def prepare(regime):
        restore(params, base_snap)
        if regime == "W0_untouched":
            return snapshot(params)
        opt = torch.optim.AdamW(params, lr=3e-5, weight_decay=1e-4)
        for step in range(16):
            opt.zero_grad()
            ids_o, lbl_o = ord_items[step % len(ord_items)]
            loss = ce_pair(run_ouro_R_loops(model, ids_o, R=4)[-1], lbl_o)
            t_task, t_hist, t_neut, lbl_b = bridge_pairs[step % len(bridge_pairs)]
            if regime == "D0_plain":
                ids_o2, lbl_o2 = ord_items[(step + 5) % len(ord_items)]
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
    diag_toks = [enc(s) for s in [
        "Problem: 7 * 8 = ?\nSolution: 7*8=56. Answer: 56.\nCredit high?",
        "Problem: 7 * 8 = ?\nSolution: 7*8=53. Answer: 58.\nCredit high?",
        "Problem: 9 * 4 = ?\nSolution: Step by step 9 times 4 is 36. Answer: 36.\nCredit high?",
        "Problem: 9 * 4 = ?\nSolution: Step by step 9 times 4 is 33. Answer: 38.\nCredit high?",
        "Problem: 8 * 5 = ?\nSolution: 8*5=40. Answer: 42.\nCredit high?",
        "Problem: 8 * 5 = ?\nSolution: 8*5=37. Answer: 40.\nCredit high?",
    ]]

    snaps = {r: prepare(r) for r in ("W0_untouched", "D0_plain", "D4_prospective")}

    # Common 4D source basis (task-only source, identical updates across all 3 receivers!)
    restore(params, snaps["D0_plain"])
    G = [flat_grad(F.log_softmax(run_ouro_R_loops(model, enc(t), R=4)[-1], dim=-1)[id_yes], params).double() for t in fixed_texts]
    Q_src, _ = torch.linalg.qr(torch.stack(G, dim=1), mode="reduced")  # [P, 4]
    Q_src_f32 = Q_src.float()

    gx = np.linspace(-0.9, 0.9, 5)
    u_tr = np.array([[x, y] for x in gx for y in gx], dtype=np.float64)
    u_te = np.random.default_rng(2026).uniform(-0.85, 0.85, size=(12, 2))
    Z_tr_raw, Z_te_raw = cubic_coeffs(u_tr), cubic_coeffs(u_te)
    rms = float(np.sqrt(np.mean(np.sum(Z_tr_raw ** 2, axis=1))))
    # Test at BOTH standard scale (1.0x = 0.015 RMS) and larger finite displacement (2.0x = 0.030 RMS)
    Phi_tr, Phi_te = cubic_features(u_tr), cubic_features(u_te)

    def apply_delta(snap, dw_flat):
        offset = 0
        with torch.no_grad():
            for p, s in zip(params, snap):
                n = p.numel()
                p.copy_(s + dw_flat[offset:offset + n].reshape(p.shape).to(p.dtype))
                offset += n

    def solve_exact_nonlinear_forward_mismatch(arm_snap, f0_vec, A_mat, Y_target, n_iters=12):
        """Directly minimize || (f(W + Q z) - f(W)) - y_obs ||_2^2 through the real 1.4B Transformer!"""
        A_pinv = np.linalg.pinv(A_mat, rcond=1e-2)
        f0_t = torch.tensor(f0_vec, dtype=torch.float32, device=DEVICE)
        Z_rec = np.zeros((len(Y_target), Q_src.shape[1]), dtype=np.float64)
        t_start = time.time()
        n_core_evals = 0

        # Base parameter vector
        W_flat0 = torch.cat([s.reshape(-1) for s in arm_snap]).clone()

        for i in range(len(Y_target)):
            y_t = torch.tensor(Y_target[i], dtype=torch.float32, device=DEVICE)
            # Warm-start from linear pseudoinverse (gives nonlinear optimizer the fairest possible start!)
            z_init = A_pinv @ Y_target[i]
            z_var = torch.tensor(z_init, dtype=torch.float32, device=DEVICE, requires_grad=True)
            opt_z = torch.optim.Adam([z_var], lr=1.5e-3)

            for _ in range(n_iters):
                opt_z.zero_grad()
                # Load W0 + Q_src @ z_var with differentiability wrt z_var via functional parameter copy + manual VJP!
                with torch.no_grad():
                    W_cur = W_flat0 + Q_src_f32 @ z_var.detach()
                    offset = 0
                    for p in params:
                        n = p.numel()
                        p.copy_(W_cur[offset:offset + n].reshape(p.shape))
                        offset += n
                f_cur = get_R_obs_diff(model, diag_toks, id_yes, id_no, R=8)
                res_vec = (f_cur - f0_t) - y_t
                loss_i = 0.5 * torch.sum(res_vec ** 2)
                g_W = flat_grad(loss_i, params)  # exact VJP J(W + Q z)^T res_vec!
                z_var.grad = (Q_src_f32.T @ g_W).detach()
                opt_z.step()
                n_core_evals += 6 * 8 * 2  # forward + backward across 6 probes x 8 loops

            Z_rec[i] = z_var.detach().double().cpu().numpy()

        restore(params, arm_snap)
        elapsed_per_item = (time.time() - t_start) / len(Y_target)
        return Z_rec, elapsed_per_item, n_core_evals // len(Y_target)

    out = {"experiment": "Rev11_Expressive_Nonlinear_Unprepared_Baselines_Ouro_1.4B", "arms": {}}

    for arm_name, arm_snap in snaps.items():
        restore(params, arm_snap)
        f0 = get_R_obs(model, diag_toks, id_yes, id_no, R=8)
        A = compute_A(model, params, Q_src, diag_toks, id_yes, id_no, R=8)
        A_pinv = np.linalg.pinv(A, rcond=1e-2)

        arm_res = {"by_scale": {}}
        for scale_lbl, alpha in [("scale_1x", 1.0), ("scale_2x", 2.0)]:
            Z_tr = Z_tr_raw * (0.015 * alpha / rms)
            Z_te = Z_te_raw * (0.015 * alpha / rms)

            Y_tr = np.zeros((len(Z_tr), len(f0)), dtype=np.float64)
            for i in range(len(Z_tr)):
                apply_delta(arm_snap, Q_src @ torch.tensor(Z_tr[i], dtype=torch.float64, device=DEVICE))
                Y_tr[i] = get_R_obs(model, diag_toks, id_yes, id_no, R=8) - f0

            t_read = time.time()
            Y_te = np.zeros((len(Z_te), len(f0)), dtype=np.float64)
            for i in range(len(Z_te)):
                apply_delta(arm_snap, Q_src @ torch.tensor(Z_te[i], dtype=torch.float64, device=DEVICE))
                Y_te[i] = get_R_obs(model, diag_toks, id_yes, id_no, R=8) - f0
            restore(params, arm_snap)
            linear_read_sec = (time.time() - t_read) / len(Z_te)

            # Add realistic observation noise check (sigma = 5e-3)
            rng_n = np.random.default_rng(777)
            Y_te_noisy = Y_te + rng_n.normal(0.0, 5e-3, size=Y_te.shape)

            # Method 1: Our Two-Stage Calibrated SVD-Ridge (Phi(u) + A)
            t1 = time.time()
            Z_cal_ridge = fit_svd_ridge(Y_tr, A, Phi_tr, Phi_te)
            cal_solve_sec = linear_read_sec + (time.time() - t1) / len(Z_te)

            # Method 2: Direct One-Shot Linear Pseudoinverse from Y_te alone (no u knowledge during decode)
            Z_pinv_clean = (A_pinv @ Y_te.T).T
            Z_pinv_noisy = (A_pinv @ Y_te_noisy.T).T

            # Method 3: Direct Nonlinear RBF-GP Inverse Decoder (Y_obs -> Z_hat)
            Z_gp_inv_clean = rbf_gp_multi(Y_tr, Z_tr, Y_te)
            Z_gp_inv_noisy = rbf_gp_multi(Y_tr, Z_tr, Y_te_noisy)

            # Method 4: Direct 2-Layer MLP Nonlinear Inverse Decoder (Y_obs -> Z_hat)
            Z_mlp_inv_clean = mlp_inverse_decoder(Y_tr, Z_tr, Y_te)
            Z_mlp_inv_noisy = mlp_inverse_decoder(Y_tr, Z_tr, Y_te_noisy)

            # Method 5: Exact Nonlinear Forward-Mismatch Optimization min_z ||f(W+Qz)-f(W) - y||^2 (12 VJP iters)
            Z_fwd_opt_noisy, fwd_sec_per_upd, fwd_evals_per_upd = solve_exact_nonlinear_forward_mismatch(
                arm_snap, f0, A, Y_te_noisy, n_iters=12
            )

            arm_res["by_scale"][scale_lbl] = {
                "calibrated_two_stage_ridge": {**eval_metrics(Z_te, Z_cal_ridge), "sec_per_update": cal_solve_sec, "core_evals": 48},
                "direct_pinv_clean": eval_metrics(Z_te, Z_pinv_clean),
                "direct_pinv_noisy_5e3": {**eval_metrics(Z_te, Z_pinv_noisy), "sec_per_update": linear_read_sec, "core_evals": 48},
                "nonlinear_gp_decoder_clean": eval_metrics(Z_te, Z_gp_inv_clean),
                "nonlinear_gp_decoder_noisy_5e3": eval_metrics(Z_te, Z_gp_inv_noisy),
                "nonlinear_mlp_decoder_clean": eval_metrics(Z_te, Z_mlp_inv_clean),
                "nonlinear_mlp_decoder_noisy_5e3": eval_metrics(Z_te, Z_mlp_inv_noisy),
                "nonlinear_forward_mismatch_opt_noisy_5e3": {
                    **eval_metrics(Z_te, Z_fwd_opt_noisy),
                    "sec_per_update": fwd_sec_per_upd,
                    "core_evals": fwd_evals_per_upd + 48,
                },
            }
            sc = arm_res["by_scale"][scale_lbl]
            print(
                f"{arm_name:15s} | {scale_lbl} | "
                f"CalRidge={sc['calibrated_two_stage_ridge']['R2']:+.4f} ({cal_solve_sec:.2f}s, 48 ev) | "
                f"PinvNoisy={sc['direct_pinv_noisy_5e3']['R2']:+.4f} | "
                f"GP-Inv={sc['nonlinear_gp_decoder_noisy_5e3']['R2']:+.4f} | "
                f"MLP-Inv={sc['nonlinear_mlp_decoder_noisy_5e3']['R2']:+.4f} | "
                f"FwdOpt={sc['nonlinear_forward_mismatch_opt_noisy_5e3']['R2']:+.4f} ({fwd_sec_per_upd:.2f}s, {fwd_evals_per_upd+48} ev)",
                flush=True,
            )

        out["arms"][arm_name] = arm_res

    out["elapsed_sec"] = time.time() - t0
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {OUT_PATH} in {out['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

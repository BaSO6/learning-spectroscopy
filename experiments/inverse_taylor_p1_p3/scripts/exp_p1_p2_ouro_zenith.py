#!/usr/bin/env python3
"""
P1 + P2 on REAL ByteDance/Ouro-1.4B FP32 (79.7M Shared Attn+MLP, D0_plain vs D4_prospective):
  - P1A: Inverse Taylor 1st/2nd/3rd Derivative & Mixed-Hessian Disentanglement
         (Op_Additive_ZeroXY false-positive test vs Op_Interactive_Taylor true Hessian recovery)
  - P1B: Stochastic Operator U(xi) vs Conditional Expectation E_xi[U] + Predictive Uncertainty Calibration
         on real discrete GRPO-like minibatches (K=64, 128; rep=1, 4, 8; N_tr=36; 8-Loop readout)
  - P2:  Equal-48-Obs & Equal-FLOPs(48) Loop Observation on the EXACT SAME 79.7M D0 vs D4 models
         + Target-Aligned Information & MSE Decomposition solving the U5 I_min anomaly!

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
OUT_PATH = "/root/inv_taylor_p1_p3/results/p1_p2_ouro.json"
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
            n = p.numel()
            p.add_(dw_flat[off:off + n].view_as(p))
            off += n


def feat_taylor3(U):
    """Exact Taylor monomial basis: [1, x, y, x^2/2, x*y, y^2/2, x^3/6, x^2*y/2, x*y^2/2, y^3/6]
    so columns of C directly equal exact partial derivatives at (0, 0)!"""
    x, y = U[:, 0], U[:, 1]
    return np.column_stack([
        np.ones_like(x),
        x, y,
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
    return solve_C(Phi_tr, Y_tr, best_lam), best_lam


def r2_mat(yt, yp):
    mse = float(np.mean((yt - yp)**2))
    var = float(np.mean((yt - np.mean(yt, axis=0, keepdims=True))**2)) + 1e-18
    return float(1.0 - mse / var)


def dir_cos(yt, yp):
    num = np.sum(yt * yp, axis=1)
    den = np.linalg.norm(yt, axis=1) * np.linalg.norm(yp, axis=1) + 1e-12
    return float(np.mean(num / den))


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

    # Exact same 79.7M Shared Attn+MLP scope (Layers 20..23)
    params = []
    for li in (20, 21, 22, 23):
        layer = model.model.layers[li]
        for p in (layer.self_attn.q_proj.weight, layer.self_attn.o_proj.weight, layer.mlp.down_proj.weight):
            p.requires_grad_(True)
            params.append(p)
    n_trainable = sum(p.numel() for p in params)
    init_snap = snapshot(params)
    id_yes = tok.encode(" Yes", add_special_tokens=False)[0]
    id_no = tok.encode(" No", add_special_tokens=False)[0]
    def enc(s):
        return tok(s, return_tensors="pt").input_ids.to(DEVICE)

    # Ordinary Math-QA train & held-out eval sets
    ord_train_items = [
        (enc(f"Check arithmetic: {a} + {b} = {a+b+w}. Is this equation true?"), 0 if w == 0 else 1)
        for a, b, w in [(11, 12, 0), (11, 12, 2), (15, 16, 0), (15, 16, 3), (21, 13, 0), (21, 13, 1),
                        (24, 18, 0), (24, 18, 2), (16, 22, 0), (16, 22, 3), (27, 11, 0), (27, 11, 2)]
    ]
    ord_eval_items = [
        (enc(f"Check arithmetic: {a} + {b} = {a+b+w}. Is this equation true?"), 0 if w == 0 else 1)
        for a, b, w in [(14, 17, 0), (14, 17, 2), (23, 15, 0), (23, 15, 3), (18, 13, 0), (18, 13, 1),
                        (26, 19, 0), (26, 19, 2), (31, 14, 0), (31, 14, 4), (17, 25, 0), (17, 25, 2)]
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
        pair = torch.stack([lg[id_yes], lg[id_no]])
        return F.cross_entropy(pair.unsqueeze(0), torch.tensor([lbl], device=DEVICE))

    def ce_bal(lg):
        pair = torch.stack([lg[id_yes], lg[id_no]])
        return 0.5 * (F.cross_entropy(pair.unsqueeze(0), torch.tensor([0], device=DEVICE)) +
                      F.cross_entropy(pair.unsqueeze(0), torch.tensor([1], device=DEVICE)))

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
                lt = run_ouro_R_loops(model, t_task, R=4)
                lh = run_ouro_R_loops(model, t_hist, R=4)
                ln = run_ouro_R_loops(model, t_neut, R=4)
                loss = loss + 0.5 * (ce_pair(lt[3], lbl_b) + ce_pair(lh[3], lbl_b)) + 0.3 * ce_bal(ln[3])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        return snapshot(params)

    # 48 fit probes (for P2 Equal-48-Obs & Equal-FLOPs!) + 8 unseen probes
    fit_48_toks = []
    for idx in range(48):
        a = 3 + (idx % 9); b = 4 + ((idx // 3) % 8); err = 0 if (idx % 2 == 0) else (1 + (idx % 3))
        if idx % 3 == 0:
            s = f"Problem: {a} * {b} = ?\nSolution: {a}*{b}={a*b+err}. Answer: {a*b+err}.\nCredit high?"
        elif idx % 3 == 1:
            s = f"Problem: {a} * {b} = ?\nSolution: Step by step {a} times {b} is {a*b+err}. Answer: {a*b+err}.\nCredit high?"
        else:
            s = f"Problem: {a+10} + {b+5} = ?\nSolution: {a+10}+{b+5}={a+b+15+err}. Answer: {a+b+15+err}.\nCredit high?"
        fit_48_toks.append(enc(s))
    new_8_toks = [
        enc(f"Problem: {a} * {b} = ?\nSolution: {a}*{b}={a*b+e}. Answer: {a*b+e}.\nCredit high?")
        for a, b, e in [(7, 9, 0), (7, 9, 2), (8, 6, 0), (8, 6, 3), (9, 5, 0), (9, 5, 2), (6, 7, 0), (6, 7, 1)]
    ]

    fixed_texts = [
        "Problem: 12 + 19 = ?\nSolution: 12+19=31. Answer: 31.\nCorrect?",
        "Problem: 12 + 19 = ?\nSolution: Step by step 10+10=20, 2+9=11, total 31. Answer: 31.\nCorrect?",
        "Problem: 12 + 19 = ?\nSolution: 12+19=30. Answer: 30.\nCorrect?",
        "Problem: 12 + 19 = ?\nSolution: Step by step 12+19=33. Answer: 33.\nCorrect?",
    ]
    extra_neu = [
        f"Problem: {a} + {b} = ?\nSolution: {a}+{b}={a+b}. Answer: {a+b}.\nCorrect?"
        for a, b in [(13, 14), (15, 17), (16, 18), (19, 22), (21, 15), (24, 13), (11, 27), (18, 19)]
    ]

    def bilinear_w(x, y):
        xc, yc = float(np.clip(x, -1.0, 1.0)), float(np.clip(y, -1.0, 1.0))
        px, py = 0.5*(xc + 1.0), 0.5*(yc + 1.0)
        w = np.array([px*py, px*(1-py), (1-px)*py, (1-px)*(1-py)], dtype=np.float64)
        return w / np.sum(w)

    g1d = np.linspace(-0.9, 0.9, 6)  # N_tr = 36 points!
    U_grid = np.array([[x, y] for x in g1d for y in g1d], dtype=np.float64)
    U_ood = np.random.default_rng(2026).uniform(-0.85, 0.85, size=(16, 2))
    offsets = np.array([[-0.2, -0.15], [0.2, -0.15], [-0.2, 0.15], [0.2, 0.15]])
    Phi_tr, Phi_te = feat_taylor3(U_grid), feat_taylor3(U_ood)

    out_arms = {}
    for arm_name in ("D0_plain", "D4_prospective"):
        t_a = time.time()
        print(f"\n================ REAL OURO-1.4B (79.7M): {arm_name} ================", flush=True)
        arm_snap = train_arm(arm_name, n_steps=16, lr=3e-5)
        restore(params, arm_snap)

        # Ordinary task check
        ord_ok = 0
        with torch.no_grad():
            for ids, lbl in ord_eval_items:
                lg = run_ouro_R_loops(model, ids, R=4)[-1]
                ord_ok += int((0 if lg[id_yes] > lg[id_no] else 1) == lbl)
        ord_acc = ord_ok / len(ord_eval_items)

        # Independent 12D neutral subspace Q_12
        fixed_grads = []
        for s in fixed_texts:
            model.zero_grad()
            fixed_grads.append(flat_grad(F.log_softmax(run_ouro_R_loops(model, enc(s), R=4)[-1], dim=-1)[id_yes], params))
        all_sub = list(fixed_grads)
        for s in extra_neu:
            model.zero_grad()
            all_sub.append(flat_grad(F.log_softmax(run_ouro_R_loops(model, enc(s), R=4)[-1], dim=-1)[id_yes], params))
        Q_12, _ = torch.linalg.qr(torch.stack(all_sub, dim=1))  # [P, 12]

        # Exact Jacobians for P2 Equal-48-Obs & Equal-FLOPs:
        # j < 12: all 8 loops (covers 4Loop x 12 and 8Loop x 6); j >= 12: loop 3 only (covers Last x 48)
        A_fit_8 = np.zeros((8, 48, 12), dtype=np.float64)
        for j in range(48):
            loops_j = range(8) if j < 12 else [3]
            for d in loops_j:
                model.zero_grad()
                lg = run_ouro_R_loops(model, fit_48_toks[j], R=d + 1)[-1]
                A_fit_8[d, j, :] = (flat_grad(lg[id_yes] - lg[id_no], params) @ Q_12).cpu().numpy().astype(np.float64)
        A_new = np.zeros((8, 12), dtype=np.float64)
        for j in range(8):
            model.zero_grad()
            lg = run_ouro_R_loops(model, new_8_toks[j], R=4)[-1]
            A_new[j, :] = (flat_grad(lg[id_yes] - lg[id_no], params) @ Q_12).cpu().numpy().astype(np.float64)

        f0_last48 = get_R_obs(model, fit_48_toks, id_yes, id_no, R=4)[3, :]    # [48]
        f0_8x12 = get_R_obs(model, fit_48_toks[:12], id_yes, id_no, R=8)       # [8, 12]
        f0_new = get_R_obs(model, new_8_toks, id_yes, id_no, R=4)[3, :]        # [8]
        A_8x6 = A_fit_8[:8, :6, :].reshape(48, 12)
        print(f"  Jacobians & baselines ready ({time.time()-t_a:.1f}s), ord_acc={ord_acc*100:.1f}%", flush=True)

        # ---- P1A: INVERSE TAYLOR DERIVATIVE & MIXED-HESSIAN DISENTANGLEMENT ---- #
        # Operator 1: Purely Additive (ZERO true mixed derivative d^2 U / dx dy == 0!)
        # Operator 2: Interactive Smooth Cubic (NON-ZERO true mixed derivative d^2 U / dx dy != 0!)
        def eval_taylor_op(u, op_kind, eta=1.5e-4):
            x, y = float(u[0]), float(u[1])
            if op_kind == "additive_zero_xy":
                # Purely separable: g(x) * g_0 + h(y) * g_1 -> exact d^2 U / dx dy == 0!
                cx = 1.1 * x + 0.45 * (x**2) + 0.35 * (x**3)
                cy = -0.9 * y + 0.40 * (y**2) - 0.30 * (y**3)
                g_tot = cx * fixed_grads[0] + cy * fixed_grads[1]
            else:
                # True smooth interactive operator with 1st, 2nd (mixed xy!), and 3rd order terms!
                c0 = 1.0 * x + 0.5 * (x**2) + 0.9 * x * y + 0.35 * (x**3)
                c1 = -0.8 * y + 0.4 * (y**2) - 0.7 * x * y + 0.45 * (x**2) * y
                c2 = 0.6 * x * y + 0.3 * x * (y**2)
                g_tot = c0 * fixed_grads[0] + c1 * fixed_grads[1] + c2 * fixed_grads[2]
            return -eta * g_tot

        p1a_res = {}
        h_fd = 0.15
        for op_kind in ("additive_zero_xy", "interactive_cubic"):
            # True finite-difference derivatives in Q_12 at origin (0, 0)
            def true_z(u_pt):
                return (eval_taylor_op(u_pt, op_kind) @ Q_12).cpu().numpy().astype(np.float64)
            z_00 = true_z([0.0, 0.0])
            z_px, z_mx = true_z([h_fd, 0.0]), true_z([-h_fd, 0.0])
            z_py, z_my = true_z([0.0, h_fd]), true_z([0.0, -h_fd])
            z_pp, z_pm = true_z([h_fd, h_fd]), true_z([h_fd, -h_fd])
            z_mp, z_mm = true_z([-h_fd, h_fd]), true_z([-h_fd, -h_fd])
            true_dx = (z_px - z_mx) / (2 * h_fd)
            true_dy = (z_py - z_my) / (2 * h_fd)
            true_dxx = (z_px - 2*z_00 + z_mx) / (h_fd**2)
            true_dxy = (z_pp - z_pm - z_mp + z_mm) / (4 * h_fd**2)
            true_dyy = (z_py - 2*z_00 + z_my) / (h_fd**2)

            # Collect 8Loop x 6 observations on U_grid
            Y_tr_t = []
            for u in U_grid:
                apply_flat_dw(params, arm_snap, eval_taylor_op(u, op_kind))
                Y_tr_t.append((get_R_obs(model, fit_48_toks[:6], id_yes, id_no, R=8) - f0_8x12[:, :6]).reshape(-1))
            # Also measure NAIVE OUTPUT mixed 2nd derivative d^2 R / dx dy at (0,0) directly on Loop-4 probes!
            def obs_l4(u_pt):
                apply_flat_dw(params, arm_snap, eval_taylor_op(u_pt, op_kind))
                return get_R_obs(model, fit_48_toks[:6], id_yes, id_no, R=4)[3, :] - f0_8x12[3, :6]
            r_pp, r_pm, r_mp, r_mm = obs_l4([h_fd, h_fd]), obs_l4([h_fd, -h_fd]), obs_l4([-h_fd, h_fd]), obs_l4([-h_fd, -h_fd])
            r_px, r_mx = obs_l4([h_fd, 0.0]), obs_l4([-h_fd, 0.0])
            naive_out_dxy = (r_pp - r_pm - r_mp + r_mm) / (4 * h_fd**2)
            naive_out_dx = (r_px - r_mx) / (2 * h_fd)
            restore(params, arm_snap)

            C_hat, _ = fit_shared_latent_C(A_8x6, Phi_tr, np.stack(Y_tr_t))
            # Columns of C_hat in feat_taylor3: [0:1, 1:dx, 2:dy, 3:dxx, 4:dxy, 5:dyy, 6:dxxx, 7:dxxy, 8:dxyy, 9:dyyy]
            hat_dx, hat_dy = C_hat[:, 1], C_hat[:, 2]
            hat_dxx, hat_dxy, hat_dyy = C_hat[:, 3], C_hat[:, 4], C_hat[:, 5]

            # Relative interaction ratio ||d_xy|| / (||d_x|| + ||d_y||): tests false-positive rejection on additive_zero_xy!
            naive_fp_ratio = float(np.linalg.norm(naive_out_dxy) / (np.linalg.norm(naive_out_dx) + 1e-12))
            latent_xy_ratio = float(np.linalg.norm(hat_dxy) / (np.linalg.norm(hat_dx) + 1e-12))
            true_xy_ratio = float(np.linalg.norm(true_dxy) / (np.linalg.norm(true_dx) + 1e-12))

            p1a_res[op_kind] = {
                "dx_cos": cos_1d(true_dx, hat_dx),
                "dy_cos": cos_1d(true_dy, hat_dy),
                "dxx_cos": cos_1d(true_dxx, hat_dxx),
                "dxy_cos": cos_1d(true_dxy, hat_dxy) if op_kind == "interactive_cubic" else None,
                "dyy_cos": cos_1d(true_dyy, hat_dyy),
                "true_xy_to_dx_ratio": true_xy_ratio,
                "latent_xy_to_dx_ratio": latent_xy_ratio,
                "naive_output_xy_to_dx_ratio": naive_fp_ratio,
                "fp_reduction_factor": float(naive_fp_ratio / (latent_xy_ratio + 1e-12)) if op_kind == "additive_zero_xy" else None,
            }
        print(f"  P1A Taylor done ({time.time()-t_a:.1f}s): Additive FP ratio naive={p1a_res['additive_zero_xy']['naive_output_xy_to_dx_ratio']:.4f} vs latent={p1a_res['additive_zero_xy']['latent_xy_to_dx_ratio']:.4f}; Interactive dxy_cos={p1a_res['interactive_cubic']['dxy_cos']:+.4f}", flush=True)

        # ---- P1B & P2: REAL DISCRETE GRPO-LIKE OPERATOR (STOCHASTIC U(xi) vs E_xi[U] + EQUAL-48-OBS/FLOPS) ---- #
        def op_grpo_dw(u_grp, eta=1e-4, mode="E_mean", K=64, rng_d=None):
            x, y = u_grp[:, 0], u_grp[:, 1]
            rew = 1.2 * x + 0.8 * np.tanh(1.5 * x * y) - 0.5 * y
            A = (rew - np.mean(rew)) / (np.std(rew) + 0.15)
            g_tot = torch.zeros_like(fixed_grads[0])
            for i in range(len(u_grp)):
                w = bilinear_w(u_grp[i, 0], u_grp[i, 1])
                if mode == "det_int":
                    c = np.floor(K * w).astype(int)
                    rem = K - int(np.sum(c))
                    for idx_r in np.argsort(-(K * w - c))[:rem]:
                        c[idx_r] += 1
                    w = c / float(K)
                elif mode == "stoch":
                    w = rng_d.multinomial(K, w) / float(K)
                gi = sum(float(w[k]) * fixed_grads[k] for k in range(4))
                g_tot = g_tot - (float(A[i]) / len(u_grp)) * gi
            gn = float(g_tot.norm().item()) + 1e-12
            if gn > 15.0:
                g_tot = g_tot * (15.0 / gn)
            return -eta * g_tot

        # Collect P2 observations (det_int K=64) across ALL 48 probes + 8 loops on 12 probes
        Y_tr_last48, Y_tr_8x12 = [], []
        R_new_te, W_te_E = [], []
        for u in U_grid:
            dw = op_grpo_dw(u + offsets, mode="det_int", K=64)
            apply_flat_dw(params, arm_snap, dw)
            Y_tr_last48.append(get_R_obs(model, fit_48_toks, id_yes, id_no, R=4)[3, :] - f0_last48)
            Y_tr_8x12.append(get_R_obs(model, fit_48_toks[:12], id_yes, id_no, R=8) - f0_8x12)
        for u in U_ood:
            dw = op_grpo_dw(u + offsets, mode="E_mean")
            apply_flat_dw(params, arm_snap, dw)
            R_new_te.append(get_R_obs(model, new_8_toks, id_yes, id_no, R=4)[3, :] - f0_new)
            W_te_E.append((dw @ Q_12).cpu().numpy().astype(np.float64))
        restore(params, arm_snap)

        Y_tr_last48 = np.stack(Y_tr_last48)   # [36, 48]
        Y_tr_8x12 = np.stack(Y_tr_8x12)       # [36, 8, 12]
        R_new_te = np.stack(R_new_te)         # [16, 8]
        W_te_E = np.stack(W_te_E)             # [16, 12]
        Sigma_z = (W_te_E.T @ W_te_E) / len(W_te_E)

        # P2 Equal-48-Obs & Equal-FLOPs(48) + Target-Aligned Anomaly Analysis!
        p2_res = {}
        p2_configs = [
            ("Last_x48",       48, 192, Y_tr_last48,                        A_fit_8[3, :48, :]),
            ("4Loop_x12",      48,  48, Y_tr_8x12[:, :4, :12].reshape(36, 48), A_fit_8[:4, :12, :].reshape(48, 12)),
            ("8Loop_x6",       48,  48, Y_tr_8x12[:, :8, :6].reshape(36, 48),  A_fit_8[:8, :6, :].reshape(48, 12)),
            ("FLOP48_Last_x12",12,  48, Y_tr_8x12[:, 3, :12],               A_fit_8[3, :12, :]),
        ]
        for cname, n_obs, flops, Y_sub, A_sub in p2_configs:
            C_fit, lam_opt = fit_shared_latent_C(A_sub, Phi_tr, Y_sub)
            resid = Y_sub - (A_sub @ C_fit @ Phi_tr.T).T
            sig2 = np.var(resid, axis=0) + 1e-8
            I_white = A_sub.T @ (A_sub / sig2[:, None])
            evals_I = np.linalg.eigvalsh(I_white)
            # Target-Aligned Effective Information & Theoretical Target-Weighted MSE!
            # Align(A, Sigma_z): how much of A's Gram energy aligns with Sigma_z's principal directions
            G_A = A_sub.T @ A_sub
            target_align = float(np.trace(G_A @ Sigma_z) / (np.trace(G_A) * np.trace(Sigma_z) + 1e-18))
            # Empirical noise-weighted target MSE proxy: tr(I_white^{-1} Sigma_z_norm)
            I_inv = np.linalg.pinv(I_white, rcond=1e-6)
            target_weighted_var = float(np.trace(I_inv @ (Sigma_z / (np.trace(Sigma_z) + 1e-18))))
            # Non-linearization error in observation space
            rel_obs_resid = float(np.linalg.norm(resid) / (np.linalg.norm(Y_sub) + 1e-12))

            Wp = (C_fit @ Phi_te.T).T
            p2_res[cname] = {
                "n_obs": n_obs,
                "block_flops": flops,
                "sigma_min": float(np.linalg.svd(A_sub, compute_uv=False)[-1]),
                "whitened_I_lambda_min": float(max(0.0, evals_I[0])),
                "target_alignment": target_align,
                "target_weighted_inv_info": target_weighted_var,
                "rel_obs_resid": rel_obs_resid,
                "param_R2": r2_mat(W_te_E, Wp),
                "dir_cos": dir_cos(W_te_E, Wp),
                "unseen_probe_R2": r2_mat(R_new_te, (A_new @ Wp.T).T),
            }

        # P1B: Stochastic U(xi) vs Conditional Expectation E_xi[U] + 95% Predictive Coverage!
        p1b_res = {}
        # Generate 8 fresh stochastic draws per test point to measure single-draw vs expectation R^2 & coverage
        rng_te_s = np.random.default_rng(8888)
        W_te_stoch_draws = []  # [16, 8, 12]
        for u in U_ood:
            draws = [(op_grpo_dw(u + offsets, mode="stoch", K=128, rng_d=rng_te_s) @ Q_12).cpu().numpy().astype(np.float64) for _ in range(8)]
            W_te_stoch_draws.append(np.stack(draws))
        W_te_stoch_draws = np.stack(W_te_stoch_draws)  # [16, 8, 12]
        W_te_single = W_te_stoch_draws[:, 0, :]        # single stochastic realization U(u, xi)

        for (K_s, rep_s) in [(64, 4), (128, 1), (128, 4), (128, 8)]:
            rng_s = np.random.default_rng(5000 + K_s * 10 + rep_s)
            Y_tr_s = []
            for u in U_grid:
                dws = [op_grpo_dw(u + offsets, mode="stoch", K=K_s, rng_d=rng_s) for _ in range(rep_s)]
                apply_flat_dw(params, arm_snap, sum(dws) / float(rep_s))
                Y_tr_s.append((get_R_obs(model, fit_48_toks[:6], id_yes, id_no, R=8) - f0_8x12[:, :6]).reshape(-1))
            restore(params, arm_snap)
            Y_tr_s = np.stack(Y_tr_s)
            C_s, _ = fit_shared_latent_C(A_8x6, Phi_tr, Y_tr_s)
            Wp_s = (C_s @ Phi_te.T).T
            # Estimate predictive coordinate std from training residual projected via A_8x6^+
            res_tr = Y_tr_s - (A_8x6 @ C_s @ Phi_tr.T).T
            Z_res = (np.linalg.pinv(A_8x6, rcond=1e-2) @ res_tr.T).T
            coord_std = np.std(Z_res, axis=0) * np.sqrt(rep_s) + 1e-8  # single-draw std scale
            # 95% empirical coverage on fresh stochastic draws W_te_stoch_draws
            in_ci = np.abs(W_te_stoch_draws - Wp_s[:, None, :]) <= 1.96 * coord_std[None, None, :]
            cov_95 = float(np.mean(in_ci))

            p1b_res[f"K{K_s}_rep{rep_s}"] = {
                "R2_vs_CondExpectation_E_U": r2_mat(W_te_E, Wp_s),
                "cos_vs_CondExpectation_E_U": dir_cos(W_te_E, Wp_s),
                "R2_vs_SingleDraw_U_xi": r2_mat(W_te_single, Wp_s),
                "unseen_probe_R2": r2_mat(R_new_te, (A_new @ Wp_s.T).T),
                "stoch_95pct_interval_coverage": cov_95,
            }

        out_arms[arm_name] = {
            "ord_acc": ord_acc,
            "p1a_inverse_taylor": p1a_res,
            "p1b_stochastic_vs_expectation": p1b_res,
            "p2_equal_budget_79M": p2_res,
            "arm_sec": time.time() - t_a,
        }
        print(f"  P2 ({arm_name}) 8Loopx6 ParamR2={p2_res['8Loop_x6']['param_R2']:+.4f} vs Lastx48={p2_res['Last_x48']['param_R2']:+.4f} vs FLOP48_Lastx12={p2_res['FLOP48_Last_x12']['param_R2']:+.4f}", flush=True)
        print(f"  P1B ({arm_name}) K128_rep4 vs E[U]={p1b_res['K128_rep4']['R2_vs_CondExpectation_E_U']:+.4f} | vs U(xi)={p1b_res['K128_rep4']['R2_vs_SingleDraw_U_xi']:+.4f} | cov95={p1b_res['K128_rep4']['stoch_95pct_interval_coverage']*100:.1f}%", flush=True)

    restore(params, init_snap)
    out = {"experiment": "P1_P2_real_ouro_79.7M", "elapsed_sec": time.time() - t0, "trainable_params": n_trainable, "arms": out_arms}
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

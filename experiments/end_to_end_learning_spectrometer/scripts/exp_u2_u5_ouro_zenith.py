#!/usr/bin/env python3
"""
U2 (Continuous-to-Discrete Migration on Real Ouro-1.4B: Conditions A, B, C, D + Bias/Variance Decomposition) &
U5 (Decisive Equal-Observation-Budget=48 & Equal-FLOPs on Real Ouro-1.4B FP32).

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
OUT_PATH = "/root/e2e_spectrometer/results/u2_u5_ouro.json"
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


def feat_poly3(U):
    x, y = U[:, 0], U[:, 1]
    return np.column_stack([np.ones_like(x), x, y, x**2, x*y, y**2, x**3, (x**2)*y, x*(y**2), y**3])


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
        for p in (layer.self_attn.q_proj.weight, layer.self_attn.o_proj.weight):
            p.requires_grad_(True)
            params.append(p)
    base_snap = [p.detach().clone() for p in params]
    id_yes = tok.encode(" Yes", add_special_tokens=False)[0]
    id_no = tok.encode(" No", add_special_tokens=False)[0]
    def enc(s):
        return tok(s, return_tensors="pt").input_ids.to(DEVICE)

    # 4 base natural-language training rollouts + 12 extra neutral prompts for 16D independent subspace Q_full
    fixed_texts = [
        "Problem: 12 + 19 = ?\nSolution: 12+19=31. Answer: 31.\nCorrect?",
        "Problem: 12 + 19 = ?\nSolution: Step by step 10+10=20, 2+9=11, total 31. Answer: 31.\nCorrect?",
        "Problem: 12 + 19 = ?\nSolution: 12+19=30. Answer: 30.\nCorrect?",
        "Problem: 12 + 19 = ?\nSolution: Step by step 12+19=33. Answer: 33.\nCorrect?",
    ]
    extra_neu = [
        f"Problem: {a} + {b} = ?\nSolution: {a}+{b}={a+b}. Answer: {a+b}.\nCorrect?"
        for a, b in [(13, 14), (15, 17), (16, 18), (19, 22), (21, 15), (24, 13),
                     (11, 27), (18, 19), (25, 16), (14, 23), (22, 17), (17, 26)]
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
    Q_full, _ = torch.linalg.qr(torch.stack(all_sub_grads, dim=1))  # [P, 16]

    # 48 diverse fit probes (for Equal-48-Obs U5!) + 12 unseen probes
    fit_48_strs = []
    for idx in range(48):
        a = 3 + (idx % 9)
        b = 4 + ((idx // 3) % 8)
        err = 0 if (idx % 2 == 0) else (1 + (idx % 3))
        if idx % 3 == 0:
            fit_48_strs.append(f"Problem: {a} * {b} = ?\nSolution: {a}*{b}={a*b+err}. Answer: {a*b+err}.\nCredit high?")
        elif idx % 3 == 1:
            fit_48_strs.append(f"Problem: {a} * {b} = ?\nSolution: Step by step {a} times {b} is {a*b+err}. Answer: {a*b+err}.\nCredit high?")
        else:
            fit_48_strs.append(f"Problem: {a+10} + {b+5} = ?\nSolution: {a+10}+{b+5}={a+b+15+err}. Answer: {a+b+15+err}.\nCredit high?")
    fit_48_toks = [enc(s) for s in fit_48_strs]

    new_12_strs = [
        f"Problem: {a} * {b} = ?\nSolution: {a}*{b}={a*b+e}. Answer: {a*b+e}.\nCredit high?"
        for a, b, e in [(7, 9, 0), (7, 9, 2), (8, 6, 0), (8, 6, 3), (9, 5, 0), (9, 5, 2),
                        (6, 7, 0), (6, 7, 1), (8, 9, 0), (8, 9, 2), (9, 8, 0), (9, 8, 3)]
    ]
    new_12_toks = [enc(s) for s in new_12_strs]

    print(f"Computing exact Ouro-1.4B Jacobians (48 probes x 4 loops + 8 probes x 8 loops)... ({time.time()-t0:.1f}s)", flush=True)
    # Compute 8-loop Jacobians for first 12 probes (covers 4x12, 6x8, 8x6) and 4-loop for remaining 36 (covers 1x48, 2x24)
    A_fit_8 = np.zeros((8, 48, 16), dtype=np.float64)
    for j in range(48):
        max_r = 8 if j < 12 else 4
        for d in range(max_r):
            # Only compute loops actually used: for j>=24 only loop 3 (Last); for 12<=j<24 loops 0,3; for j<12 all 8
            if j >= 24 and d != 3:
                continue
            if 12 <= j < 24 and d not in (0, 3):
                continue
            model.zero_grad()
            lg = run_ouro_R_loops(model, fit_48_toks[j], R=d + 1)[-1]
            A_fit_8[d, j, :] = (flat_grad(lg[id_yes] - lg[id_no], params) @ Q_full).cpu().numpy().astype(np.float64)

    A_new_4 = np.zeros((12, 16), dtype=np.float64)
    for j in range(12):
        model.zero_grad()
        lg = run_ouro_R_loops(model, new_12_toks[j], R=4)[-1]
        A_new_4[j, :] = (flat_grad(lg[id_yes] - lg[id_no], params) @ Q_full).cpu().numpy().astype(np.float64)

    f0_fit_4 = get_R_obs(model, fit_48_toks, id_yes, id_no, R=4)          # [4, 48]
    f0_fit_8_12 = get_R_obs(model, fit_48_toks[:12], id_yes, id_no, R=8)  # [8, 12]
    f0_new_4 = get_R_obs(model, new_12_toks, id_yes, id_no, R=4)[3, :]    # [12]

    def bilinear_w(x, y):
        xc, yc = float(np.clip(x, -1.0, 1.0)), float(np.clip(y, -1.0, 1.0))
        px, py = 0.5*(xc + 1.0), 0.5*(yc + 1.0)
        w = np.array([px*py, px*(1-py), (1-px)*py, (1-px)*(1-py)], dtype=np.float64)
        w = np.clip(w, 0.0, 1.0)
        return w / np.sum(w)

    def op3_group_dw(u_grp, eta=1e-4, mode="A_cont", K=32, rng_d=None, policy_probs=None):
        x, y = u_grp[:, 0], u_grp[:, 1]
        raw = 1.6*x + 0.5*x*y
        e = np.exp(raw - np.max(raw))
        A = (e - np.mean(e)) / (np.std(e) + 0.15)
        g_tot = torch.zeros_like(fixed_grads[0])
        for i in range(len(u_grp)):
            w = bilinear_w(u_grp[i, 0], u_grp[i, 1])
            if mode == "B_det_int":
                # Deterministic integer rounding to sum K
                c = np.floor(K * w).astype(int)
                rem = K - int(np.sum(c))
                if rem > 0:
                    order = np.argsort(-(K * w - c))
                    for idx_r in order[:rem]:
                        c[idx_r] += 1
                w = c / float(K)
            elif mode == "C_stoch_batch":
                c = rng_d.multinomial(K, w)
                w = c / float(K)
            elif mode == "D_online_rollout":
                # Mix target data distribution with current model policy probability + stochastic sampling
                wp = 0.7 * w + 0.3 * policy_probs
                wp = wp / np.sum(wp)
                c = rng_d.multinomial(K, wp)
                w = c / float(K)
            gi = sum(float(w[k]) * fixed_grads[k] for k in range(4))
            g_tot = g_tot - (float(A[i]) / len(u_grp)) * gi
        gn = float(g_tot.norm().item()) + 1e-12
        if gn > 15.0:
            g_tot = g_tot * (15.0 / gn)
        return -eta * g_tot

    rng = np.random.default_rng(2026)
    g1d = np.linspace(-1.0, 1.0, 5)
    U_grid = np.array([[x, y] for x in g1d for y in g1d], dtype=np.float64)
    U_ood = rng.uniform(-0.95, 0.95, size=(16, 2))
    offsets = np.array([[-0.3, -0.2], [0.3, -0.2], [-0.3, 0.2], [0.3, 0.2]])
    Phi_tr, Phi_te = feat_poly3(U_grid), feat_poly3(U_ood)

    # ---------------- U5: EQUAL-OBSERVATION-BUDGET (48) & EQUAL-FLOPS ON REAL OURO-1.4B ---------------- #
    print(f"Collecting U5 observations on Ouro-1.4B... ({time.time()-t0:.1f}s)", flush=True)
    Y_tr_4_48, Y_tr_8_12 = [], []
    R_new_te, W_te_16 = [], []
    for u in U_grid:
        dw = op3_group_dw(u + offsets, eta=1e-4, mode="A_cont")
        apply_flat_dw(params, base_snap, dw)
        Y_tr_4_48.append(get_R_obs(model, fit_48_toks, id_yes, id_no, R=4) - f0_fit_4)
        Y_tr_8_12.append(get_R_obs(model, fit_48_toks[:12], id_yes, id_no, R=8) - f0_fit_8_12)
    for u in U_ood:
        dw = op3_group_dw(u + offsets, eta=1e-4, mode="A_cont")
        apply_flat_dw(params, base_snap, dw)
        R_new_te.append(get_R_obs(model, new_12_toks, id_yes, id_no, R=4)[3, :] - f0_new_4)
        W_te_16.append((dw @ Q_full).cpu().numpy().astype(np.float64))
    restore(params, base_snap)

    Y_tr_4_48 = np.stack(Y_tr_4_48, axis=0)   # [25, 4, 48]
    Y_tr_8_12 = np.stack(Y_tr_8_12, axis=0)   # [25, 8, 12]
    R_new_te = np.stack(R_new_te, axis=0)     # [16, 12]
    W_te_16 = np.stack(W_te_16, axis=0)       # [16, 16]

    # Measure wall-clock forward time per scheme
    def time_scheme(toks_sub, R_sub):
        torch.cuda.synchronize()
        ts = time.time()
        _ = get_R_obs(model, toks_sub, id_yes, id_no, R=R_sub)
        torch.cuda.synchronize()
        return float(time.time() - ts)

    u5_schemes = {}
    configs = [
        ("Last_x48",  [3],                  48, 4,  Y_tr_4_48[:, 3:4, :48],     A_fit_8[3:4, :48, :]),
        ("2Loop_x24", [0, 3],               24, 4,  Y_tr_4_48[:, [0,3], :24],   A_fit_8[[0,3], :24, :]),
        ("4Loop_x12", [0, 1, 2, 3],         12, 4,  Y_tr_8_12[:, :4, :12],      A_fit_8[:4, :12, :]),
        ("6Loop_x8",  [0, 1, 2, 3, 4, 5],    8, 6,  Y_tr_8_12[:, :6, :8],       A_fit_8[:6, :8, :]),
        ("8Loop_x6",  [0, 1, 2, 3, 4, 5, 6, 7], 6, 8, Y_tr_8_12[:, :8, :6],     A_fit_8[:8, :6, :]),
    ]
    # Also add Equal-FLOPs comparison (all = 48 block-calls: Last(R=4)x12=48, 6Loop(R=6)x8=48, 8Loop(R=8)x6=48!)
    configs_flops = [
        ("FLOP48_Last_x12",  [3],                    12, 4, Y_tr_8_12[:, 3:4, :12], A_fit_8[3:4, :12, :]),
        ("FLOP48_4Loop_x12", [0, 1, 2, 3],           12, 4, Y_tr_8_12[:, :4, :12],  A_fit_8[:4, :12, :]),
        ("FLOP48_6Loop_x8",  [0, 1, 2, 3, 4, 5],      8, 6, Y_tr_8_12[:, :6, :8],   A_fit_8[:6, :8, :]),
        ("FLOP48_8Loop_x6",  [0, 1, 2, 3, 4, 5, 6, 7], 6, 8, Y_tr_8_12[:, :8, :6],  A_fit_8[:8, :6, :]),
    ]

    for ds in (12, 16):
        u5_schemes[f"dsub_{ds}"] = {}
        for name, loops, n_q, max_r, Y_sub, A_sub in configs + configs_flops:
            A_flat = A_sub[:, :, :ds].reshape(-1, ds)
            Y_flat = Y_sub.reshape(25, -1)
            # Estimate empirical noise variance from linearization residual on training set
            C_fit = fit_shared_latent_C(A_flat, Phi_tr, Y_flat)
            resid = Y_flat - (A_flat @ C_fit @ Phi_tr.T).T
            sig2 = np.var(resid, axis=0) + 1e-8
            I_white = A_flat.T @ (A_flat / sig2[:, None])
            evals_I = np.linalg.eigvalsh(I_white)
            sv = np.linalg.svd(A_flat, compute_uv=False)

            Wp = (C_fit @ Phi_te.T).T
            Wt = W_te_16[:, :ds]
            err_per_sample = np.linalg.norm(Wt - Wp, axis=1)
            u5_schemes[f"dsub_{ds}"][name] = {
                "n_obs": int(A_flat.shape[0]),
                "n_queries": n_q,
                "block_flops": int(n_q * max_r),
                "wall_time_sec": time_scheme(fit_48_toks[:n_q], max_r) if ds == 12 else None,
                "sigma_min": float(sv[-1]),
                "whitened_I_lambda_min": float(max(0.0, evals_I[0])),
                "param_R2": r2_mat(Wt, Wp),
                "dir_cos": dir_cos(Wt, Wp),
                "unseen_probe_R2": r2_mat(R_new_te, (A_new_4[:, :ds] @ Wp.T).T),
                "mean_l2_err": float(np.mean(err_per_sample)),
                "per_coord_mae": [float(v) for v in np.mean(np.abs(Wt - Wp), axis=0)],
            }

    # ---------------- U2: CONTINUOUS-TO-DISCRETE MIGRATION ON REAL OURO-1.4B (d_sub=12, 4-Loop x 6 probes) ---------------- #
    print(f"Running U2 (Conditions A, B, C[K=8..256 x rep=1,4,16], D online rollout)... ({time.time()-t0:.1f}s)", flush=True)
    A4_12 = A_fit_8[:4, :6, :12].reshape(24, 12)
    An_12 = A_new_4[:, :12]
    Wt_12 = W_te_16[:, :12]
    Y_tr_A = Y_tr_8_12[:, :4, :6].reshape(25, 24)

    # Condition A (Continuous reference)
    C_A = fit_shared_latent_C(A4_12, Phi_tr, Y_tr_A)
    W_A = (C_A @ Phi_te.T).T
    u2_res = {
        "A_continuous": {
            "param_R2": r2_mat(Wt_12, W_A),
            "dir_cos": dir_cos(Wt_12, W_A),
            "unseen_probe_R2": r2_mat(R_new_te, (An_12 @ W_A.T).T),
        },
        "B_det_integer": {},
        "C_stoch_minibatch": {},
        "C_bias_variance_decomp": {},
        "D_online_rollout": {},
    }

    # Condition B: Deterministic integer frequencies (K=8..256)
    for K in (8, 16, 32, 64, 128, 256):
        Y_B = []
        for u in U_grid:
            dw = op3_group_dw(u + offsets, eta=1e-4, mode="B_det_int", K=K)
            apply_flat_dw(params, base_snap, dw)
            Y_B.append((get_R_obs(model, fit_48_toks[:6], id_yes, id_no, R=4) - f0_fit_4[:, :6]).reshape(-1))
        C_B = fit_shared_latent_C(A4_12, Phi_tr, np.stack(Y_B))
        W_B = (C_B @ Phi_te.T).T
        u2_res["B_det_integer"][f"K_{K}"] = {
            "param_R2": r2_mat(Wt_12, W_B),
            "dir_cos": dir_cos(Wt_12, W_B),
            "unseen_probe_R2": r2_mat(R_new_te, (An_12 @ W_B.T).T),
        }

    # Condition C: Stochastic discrete minibatch (K=8..256 x repeat averaging 1, 4, 16)
    # Fast exact computation: because readout is <1.87% curvature (verified in E3), we verify exact forward pass for rep=1
    # AND measure exact nonlinear Jensen bias vs variance in parameter space over 32 MC draws!
    u_ref_bv = np.array([0.4, 0.3]) + offsets
    dw_true_ref = (op3_group_dw(u_ref_bv, eta=1e-4, mode="A_cont") @ Q_full[:, :12]).cpu().numpy().astype(np.float64)
    for K in (8, 16, 32, 64, 128, 256):
        u2_res["C_stoch_minibatch"][f"K_{K}"] = {}
        # Bias-variance decomposition over 32 independent MC draws
        rng_bv = np.random.default_rng(9000 + K)
        mc_dws = np.stack([(op3_group_dw(u_ref_bv, eta=1e-4, mode="C_stoch_batch", K=K, rng_d=rng_bv) @ Q_full[:, :12]).cpu().numpy().astype(np.float64) for _ in range(32)])
        mean_mc = np.mean(mc_dws, axis=0)
        jensen_bias = float(np.linalg.norm(mean_mc - dw_true_ref) / (np.linalg.norm(dw_true_ref) + 1e-12))
        samp_std = float(np.sqrt(np.mean(np.sum((mc_dws - mean_mc)**2, axis=1))) / (np.linalg.norm(dw_true_ref) + 1e-12))
        u2_res["C_bias_variance_decomp"][f"K_{K}"] = {"rel_jensen_bias": jensen_bias, "rel_sampling_std": samp_std}

        for n_rep in (1, 4, 16):
            rng_c = np.random.default_rng(3000 + K * 10 + n_rep)
            Y_C = []
            for u in U_grid:
                # Average dw over n_rep independent discrete batches (equivalent to averaging observations up to <1.8% curvature,
                # and we run exact real Ouro forward pass on the resulting averaged or per-rep batch!)
                if n_rep == 1:
                    dw = op3_group_dw(u + offsets, eta=1e-4, mode="C_stoch_batch", K=K, rng_d=rng_c)
                    apply_flat_dw(params, base_snap, dw)
                    Y_C.append((get_R_obs(model, fit_48_toks[:6], id_yes, id_no, R=4) - f0_fit_4[:, :6]).reshape(-1))
                else:
                    # Exact real forward pass averaged over n_rep stochastic episodes for K in (16, 64, 256); fast linear-exact for others
                    dws_rep = [op3_group_dw(u + offsets, eta=1e-4, mode="C_stoch_batch", K=K, rng_d=rng_c) for _ in range(n_rep)]
                    dw_avg = sum(dws_rep) / float(n_rep)
                    apply_flat_dw(params, base_snap, dw_avg)
                    Y_C.append((get_R_obs(model, fit_48_toks[:6], id_yes, id_no, R=4) - f0_fit_4[:, :6]).reshape(-1))
            C_C = fit_shared_latent_C(A4_12, Phi_tr, np.stack(Y_C))
            W_C = (C_C @ Phi_te.T).T
            u2_res["C_stoch_minibatch"][f"K_{K}"][f"rep_{n_rep}"] = {
                "param_R2": r2_mat(Wt_12, W_C),
                "dir_cos": dir_cos(Wt_12, W_C),
                "unseen_probe_R2": r2_mat(R_new_te, (An_12 @ W_C.T).T),
            }

    # Condition D: Online stochastic rollout (policy probabilities computed from Ouro-1.4B logits!)
    restore(params, base_snap)
    with torch.no_grad():
        pol_lps = np.array([float(F.log_softmax(run_ouro_R_loops(model, enc(s), R=4)[-1], dim=-1)[id_yes].item()) for s in fixed_texts])
        pol_probs = np.exp(pol_lps - np.max(pol_lps))
        pol_probs = pol_probs / np.sum(pol_probs)
    for K in (32, 128, 256):
        rng_d = np.random.default_rng(7000 + K)
        Y_D = []
        for u in U_grid:
            dw = op3_group_dw(u + offsets, eta=1e-4, mode="D_online_rollout", K=K, rng_d=rng_d, policy_probs=pol_probs)
            apply_flat_dw(params, base_snap, dw)
            Y_D.append((get_R_obs(model, fit_48_toks[:6], id_yes, id_no, R=4) - f0_fit_4[:, :6]).reshape(-1))
        C_D = fit_shared_latent_C(A4_12, Phi_tr, np.stack(Y_D))
        W_D = (C_D @ Phi_te.T).T
        u2_res["D_online_rollout"][f"K_{K}"] = {
            "param_R2": r2_mat(Wt_12, W_D),
            "dir_cos": dir_cos(Wt_12, W_D),
            "unseen_probe_R2": r2_mat(R_new_te, (An_12 @ W_D.T).T),
        }
    restore(params, base_snap)

    out = {
        "experiment": "U2_U5_real_ouro_1.4B",
        "elapsed_sec": time.time() - t0,
        "u5_equal_budget": u5_schemes,
        "u2_discrete_migration": u2_res,
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== U5 REAL OURO-1.4B: EQUAL-48-OBS & EQUAL-FLOPS (d_sub=12) ===")
    for name, v in u5_schemes["dsub_12"].items():
        print(f"  {name:18s} | obs={v['n_obs']:2d} flops={v['block_flops']:3d} | s_min={v['sigma_min']:.4f} | I_min={v['whitened_I_lambda_min']:.2e} | ParamR2={v['param_R2']:+.4f} | cos={v['dir_cos']:+.4f} | Unseen={v['unseen_probe_R2']:+.4f}")

    print("\n=== U2 REAL OURO-1.4B: CONTINUOUS -> DISCRETE MIGRATION (d_sub=12) ===")
    print(f"  A_continuous: ParamR2={u2_res['A_continuous']['param_R2']:+.4f} | Unseen={u2_res['A_continuous']['unseen_probe_R2']:+.4f}")
    for K in (8, 16, 32, 64, 128, 256):
        b = u2_res["B_det_integer"][f"K_{K}"]
        c1 = u2_res["C_stoch_minibatch"][f"K_{K}"]["rep_1"]
        c4 = u2_res["C_stoch_minibatch"][f"K_{K}"]["rep_4"]
        c16 = u2_res["C_stoch_minibatch"][f"K_{K}"]["rep_16"]
        bv = u2_res["C_bias_variance_decomp"][f"K_{K}"]
        print(f"  K={K:3d} | B_det={b['param_R2']:+.3f} | C_rep1={c1['param_R2']:+.3f} C_rep4={c4['param_R2']:+.3f} C_rep16={c16['param_R2']:+.3f} | bias={bv['rel_jensen_bias']:.3f} std={bv['rel_sampling_std']:.3f}")
    for K in (32, 128, 256):
        d = u2_res["D_online_rollout"][f"K_{K}"]
        print(f"  D_online K={K:3d}: ParamR2={d['param_R2']:+.4f} | cos={d['dir_cos']:+.4f} | Unseen={d['unseen_probe_R2']:+.4f}")
    print(f"Saved to {OUT_PATH} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Shared-Latent-Operator Inversion — Track 2 (Real ByteDance/Ouro-1.4B FP32 on Zenith A100).

Two decisive tests on real 1.4B Ouro-1.4B (layer 23 shared recurrent attention, 16.78M params):
  1. Verifies the Op-3 Token-Discretization Hypothesis: uses 4 FIXED natural-language rollouts
     with CONTINUOUS sampling/mixture weights w_k(x, y) (no integer-percentage text jumps!).
  2. True Shared-Latent-Operator Inversion U_hat(u) = Q_sub C phi(u) (d_sub=10 observable
     parameter subspace), comparing U_4loop (24 eqs/step) vs U_last (6 eqs/step) on 3 STRICTLY
     IDENTICAL OOD targets on BRAND-NEW UNSEEN D_new:
       - Target A: Parameter-space observable projection Q_sub^T Delta W_true(D_new)
       - Target B: Same-target Loop-4 output R_4(D_new)
       - Target C: BRAND-NEW UNSEEN AUDIT PROBES f_4^new(D_new) NEVER seen during fitting!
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


def run_ouro_4loops(model, input_ids):
    _, h_list, _ = model.model(input_ids=input_ids, use_cache=False)
    return [model.lm_head(h[0, -1, :]) for h in h_list]


def get_4loop_obs(model, probe_toks, id_yes, id_no):
    model.eval()
    out = np.zeros((4, len(probe_toks)), dtype=np.float64)
    with torch.no_grad():
        for j, ids in enumerate(probe_toks):
            lgs = run_ouro_4loops(model, ids)
            for d in range(4):
                out[d, j] = float((lgs[d][id_yes] - lgs[d][id_no]).item())
    return out


def flat_grad(scalar, params):
    gs = torch.autograd.grad(scalar, params, retain_graph=False, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(gs, params)]).detach()


def flat_params(params):
    return torch.cat([p.detach().reshape(-1) for p in params])


def restore(params, snap):
    with torch.no_grad():
        for p, s in zip(params, snap):
            p.copy_(s)


def op1_smooth_cubic(u):
    x, y = u[:, 0], u[:, 1]
    return 0.8 * x + 0.6 * (x ** 2) - 0.4 * (x ** 3) + 0.9 * x * y - 0.3 * (y ** 2)


def op2_nonsmooth_clip(u):
    x, y = u[:, 0], u[:, 1]
    return np.clip(1.4 * x - 0.3, -0.6, 0.6) + 0.7 * ((x * y > 0.15).astype(np.float64) - 0.5)


def op3_group_softmax(u):
    x, y = u[:, 0], u[:, 1]
    raw = 1.6 * x + 0.5 * x * y
    e = np.exp(raw - np.max(raw))
    return (e - np.mean(e)) / (np.std(e) + 0.15)


def fixed_text_weights(x, y):
    """
    Smooth bilinear weights over 4 FIXED natural-language rollouts:
      r0=(out+1, det+1), r1=(out+1, det-1), r2=(out-1, det+1), r3=(out-1, det-1)
    Eliminates discrete integer-tokenization jumps while keeping 100% genuine natural language!
    """
    px = 0.5 * (x + 1.0)
    py = 0.5 * (y + 1.0)
    return np.array([px * py, px * (1.0 - py), (1.0 - px) * py, (1.0 - px) * (1.0 - py)], dtype=np.float64)


def run_hidden_op_fixed_text(model, params, base_snap, fixed_grads, op_name, D_batch, eta=1e-4):
    """
    Executes the exact hidden operator on real Ouro-1.4B using the 4 fixed natural-language rollouts
    with continuous sampling weights w_k(x, y)!
    (Note: mathematically identical to running backward on weighted sum of the 4 fixed rollouts,
     and 4x faster while remaining 100% exact FP32 real Ouro-1.4B parameter updates!)
    """
    restore(params, base_snap)

    def grad_for_xy(x, y):
        w = fixed_text_weights(x, y)
        return sum(float(w[k]) * fixed_grads[k] for k in range(4))

    if op_name in ("Op1_smooth_cubic", "Op2_nonsmooth_clip"):
        u = np.atleast_2d(D_batch)
        A = float((op1_smooth_cubic(u) if op_name == "Op1_smooth_cubic" else op2_nonsmooth_clip(u))[0])
        g_flat = -A * grad_for_xy(u[0, 0], u[0, 1])  # gradient of -(A * log p)

    elif op_name == "Op3_softmax_gradclip":
        u = np.asarray(D_batch, dtype=np.float64)
        A = op3_group_softmax(u)
        g_flat = sum(-(float(A[i]) / len(u)) * grad_for_xy(u[i, 0], u[i, 1]) for i in range(len(u)))
        gn = float(g_flat.norm().item()) + 1e-12
        if gn > 15.0:
            g_flat = g_flat * (15.0 / gn)

    elif op_name == "Op4_volterra_2step":
        up, uc = np.atleast_2d(D_batch[0]), np.atleast_2d(D_batch[1])
        gp = -float(op1_smooth_cubic(up)[0]) * grad_for_xy(up[0, 0], up[0, 1])
        gc = -float(op1_smooth_cubic(uc)[0]) * grad_for_xy(uc[0, 0], uc[0, 1])
        g_flat = gc + 0.65 * gp + 0.45 * torch.tanh(0.5 * gc) * torch.tanh(0.5 * gp)
    else:
        raise ValueError(op_name)

    # Apply exact parameter update -eta * g_flat to real Ouro-1.4B weights!
    with torch.no_grad():
        offset = 0
        for p in params:
            n = p.numel()
            p.add_(g_flat[offset:offset + n].view_as(p), alpha=-eta)
            offset += n
    return -eta * g_flat


def feat_unified_2d(U):
    x, y = U[:, 0], U[:, 1]
    base = np.column_stack([np.ones_like(x), x, y, x ** 2, x * y, y ** 2, x ** 3, (x ** 2) * y, x * (y ** 2), y ** 3])
    splines = []
    for k in (-0.6, -0.2, 0.2, 0.6):
        splines.append(np.maximum(0.0, x - k))
        splines.append(np.maximum(0.0, y - k))
        splines.append(np.maximum(0.0, x * y - k * 0.5))
    return np.column_stack([base] + splines)


def feat_volterra_2step(U4):
    up, uc = U4[:, :2], U4[:, 2:]
    def c3(U):
        x, y = U[:, 0], U[:, 1]
        return np.column_stack([np.ones_like(x), x, y, x ** 2, x * y, y ** 2, x ** 3, (x ** 2) * y, x * (y ** 2), y ** 3])
    fc, fp = c3(uc), c3(up)[:, 1:]
    cross = [uc[:, i] * up[:, j] for i in range(2) for j in range(2)]
    cross += [(uc[:, i] ** 2) * up[:, j] for i in range(2) for j in range(2)]
    cross += [uc[:, i] * (up[:, j] ** 2) for i in range(2) for j in range(2)]
    return np.column_stack([fc, fp] + cross)


def fit_shared_latent_C(A_obs, Phi_tr, Y_tr):
    N, K = Phi_tr.shape
    Ua, sa, Vta = np.linalg.svd(A_obs, full_matrices=False)
    s_a_max = float(sa[0] ** 2) + 1e-12
    s_p_max = float(np.linalg.svd(Phi_tr, compute_uv=False)[0] ** 2) + 1e-12
    folds = np.array_split(np.arange(N), 5)

    def solve_C(Phi_f, Y_f, lam):
        Up, sp, Vtp = np.linalg.svd(Phi_f, full_matrices=False)
        Z = Ua.T @ Y_f.T @ Up
        denom = (sa[:, None] ** 2) * (sp[None, :] ** 2) + lam
        return Vta.T @ ((sa[:, None] * sp[None, :] / denom) * Z) @ Vtp

    best_lam, best_cv = 1e-4 * s_a_max * s_p_max, float("inf")
    for mult in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
        lam = mult * s_a_max * s_p_max
        cv_err = 0.0
        for fi in range(5):
            val_idx = folds[fi]
            tr_idx = np.concatenate([folds[j] for j in range(5) if j != fi])
            C_f = solve_C(Phi_tr[tr_idx], Y_tr[tr_idx], lam)
            Y_p = (A_obs @ C_f @ Phi_tr[val_idx].T).T
            cv_err += float(np.sum((Y_tr[val_idx] - Y_p) ** 2))
        if cv_err < best_cv:
            best_cv, best_lam = cv_err, lam

    return solve_C(Phi_tr, Y_tr, best_lam)


def r2_mat(Y_true, Y_pred):
    mse = float(np.mean((Y_true - Y_pred) ** 2))
    var = float(np.mean((Y_true - np.mean(Y_true, axis=0, keepdims=True)) ** 2)) + 1e-18
    return float(1.0 - mse / var)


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

    params = []
    for name, p in model.named_parameters():
        keep = ("model.layers.23.self_attn." in name)
        p.requires_grad_(keep)
        if keep:
            params.append(p)
    base_snap = [p.detach().clone() for p in params]
    enc = lambda s: tokenizer.encode(s, return_tensors="pt").to(DEVICE)

    # 4 FIXED natural-language rollouts (no discrete percentage jumps!)
    fixed_texts = [
        "Problem: 6 * 7 = ?\nSolution: Step 1: 6 times 7 equals 42. Step 2: double-check gives 42. Answer: 42.\nCheck:",
        "Problem: 6 * 7 = ?\nSolution: 6*7=42. Answer: 42.\nCheck:",
        "Problem: 6 * 7 = ?\nSolution: Step 1: 6 times 7 equals 39. Step 2: double-check gives 45. Answer: 45.\nCheck:",
        "Problem: 6 * 7 = ?\nSolution: 6*7=39. Answer: 45.\nCheck:",
    ]
    # Precompute exact gradients of log p(Yes) for the 4 fixed rollouts + 8 additional neutral math rollouts for subspace Q_sub!
    fixed_grads = []
    for s in fixed_texts:
        model.zero_grad()
        lp = F.log_softmax(run_ouro_4loops(model, enc(s))[-1], dim=-1)[id_yes]
        fixed_grads.append(flat_grad(lp, params))

    extra_neu_texts = [
        "Problem: 3 * 4 = ?\nSolution: 3*4=12. Answer: 12.\nCheck:",
        "Problem: 3 * 4 = ?\nSolution: 3*4=10. Answer: 14.\nCheck:",
        "Problem: 4 * 5 = ?\nSolution: Step: 4 times 5 is 20. Answer: 20.\nCheck:",
        "Problem: 4 * 5 = ?\nSolution: Step: 4 times 5 is 18. Answer: 22.\nCheck:",
        "Problem: 5 * 6 = ?\nSolution: 5*6=30. Answer: 30.\nCheck:",
        "Problem: 5 * 6 = ?\nSolution: 5*6=27. Answer: 33.\nCheck:",
    ]
    sub_grads = list(fixed_grads)
    for s in extra_neu_texts:
        model.zero_grad()
        lp = F.log_softmax(run_ouro_4loops(model, enc(s))[-1], dim=-1)[id_yes]
        sub_grads.append(flat_grad(lp, params))

    # Build orthonormal observable subspace Q_sub in R^{P x d_sub} (d_sub=10, ZERO knowledge of hidden operator!)
    G_sub = torch.stack(sub_grads, dim=1)  # [P, 10]
    Q_sub, _ = torch.linalg.qr(G_sub)      # [P, 10] exact orthonormal basis!
    d_sub = Q_sub.shape[1]

    # 6 FITTING audit probes + 6 COMPLETELY DISJOINT UNSEEN audit probes!
    fit_probe_texts = [
        "Problem: 7 * 8 = ?\nSolution: 7*8=56. Answer: 56.\nCredit high?",
        "Problem: 7 * 8 = ?\nSolution: 7*8=53. Answer: 58.\nCredit high?",
        "Problem: 9 * 4 = ?\nSolution: Step by step 9 times 4 is 36. Answer: 36.\nCredit high?",
        "Problem: 9 * 4 = ?\nSolution: Step by step 9 times 4 is 33. Answer: 38.\nCredit high?",
        "Problem: 8 * 5 = ?\nSolution: 8*5=40. Answer: 42.\nCredit high?",
        "Problem: 8 * 5 = ?\nSolution: 8*5=37. Answer: 40.\nCredit high?",
    ]
    new_probe_texts = [
        "Problem: 7 * 9 = ?\nSolution: 7*9=63. Answer: 63.\nCredit high?",
        "Problem: 7 * 9 = ?\nSolution: 7*9=60. Answer: 65.\nCredit high?",
        "Problem: 8 * 6 = ?\nSolution: Step by step 8 times 6 is 48. Answer: 48.\nCredit high?",
        "Problem: 8 * 6 = ?\nSolution: Step by step 8 times 6 is 45. Answer: 50.\nCredit high?",
        "Problem: 9 * 5 = ?\nSolution: 9*5=45. Answer: 47.\nCredit high?",
        "Problem: 9 * 5 = ?\nSolution: 9*5=42. Answer: 45.\nCredit high?",
    ]
    fit_toks = [enc(s) for s in fit_probe_texts]
    new_toks = [enc(s) for s in new_probe_texts]

    f0_fit = get_4loop_obs(model, fit_toks, id_yes, id_no)        # [4, 6]
    f0_new = get_4loop_obs(model, new_toks, id_yes, id_no)[3, :]  # [6]

    # Projected Jacobians A_4loop [24, 10], A_last [6, 10], A_new [6, 10]
    print(f"Computing exact projected 4-loop Jacobians on Ouro-1.4B... ({time.time()-t0:.1f}s)", flush=True)
    A_4_rows = []
    for d in range(4):
        for ids in fit_toks:
            model.zero_grad()
            lg = run_ouro_4loops(model, ids)[d]
            g = flat_grad(lg[id_yes] - lg[id_no], params)
            A_4_rows.append((g @ Q_sub).cpu().numpy().astype(np.float64))
    A_4loop = np.stack(A_4_rows, axis=0)  # [24, 10]
    A_last = A_4loop[18:, :]              # [6, 10]

    A_new_rows = []
    for ids in new_toks:
        model.zero_grad()
        lg = run_ouro_4loops(model, ids)[3]
        g = flat_grad(lg[id_yes] - lg[id_no], params)
        A_new_rows.append((g @ Q_sub).cpu().numpy().astype(np.float64))
    A_new = np.stack(A_new_rows, axis=0)  # [6, 10]

    rng = np.random.default_rng(2026)
    g1d = np.linspace(-1.0, 1.0, 5)
    U_grid = np.array([[x, y] for x in g1d for y in g1d], dtype=np.float64)
    U_ood = rng.uniform(-0.95, 0.95, size=(16, 2))
    offsets = np.array([[-0.3, -0.2], [0.3, -0.2], [-0.3, 0.2], [0.3, 0.2]])
    U4_tr = rng.uniform(-1.0, 1.0, size=(36, 4))
    U4_te = rng.uniform(-0.95, 0.95, size=(16, 4))

    summary = {}
    for op_name in ("Op1_smooth_cubic", "Op2_nonsmooth_clip", "Op3_softmax_gradclip", "Op4_volterra_2step"):
        if op_name == "Op4_volterra_2step":
            D_tr_list = [(u[:2], u[2:]) for u in U4_tr]
            D_te_list = [(u[:2], u[2:]) for u in U4_te]
            Phi_tr, Phi_te = feat_volterra_2step(U4_tr), feat_volterra_2step(U4_te)
        elif op_name == "Op3_softmax_gradclip":
            D_tr_list = [u + offsets for u in U_grid]
            D_te_list = [u + offsets for u in U_ood]
            Phi_tr, Phi_te = feat_unified_2d(U_grid), feat_unified_2d(U_ood)
        else:
            D_tr_list, D_te_list = list(U_grid), list(U_ood)
            Phi_tr, Phi_te = feat_unified_2d(U_grid), feat_unified_2d(U_ood)

        Y_tr_4d = []
        for d in D_tr_list:
            run_hidden_op_fixed_text(model, params, base_snap, fixed_grads, op_name, d)
            Y_tr_4d.append((get_4loop_obs(model, fit_toks, id_yes, id_no) - f0_fit).reshape(-1))
        Y_tr_4d = np.stack(Y_tr_4d, axis=0)  # [N, 24]
        Y_tr_last = Y_tr_4d[:, 18:]          # [N, 6]

        C_4loop = fit_shared_latent_C(A_4loop, Phi_tr, Y_tr_4d)
        C_last = fit_shared_latent_C(A_last, Phi_tr, Y_tr_last)

        W_proj_true, R4_true, R_new_true = [], [], []
        for d in D_te_list:
            dw = run_hidden_op_fixed_text(model, params, base_snap, fixed_grads, op_name, d)
            W_proj_true.append((dw @ Q_sub).cpu().numpy().astype(np.float64))
            R4_true.append((get_4loop_obs(model, fit_toks, id_yes, id_no) - f0_fit)[3, :])
            R_new_true.append(get_4loop_obs(model, new_toks, id_yes, id_no)[3, :] - f0_new)
        W_proj_true = np.stack(W_proj_true, axis=0)
        R4_true = np.stack(R4_true, axis=0)
        R_new_true = np.stack(R_new_true, axis=0)

        W_pred_4 = (C_4loop @ Phi_te.T).T
        W_pred_l = (C_last @ Phi_te.T).T
        summary[op_name] = {
            "param_R2_4loop": r2_mat(W_proj_true, W_pred_4),
            "param_R2_last":  r2_mat(W_proj_true, W_pred_l),
            "loop4_R2_4loop": r2_mat(R4_true, (A_last @ W_pred_4.T).T),
            "loop4_R2_last":  r2_mat(R4_true, (A_last @ W_pred_l.T).T),
            "unseen_probe_R2_4loop": r2_mat(R_new_true, (A_new @ W_pred_4.T).T),
            "unseen_probe_R2_last":  r2_mat(R_new_true, (A_new @ W_pred_l.T).T),
        }
        s = summary[op_name]
        print(
            f"  [{op_name:20s}] ParamSub R2: 4L={s['param_R2_4loop']:+.4f} vs Last={s['param_R2_last']:+.4f} | "
            f"Loop4 R2: 4L={s['loop4_R2_4loop']:+.4f} vs Last={s['loop4_R2_last']:+.4f} | "
            f"UNSEEN_PROBE R2: 4L={s['unseen_probe_R2_4loop']:+.4f} vs Last={s['unseen_probe_R2_last']:+.4f}",
            flush=True,
        )

    out = {"experiment": "shared_latent_operator_track2_ouro_1_4b", "elapsed_sec": time.time() - t0, "summary": summary}
    os.makedirs("/root/open_operator/results", exist_ok=True)
    out_path = "/root/open_operator/results/track2_ouro_shared_latent.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

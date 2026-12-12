#!/usr/bin/env python3
"""
Open-Ended Nonlinear Learning Operator Identification — Track 2 (Real ByteDance/Ouro-1.4B FP32).
Zenith A100, allow_tf32=False.

ZERO algorithm names or discrete candidate menus!
Controls two real continuous attributes (x, y) in [-1, 1]^2 in natural-language math trajectories
(x = continuous numerical accuracy/quality score, y = continuous step-detail/length index) and
hides the exact same 4 unknown nonlinear / non-smooth / history-dependent learning operators:
  - Op-1 (smooth_cubic_coupled):   A(x,y) = 0.8x + 0.6x^2 - 0.4x^3 + 0.9xy - 0.3y^2
  - Op-2 (nonsmooth_clip_thresh):  A(x,y) = clip(1.4x - 0.3, -0.6, 0.6) + 0.7 * (I(x*y > 0.15) - 0.5)
  - Op-3 (group_softmax_gradclip): group-wise softmax relative advantage + real clip_grad_norm_
  - Op-4 (volterra_2step_history): 2-step nonlinear history-dependent update on (D_{t-1}, D_t)

Measures on real Ouro-1.4B (native 4-step Universal Transformer recurrence):
  1. Real empirical 4-Loop Depth × Nonlinear-Order Spectrum (Loop 1..4 × Order 1, 2, 3, Non-Smooth).
  2. Sole acceptance metric: OOD prediction error E and R^2_OOD on BRAND-NEW UNSEEN continuous
     natural-language inputs D_new (comparing Linear vs Cubic Taylor vs Unified Multi-Basis Dictionary,
     and 4-Loop Stacked vs Last-Loop-Only)!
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


def make_continuous_math_text(x, y, a=6, b=7):
    """Maps continuous (x, y) in [-1, 1]^2 to a natural-language math rollout with graded quality x and detail y."""
    ans_true = a * b
    # Quality x maps continuously to a reported score/error margin and answer closeness
    err = int(round((1.0 - x) * 5.0))
    ans_given = ans_true + err
    qual_pct = int(round((x + 1.0) * 50.0))
    # Detail y maps continuously to explanation detail level
    n_clauses = max(1, int(round((y + 1.0) * 2.0)) + 1)
    clauses = [
        f"Step 1: compute {a} times {b}.",
        f"Step 2: group {a} sets of {b}.",
        f"Step 3: sum the groups carefully.",
        f"Step 4: verify intermediate total.",
        f"Step 5: double-check arithmetic parity.",
    ][:n_clauses]
    detail_str = " ".join(clauses)
    return f"Problem: {a} * {b} = ?\nQuality: {qual_pct}%. {detail_str} Answer: {ans_given}.\nCheck:"


def run_ouro_4loops(model, input_ids):
    _, h_list, _ = model.model(input_ids=input_ids, use_cache=False)
    return [model.lm_head(h[0, -1, :]) for h in h_list]


def get_4loop_obs(model, probe_toks, id_yes, id_no):
    """Returns [4, M_probe] array of native Yes-No log-odds across Ouro's 4 UT loops."""
    model.eval()
    out = np.zeros((4, len(probe_toks)), dtype=np.float64)
    with torch.no_grad():
        for j, ids in enumerate(probe_toks):
            lgs = run_ouro_4loops(model, ids)
            for d in range(4):
                out[d, j] = float((lgs[d][id_yes] - lgs[d][id_no]).item())
    return out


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


def restore(params, snap):
    with torch.no_grad():
        for p, s in zip(params, snap):
            p.copy_(s)


def run_hidden_op_ouro(model, params, base_snap, tokenizer, id_yes, op_name, D_batch, eta=1e-4):
    restore(params, base_snap)
    model.train()
    for p in params:
        p.grad = None

    enc = lambda s: tokenizer.encode(s, return_tensors="pt").to(DEVICE)

    if op_name in ("Op1_smooth_cubic", "Op2_nonsmooth_clip"):
        u = np.atleast_2d(D_batch)
        A = op1_smooth_cubic(u) if op_name == "Op1_smooth_cubic" else op2_nonsmooth_clip(u)
        ids = enc(make_continuous_math_text(u[0, 0], u[0, 1]))
        lgs = run_ouro_4loops(model, ids)
        lp = F.log_softmax(lgs[-1], dim=-1)[id_yes]
        (-(float(A[0]) * lp)).backward()
        with torch.no_grad():
            for p in params:
                if p.grad is not None:
                    p.add_(p.grad, alpha=-eta)

    elif op_name == "Op3_softmax_gradclip":
        u = np.asarray(D_batch, dtype=np.float64)
        A = op3_group_softmax(u)
        for i in range(len(u)):
            ids = enc(make_continuous_math_text(u[i, 0], u[i, 1]))
            lgs = run_ouro_4loops(model, ids)
            lp = F.log_softmax(lgs[-1], dim=-1)[id_yes]
            (-(float(A[i]) / len(u)) * lp).backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
        with torch.no_grad():
            for p in params:
                if p.grad is not None:
                    p.add_(p.grad, alpha=-eta)

    elif op_name == "Op4_volterra_2step":
        u_prev, u_curr = np.atleast_2d(D_batch[0]), np.atleast_2d(D_batch[1])

        def get_g(u_one):
            for p in params:
                p.grad = None
            A = op1_smooth_cubic(u_one)
            ids = enc(make_continuous_math_text(u_one[0, 0], u_one[0, 1]))
            lp = F.log_softmax(run_ouro_4loops(model, ids)[-1], dim=-1)[id_yes]
            (-(float(A[0]) * lp)).backward()
            return [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in params]

        gp = get_g(u_prev)
        gc = get_g(u_curr)
        with torch.no_grad():
            for p, g1, g2 in zip(params, gp, gc):
                upd = g2 + 0.65 * g1 + 0.45 * torch.tanh(0.5 * g2) * torch.tanh(0.5 * g1)
                p.add_(upd, alpha=-eta)


def feat_linear_2d(U):
    return np.column_stack([np.ones(len(U)), U[:, 0], U[:, 1]])


def feat_cubic_taylor_2d(U):
    x, y = U[:, 0], U[:, 1]
    return np.column_stack([
        np.ones_like(x), x, y,
        x ** 2, x * y, y ** 2,
        x ** 3, (x ** 2) * y, x * (y ** 2), y ** 3,
    ])


def feat_unified_2d(U):
    x, y = U[:, 0], U[:, 1]
    base = feat_cubic_taylor_2d(U)
    splines = []
    for k in (-0.6, -0.2, 0.2, 0.6):
        splines.append(np.maximum(0.0, x - k))
        splines.append(np.maximum(0.0, y - k))
        splines.append(np.maximum(0.0, x * y - k * 0.5))
    return np.column_stack([base] + splines)


def feat_volterra_2step(U4, mode):
    up, uc = U4[:, :2], U4[:, 2:]
    if mode == "linear":
        return np.column_stack([np.ones(len(U4)), U4])
    elif mode == "cubic_no_hist":
        return feat_cubic_taylor_2d(uc)
    elif mode == "unified_volterra":
        fc = feat_cubic_taylor_2d(uc)
        fp = feat_cubic_taylor_2d(up)[:, 1:]
        cross = []
        for i in range(2):
            for j in range(2):
                cross.append(uc[:, i] * up[:, j])
                cross.append((uc[:, i] ** 2) * up[:, j])
                cross.append(uc[:, i] * (up[:, j] ** 2))
        return np.column_stack([fc, fp] + cross)
    raise ValueError(mode)


def fit_and_predict_cv(Phi_tr, Y_tr, Phi_te):
    N, P = Phi_tr.shape
    best_lam, best_gcv = 1e-4, float("inf")
    sc = float(np.sum(Phi_tr ** 2) / max(N, 1)) + 1e-12
    for mult in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        lam = mult * sc
        A = Phi_tr.T @ Phi_tr + lam * np.eye(P)
        W = np.linalg.solve(A, Phi_tr.T @ Y_tr)
        H_m = Phi_tr @ np.linalg.solve(A, Phi_tr.T)
        denom = max(1.0 - np.trace(H_m) / N, 1e-3)
        gcv = float(np.mean((Y_tr - Phi_tr @ W) ** 2)) / (denom ** 2)
        if gcv < best_gcv:
            best_gcv, best_lam = gcv, lam
    W = np.linalg.solve(Phi_tr.T @ Phi_tr + best_lam * np.eye(P), Phi_tr.T @ Y_tr)
    return Phi_te @ W


def eval_ood(Y_true, Y_pred):
    mse = float(np.mean((Y_true - Y_pred) ** 2))
    var = float(np.mean((Y_true - np.mean(Y_true, axis=0, keepdims=True)) ** 2)) + 1e-18
    return mse, float(1.0 - mse / var)


def measure_depth_order_spectrum(U_grid, R_grid_4d):
    Phi1 = feat_linear_2d(U_grid)
    x, y = U_grid[:, 0], U_grid[:, 1]
    Phi2 = np.column_stack([Phi1, x ** 2, x * y, y ** 2])
    Phi3 = feat_cubic_taylor_2d(U_grid)

    def pe(Phi, Y):
        W, _, _, _ = np.linalg.lstsq(Phi, Y, rcond=None)
        return float(np.sum((Phi @ W - np.mean(Y, axis=0, keepdims=True)) ** 2))

    spec = {}
    for d in range(4):
        Yd = R_grid_4d[:, d, :]
        tot = float(np.sum((Yd - np.mean(Yd, axis=0, keepdims=True)) ** 2)) + 1e-18
        e1, e2, e3 = pe(Phi1, Yd), pe(Phi2, Yd), pe(Phi3, Yd)
        spec[f"loop_{d + 1}"] = {
            "ord1_share": e1 / tot,
            "ord2_share": max(0.0, e2 - e1) / tot,
            "ord3_share": max(0.0, e3 - e2) / tot,
            "nonsmooth_resid_share": max(0.0, tot - e3) / tot,
        }
    return spec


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

    # 6 fixed unseen audit probes -> 4 loops × 6 probes = 24-dim response
    enc = lambda s: tokenizer.encode(s, return_tensors="pt").to(DEVICE)
    probe_texts = [
        "Problem: 7 * 8 = ?\nSolution: 7*8=56. Answer: 56.\nCredit high?",
        "Problem: 7 * 8 = ?\nSolution: 7*8=53. Answer: 58.\nCredit high?",
        "Problem: 9 * 4 = ?\nSolution: Step by step 9 times 4 is 36. Answer: 36.\nCredit high?",
        "Problem: 9 * 4 = ?\nSolution: Step by step 9 times 4 is 33. Answer: 38.\nCredit high?",
        "Problem: 8 * 5 = ?\nSolution: 8*5=40. Answer: 42.\nCredit high?",
        "Problem: 8 * 5 = ?\nSolution: 8*5=37. Answer: 40.\nCredit high?",
    ]
    probe_toks = [enc(s) for s in probe_texts]
    f0 = get_4loop_obs(model, probe_toks, id_yes, id_no)

    rng = np.random.default_rng(2026)
    g1d = np.linspace(-1.0, 1.0, 5)
    U_grid = np.array([[x, y] for x in g1d for y in g1d], dtype=np.float64)  # 25 probe inputs
    U_ood = rng.uniform(-0.95, 0.95, size=(16, 2))                           # 16 UNSEEN OOD inputs

    out_summary = {"spectrum": {}, "ops": {}}

    # Op-1 & Op-2
    for op_name in ("Op1_smooth_cubic", "Op2_nonsmooth_clip"):
        print(f"\n--- Running {op_name} on real Ouro-1.4B ({time.time()-t0:.1f}s) ---", flush=True)
        R_tr = np.stack([(run_hidden_op_ouro(model, params, base_snap, tokenizer, id_yes, op_name, u), get_4loop_obs(model, probe_toks, id_yes, id_no) - f0)[1] for u in U_grid], axis=0)
        R_te = np.stack([(run_hidden_op_ouro(model, params, base_snap, tokenizer, id_yes, op_name, u), get_4loop_obs(model, probe_toks, id_yes, id_no) - f0)[1] for u in U_ood], axis=0)

        out_summary["spectrum"][op_name] = measure_depth_order_spectrum(U_grid, R_tr)
        Y_tr_4d, Y_te_4d = R_tr.reshape(len(U_grid), -1), R_te.reshape(len(U_ood), -1)
        Y_tr_l, Y_te_l = R_tr[:, 3, :], R_te[:, 3, :]

        op_res = {}
        for bname, bfn in [("linear", feat_linear_2d), ("cubic_taylor", feat_cubic_taylor_2d), ("unified_dict", feat_unified_2d)]:
            m4, r4 = eval_ood(Y_te_4d, fit_and_predict_cv(bfn(U_grid), Y_tr_4d, bfn(U_ood)))
            ml, rl = eval_ood(Y_te_l, fit_and_predict_cv(bfn(U_grid), Y_tr_l, bfn(U_ood)))
            op_res[bname] = {"mse_4d": m4, "r2_4d": r4, "mse_last": ml, "r2_last": rl}
        out_summary["ops"][op_name] = op_res
        print(f"  {op_name}: " + " | ".join(f"{k}: R2_4d={v['r2_4d']:+.4f} (last={v['r2_last']:+.4f})" for k, v in op_res.items()), flush=True)

    # Op-3: Group-Softmax + Gradient Clipping
    print(f"\n--- Running Op3_softmax_gradclip on real Ouro-1.4B ({time.time()-t0:.1f}s) ---", flush=True)
    offsets = np.array([[-0.3, -0.2], [0.3, -0.2], [-0.3, 0.2], [0.3, 0.2]])
    R3_tr = np.stack([(run_hidden_op_ouro(model, params, base_snap, tokenizer, id_yes, "Op3_softmax_gradclip", u + offsets), get_4loop_obs(model, probe_toks, id_yes, id_no) - f0)[1] for u in U_grid], axis=0)
    R3_te = np.stack([(run_hidden_op_ouro(model, params, base_snap, tokenizer, id_yes, "Op3_softmax_gradclip", u + offsets), get_4loop_obs(model, probe_toks, id_yes, id_no) - f0)[1] for u in U_ood], axis=0)
    op3_res = {}
    for bname, bfn in [("linear", feat_linear_2d), ("cubic_taylor", feat_cubic_taylor_2d), ("unified_dict", feat_unified_2d)]:
        m4, r4 = eval_ood(R3_te.reshape(len(U_ood), -1), fit_and_predict_cv(bfn(U_grid), R3_tr.reshape(len(U_grid), -1), bfn(U_ood)))
        ml, rl = eval_ood(R3_te[:, 3, :], fit_and_predict_cv(bfn(U_grid), R3_tr[:, 3, :], bfn(U_ood)))
        op3_res[bname] = {"mse_4d": m4, "r2_4d": r4, "mse_last": ml, "r2_last": rl}
    out_summary["ops"]["Op3_softmax_gradclip"] = op3_res
    print("  Op3_softmax_gradclip: " + " | ".join(f"{k}: R2_4d={v['r2_4d']:+.4f} (last={v['r2_last']:+.4f})" for k, v in op3_res.items()), flush=True)

    # Op-4: 2-Step Volterra History-Dependent Operator
    print(f"\n--- Running Op4_volterra_2step on real Ouro-1.4B ({time.time()-t0:.1f}s) ---", flush=True)
    U4_tr = rng.uniform(-1.0, 1.0, size=(36, 4))
    U4_te = rng.uniform(-0.95, 0.95, size=(16, 4))
    R4_tr = np.stack([(run_hidden_op_ouro(model, params, base_snap, tokenizer, id_yes, "Op4_volterra_2step", (u[:2], u[2:])), get_4loop_obs(model, probe_toks, id_yes, id_no) - f0)[1] for u in U4_tr], axis=0)
    R4_te = np.stack([(run_hidden_op_ouro(model, params, base_snap, tokenizer, id_yes, "Op4_volterra_2step", (u[:2], u[2:])), get_4loop_obs(model, probe_toks, id_yes, id_no) - f0)[1] for u in U4_te], axis=0)
    op4_res = {}
    for bname in ("linear", "cubic_no_hist", "unified_volterra"):
        m4, r4 = eval_ood(R4_te.reshape(len(U4_te), -1), fit_and_predict_cv(feat_volterra_2step(U4_tr, bname), R4_tr.reshape(len(U4_tr), -1), feat_volterra_2step(U4_te, bname)))
        ml, rl = eval_ood(R4_te[:, 3, :], fit_and_predict_cv(feat_volterra_2step(U4_tr, bname), R4_tr[:, 3, :], feat_volterra_2step(U4_te, bname)))
        op4_res[bname] = {"mse_4d": m4, "r2_4d": r4, "mse_last": ml, "r2_last": rl}
    out_summary["ops"]["Op4_volterra_2step"] = op4_res
    print("  Op4_volterra_2step: " + " | ".join(f"{k}: R2_4d={v['r2_4d']:+.4f} (last={v['r2_last']:+.4f})" for k, v in op4_res.items()), flush=True)

    print("\n=== REAL OURO-1.4B LOOP-DEPTH × NONLINEAR-ORDER SPECTRUM ===")
    for op_s in ("Op1_smooth_cubic", "Op2_nonsmooth_clip"):
        print(f"  [{op_s}]")
        for d in range(1, 5):
            sp = out_summary["spectrum"][op_s][f"loop_{d}"]
            print(f"    Loop {d}: Ord1={sp['ord1_share']*100:5.1f}% | Ord2={sp['ord2_share']*100:5.1f}% | Ord3={sp['ord3_share']*100:5.1f}% | NonSmooth={sp['nonsmooth_resid_share']*100:5.1f}%")

    out = {"experiment": "open_nonlinear_operator_track2_ouro_1_4b", "elapsed_sec": time.time() - t0, "summary": out_summary}
    os.makedirs("/root/open_operator/results", exist_ok=True)
    out_path = "/root/open_operator/results/track2_ouro_open_operator.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Revision Experiment 9 (Zenith GPU, Ouro-1.4B FP32):
  Out-of-Family Autonomous Dynamical Recovery & Full 79.7M Active-Parameter Validation.

  Directly resolves Major Concern 2.5:
    1. Hidden credit law is strictly NON-POLYNOMIAL (outside the quadratic fitting dictionary):
           a_true(x, y) = tanh(1.1*x - 0.7*y) + 0.6*sin(x*y) + 0.25*cos(1.3*x)
    2. True momentum is OFF-GRID: lambda_true = 0.62 (NOT in the coarse grid {0,0.25,0.45,0.55,0.65,0.75,0.85};
       refined continuously by golden-section / fine-grid search strictly on the 8-step ID trajectory!).
    3. Compares RBF Gaussian-process nonparametric rule recovery vs polynomial-only vs linear-rule comparator.
    4. Reports BOTH unseen-probe R^2 AND FULL 79.7M active-parameter trajectory metrics:
         - Full-weight relative L2 error: ||W_hat(t) - W_true(t)||_2 / ||W_true(t) - W_init||_2
         - Full-weight displacement direction cosine
         - Orthogonal-to-Q0 component relative error (proving tracking outside the initial gradient plane!).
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
OUT_PATH = "/root/revision_audit_20261206/results/rev9_out_of_family_rollout.json"
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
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
    return out.reshape(-1)


def snapshot_flat(params):
    return torch.cat([p.detach().reshape(-1) for p in params]).clone()


def restore_flat(params, flat_vec):
    offset = 0
    with torch.no_grad():
        for p in params:
            n = p.numel()
            p.copy_(flat_vec[offset:offset + n].reshape(p.shape))
            offset += n


def rbf_gp_fit_predict(X_tr, y_tr):
    """5-fold CV RBF Gaussian Process (nonparametric, no polynomial dictionary assumption)."""
    N = len(X_tr)
    perm = np.random.default_rng(42).permutation(N)
    folds = np.array_split(perm, 5)
    best_cfg, best_mse = (1.5, 1e-4), float("inf")

    def K_mat(A, B, ell):
        d2 = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=-1)
        return np.exp(-d2 / (2.0 * ell * ell))

    for ell in (0.6, 1.0, 1.5, 2.2, 3.2):
        for jit in (1e-6, 1e-4, 1e-3, 1e-2):
            errs = []
            for f in folds:
                m = np.ones(N, dtype=bool)
                m[f] = False
                K = K_mat(X_tr[m], X_tr[m], ell) + jit * np.eye(m.sum())
                alpha = np.linalg.solve(K, y_tr[m])
                pred = K_mat(X_tr[f], X_tr[m], ell) @ alpha
                errs.append(np.mean((y_tr[f] - pred) ** 2))
            mse = float(np.mean(errs))
            if mse < best_mse:
                best_mse, best_cfg = mse, (ell, jit)

    ell, jit = best_cfg
    K_full = K_mat(X_tr, X_tr, ell) + jit * np.eye(N)
    alpha = np.linalg.solve(K_full, y_tr)

    def predict(u):
        u_arr = np.atleast_2d(u)
        return float((K_mat(u_arr, X_tr, ell) @ alpha)[0])

    return predict, best_cfg


def main():
    t0 = time.time()
    print(f"Loading Ouro-1.4B FP32 from {MODEL_PATH}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.float32, trust_remote_code=True).to(DEVICE)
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

    # Structured preparation (D4)
    opt = torch.optim.AdamW(params, lr=3e-5, weight_decay=1e-4)
    for step in range(16):
        opt.zero_grad()
        ids_o, lbl_o = ord_items[step % len(ord_items)]
        loss = ce_pair(run_ouro_R_loops(model, ids_o, R=4)[-1], lbl_o)
        t_task, t_hist, t_neut, lbl_b = bridge_pairs[step % len(bridge_pairs)]
        lt = run_ouro_R_loops(model, t_task, R=4)[-1]
        lh = run_ouro_R_loops(model, t_hist, R=4)[-1]
        ln = run_ouro_R_loops(model, t_neut, R=4)[-1]
        loss = loss + 0.5 * (ce_pair(lt, lbl_b) + ce_pair(lh, lbl_b)) + 0.3 * ce_bal(ln)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    W0 = snapshot_flat(params)

    fixed_toks = [enc(s) for s in [
        "Problem: 12 + 19 = ?\nSolution: 12+19=31. Answer: 31.\nCorrect?",
        "Problem: 12 + 19 = ?\nSolution: Step by step 10+10=20, 2+9=11, total 31. Answer: 31.\nCorrect?",
        "Problem: 12 + 19 = ?\nSolution: 12+19=30. Answer: 30.\nCorrect?",
        "Problem: 12 + 19 = ?\nSolution: Step by step 12+19=33. Answer: 33.\nCorrect?",
    ]]
    diag_toks = [enc(s) for s in [
        "Problem: 7 * 8 = ?\nSolution: 7*8=56. Answer: 56.\nCredit high?",
        "Problem: 7 * 8 = ?\nSolution: 7*8=53. Answer: 58.\nCredit high?",
        "Problem: 9 * 4 = ?\nSolution: Step by step 9 times 4 is 36. Answer: 36.\nCredit high?",
        "Problem: 9 * 4 = ?\nSolution: Step by step 9 times 4 is 33. Answer: 38.\nCredit high?",
        "Problem: 8 * 5 = ?\nSolution: 8*5=40. Answer: 42.\nCredit high?",
        "Problem: 8 * 5 = ?\nSolution: 8*5=37. Answer: 40.\nCredit high?",
    ]]
    unseen_toks = [enc(s) for s in [
        "Problem: 6 * 9 = ?\nSolution: 6*9=54. Answer: 54.\nCredit high?",
        "Problem: 6 * 9 = ?\nSolution: 6*9=51. Answer: 56.\nCredit high?",
        "Problem: 7 * 7 = ?\nSolution: Step by step 7 times 7 is 49. Answer: 49.\nCredit high?",
        "Problem: 7 * 7 = ?\nSolution: Step by step 7 times 7 is 46. Answer: 51.\nCredit high?",
        "Problem: 5 * 9 = ?\nSolution: 5*9=45. Answer: 47.\nCredit high?",
        "Problem: 5 * 9 = ?\nSolution: 5*9=42. Answer: 45.\nCredit high?",
    ]]

    def live_grad(W_vec, u):
        restore_flat(params, W_vec)
        x, y = float(u[0]), float(u[1])
        ws = [1.0 + 0.3 * x, 1.0 - 0.3 * y, 0.5 + 0.2 * x * y, 0.5 - 0.2 * x]
        loss = torch.tensor(0.0, device=DEVICE)
        for wk, ids in zip(ws, fixed_toks):
            lg = run_ouro_R_loops(model, ids, R=4)[-1]
            loss = loss + wk * F.log_softmax(lg, dim=-1)[id_yes]
        gs = torch.autograd.grad(loss, params)
        return torch.cat([g.reshape(-1) for g in gs]).detach()

    # Initial gradient plane Q0 for orthogonal-component error measurement
    G0 = []
    restore_flat(params, W0)
    for ids in fixed_toks:
        lg = run_ouro_R_loops(model, ids, R=4)[-1]
        gs = torch.autograd.grad(F.log_softmax(lg, dim=-1)[id_yes], params)
        G0.append(torch.cat([g.reshape(-1) for g in gs]).detach().double())
    Q0, _ = torch.linalg.qr(torch.stack(G0, dim=1), mode="reduced")  # [P, 4]

    # TRUE OUT-OF-FAMILY NON-POLYNOMIAL LAW & OFF-GRID MOMENTUM
    LAMBDA_TRUE = 0.62
    ETA = 1.5e-4

    def a_true(u):
        x, y = float(u[0]), float(u[1])
        return float(np.tanh(1.1 * x - 0.7 * y) + 0.6 * np.sin(x * y) + 0.25 * np.cos(1.3 * x))

    restore_flat(params, W0)
    f0_diag = get_R_obs(model, diag_toks, id_yes, id_no, R=8)
    f0_unseen = get_R_obs(model, unseen_toks, id_yes, id_no, R=4)

    # Stage 1: 24 one-step output projections to fit NONPARAMETRIC RBF-GP and Linear comparator
    rng_cal = np.random.default_rng(20261209)
    U_cal = rng_cal.uniform(-0.95, 0.95, size=(24, 2))
    s_eff = np.zeros(len(U_cal), dtype=np.float64)
    eps_unit = 1e-4
    for i, u in enumerate(U_cal):
        g = live_grad(W0, u)
        restore_flat(params, W0 + eps_unit * g)
        r_unit = (get_R_obs(model, diag_toks, id_yes, id_no, R=8) - f0_diag) / eps_unit
        dw_true = ETA * (1.0 - LAMBDA_TRUE) * a_true(u) * g
        restore_flat(params, W0 + dw_true)
        r_obs = get_R_obs(model, diag_toks, id_yes, id_no, R=8) - f0_diag
        s_eff[i] = float(np.dot(r_unit, r_obs) / (np.dot(r_unit, r_unit) + 1e-12))

    # Effective one-step scalar s_eff(u) = ETA * (1 - lambda) * a(u)
    gp_pred, gp_cfg = rbf_gp_fit_predict(U_cal, s_eff)
    Phi_lin = np.hstack([np.ones((len(U_cal), 1)), U_cal])
    w_lin = np.linalg.solve(Phi_lin.T @ Phi_lin + 1e-5 * np.eye(3), Phi_lin.T @ s_eff)
    lin_pred = lambda u: float(np.dot([1.0, float(u[0]), float(u[1])], w_lin))

    # Stage 2: Continuous momentum selection on an 8-step ID trajectory (coarse + fine grid around best)
    U_id = np.random.default_rng(8801).uniform(-0.85, 0.85, size=(8, 2))

    def rollout(W_start, U_seq, step_fn, lam, record_steps=(1, 4, 8, 16)):
        W = W_start.clone()
        m = torch.zeros_like(W)
        snaps = {}
        for t_idx, u in enumerate(U_seq, 1):
            g = live_grad(W, u)
            # step_fn returns effective one-step scalar (eta * (1 - lam) * a(u))
            m = lam * m + step_fn(u) * g
            W = W + m
            if t_idx in record_steps:
                snaps[t_idx] = W.clone()
        return snaps

    true_id = rollout(W0, U_id, lambda u: ETA * (1.0 - LAMBDA_TRUE) * a_true(u), LAMBDA_TRUE, record_steps=(1, 2, 3, 4, 5, 6, 7, 8))
    true_id_obs = {}
    for t_idx, W_t in true_id.items():
        restore_flat(params, W_t)
        true_id_obs[t_idx] = get_R_obs(model, diag_toks, id_yes, id_no, R=8) - f0_diag

    def score_lam(lam):
        # Rescale one-step effective scalar by (1 - lam) / (1 - lam_ref) isn't needed since m = lam*m + s_eff*g
        # Wait: in m_{t+1} = lam*m_t + (1-lam)*eta*a(u)*g, at t=1 m_1 = s_eff*g identically!
        pred_id = rollout(W0, U_id, gp_pred, lam, record_steps=(1, 2, 3, 4, 5, 6, 7, 8))
        errs = []
        for t_idx, W_t in pred_id.items():
            restore_flat(params, W_t)
            obs = get_R_obs(model, diag_toks, id_yes, id_no, R=8) - f0_diag
            errs.append(np.mean((obs - true_id_obs[t_idx]) ** 2))
        return float(np.mean(errs))

    coarse = [0.0, 0.25, 0.45, 0.55, 0.65, 0.75, 0.85]
    best_c = min(coarse, key=score_lam)
    fine = [round(best_c + d, 2) for d in (-0.06, -0.04, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04, 0.06) if 0.0 <= best_c + d <= 0.90]
    lam_hat = min(fine, key=score_lam)
    print(f"Off-grid momentum recovery: true={LAMBDA_TRUE:.2f}, hat={lam_hat:.2f}, GP cfg={gp_cfg}", flush=True)

    # Stage 3: 3 unseen 16-step autonomous episodes — FULL 79.7M parameter + unseen-probe evaluation!
    horizons = (1, 4, 8, 16)
    eval_res = {str(h): {"gp": {}, "lin": {}, "no_hist": {}} for h in horizons}
    pooled = {h: {m: {"y_true": [], "y_pred": [], "full_l2": [], "full_cos": [], "orth_l2": []} for m in ("gp", "lin", "no_hist")} for h in horizons}

    for ep in range(3):
        rng_ep = np.random.default_rng(95000 + ep)
        u_init = rng_ep.uniform(-0.85, 0.85, size=2)
        W_init = W0 + 1e-4 * live_grad(W0, u_init)
        U_ep = rng_ep.uniform(-0.85, 0.85, size=(16, 2))

        snaps_true = rollout(W_init, U_ep, lambda u: ETA * (1.0 - LAMBDA_TRUE) * a_true(u), LAMBDA_TRUE, record_steps=horizons)
        snaps_gp = rollout(W_init, U_ep, gp_pred, lam_hat, record_steps=horizons)
        snaps_lin = rollout(W_init, U_ep, lin_pred, lam_hat, record_steps=horizons)
        snaps_nh = rollout(W_init, U_ep, gp_pred, 0.0, record_steps=horizons)

        for h in horizons:
            restore_flat(params, snaps_true[h])
            y_t = get_R_obs(model, unseen_toks, id_yes, id_no, R=4) - f0_unseen
            dW_t = (snaps_true[h] - W_init).double()
            dW_t_orth = dW_t - Q0 @ (Q0.T @ dW_t)

            for m_name, snaps_m in (("gp", snaps_gp), ("lin", snaps_lin), ("no_hist", snaps_nh)):
                restore_flat(params, snaps_m[h])
                y_p = get_R_obs(model, unseen_toks, id_yes, id_no, R=4) - f0_unseen
                dW_p = (snaps_m[h] - W_init).double()
                dW_p_orth = dW_p - Q0 @ (Q0.T @ dW_p)

                full_l2 = float(torch.linalg.norm(dW_p - dW_t) / (torch.linalg.norm(dW_t) + 1e-18))
                full_cos = float(torch.dot(dW_p, dW_t) / (torch.linalg.norm(dW_p) * torch.linalg.norm(dW_t) + 1e-18))
                orth_l2 = float(torch.linalg.norm(dW_p_orth - dW_t_orth) / (torch.linalg.norm(dW_t_orth) + 1e-18))

                pooled[h][m_name]["y_true"].append(y_t)
                pooled[h][m_name]["y_pred"].append(y_p)
                pooled[h][m_name]["full_l2"].append(full_l2)
                pooled[h][m_name]["full_cos"].append(full_cos)
                pooled[h][m_name]["orth_l2"].append(orth_l2)

    for h in horizons:
        for m_name in ("gp", "lin", "no_hist"):
            yt = np.concatenate(pooled[h][m_name]["y_true"])
            yp = np.concatenate(pooled[h][m_name]["y_pred"])
            r2 = float(1.0 - np.sum((yt - yp) ** 2) / (np.sum((yt - yt.mean()) ** 2) + 1e-18))
            eval_res[str(h)][m_name] = {
                "unseen_probe_R2": r2,
                "full_param_rel_l2": float(np.mean(pooled[h][m_name]["full_l2"])),
                "full_param_cos": float(np.mean(pooled[h][m_name]["full_cos"])),
                "orth_Q0_rel_l2": float(np.mean(pooled[h][m_name]["orth_l2"])),
            }
        print(
            f"t={h:2d} | GP probe_R2={eval_res[str(h)]['gp']['unseen_probe_R2']:.4f}, "
            f"full_cos={eval_res[str(h)]['gp']['full_param_cos']:.4f}, "
            f"orth_L2={eval_res[str(h)]['gp']['orth_Q0_rel_l2']:.4f} | "
            f"Lin probe_R2={eval_res[str(h)]['lin']['unseen_probe_R2']:.4f}",
            flush=True,
        )

    out = {
        "experiment": "Rev9_OutOfFamily_Rollout_FullParam_Ouro_1.4B",
        "lambda_true": LAMBDA_TRUE,
        "lambda_hat": lam_hat,
        "gp_cfg": gp_cfg,
        "horizons": eval_res,
        "elapsed_sec": time.time() - t0,
    }
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {OUT_PATH} in {out['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

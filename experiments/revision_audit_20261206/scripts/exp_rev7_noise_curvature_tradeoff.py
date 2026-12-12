#!/usr/bin/env python3
"""
Revision Experiment 7 (Zenith GPU, Ouro-1.4B FP32):
  Curvature Suppression vs. Observation Noise & Logit-Quantization Phase Diagram.

  Directly tests the exact finite-displacement error decomposition:
      y = A z + R_nl(z) + eps   ==>   z_hat - z = A^+ R_nl(z) + A^+ eps

  Compares W0_untouched, D0_plain (task-only), and D4_prospective (structured) across:
    1. Finite displacement scales alpha in {0.25, 0.5, 1.0, 2.0, 4.0} (x baseline RMS 0.015)
    2. Additive observation noise std sigma_eps in {0, 1e-4, 1e-3, 5e-3, 1e-2, 5e-2}
       (averaged over 50 Monte Carlo draws per grid cell)
    3. Realistic API logit quantization: FP32, BF16, FP16, and 2-decimal rounded logits

  Saves full phase-diagram JSON to /root/revision_audit_20261206/results/rev7_noise_curvature_tradeoff.json.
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
OUT_PATH = "/root/revision_audit_20261206/results/rev7_noise_curvature_tradeoff.json"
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
    """Compute exact 48 x k response matrix A = J Q_basis."""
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


def fit_svd_ridge(Y_tr, A, Phi_tr, Phi_te, mus=(1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)):
    """5-fold CV SVD ridge regression matching Table 1 protocol."""
    Ua, sa, Vta = np.linalg.svd(A, full_matrices=False)
    Up, sp, Vtp = np.linalg.svd(Phi_tr, full_matrices=False)
    smax_a, smax_p = float(sa[0]), float(sp[0])
    N = Y_tr.shape[0]
    rng = np.random.default_rng(42)
    perm = rng.permutation(N)
    folds = np.array_split(perm, 5)

    def solve(Y_f, Phi_f, lam):
        Upf, spf, Vtpf = np.linalg.svd(Phi_f, full_matrices=False)
        M = Upf.T @ Y_f @ Ua  # [r_p, r_a]
        denom = (spf[:, None] ** 2) * (sa[None, :] ** 2) + lam
        S_filt = (spf[:, None] * sa[None, :]) / denom
        C_hat = Vta.T @ (S_filt * M).T @ Vtpf  # [k, p]
        return C_hat

    best_mu, best_mse = mus[0], float("inf")
    for mu in mus:
        lam = mu * (smax_a ** 2) * (smax_p ** 2)
        errs = []
        for f in folds:
            mask = np.ones(N, dtype=bool)
            mask[f] = False
            C_f = solve(Y_tr[mask], Phi_tr[mask], lam)
            Y_pred = Phi_tr[f] @ C_f.T @ A.T
            errs.append(np.mean((Y_tr[f] - Y_pred) ** 2))
        mse = float(np.mean(errs))
        if mse < best_mse:
            best_mse, best_mu = mse, mu

    C_best = solve(Y_tr, Phi_tr, best_mu * (smax_a ** 2) * (smax_p ** 2))
    Z_hat = Phi_te @ C_best.T
    return Z_hat, best_mu


def eval_metrics(Z_true, Z_hat):
    num = float(np.sum((Z_true - Z_hat) ** 2))
    den = float(np.sum((Z_true - Z_true.mean(axis=0, keepdims=True)) ** 2)) + 1e-18
    r2 = 1.0 - num / den
    rel_l2 = float(np.mean(np.linalg.norm(Z_true - Z_hat, axis=1)) / (np.mean(np.linalg.norm(Z_true, axis=1)) + 1e-18))
    return r2, rel_l2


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

    # Build common task-only source basis Q_src
    snaps = {r: prepare(r) for r in ("W0_untouched", "D0_plain", "D4_prospective")}
    restore(params, snaps["D0_plain"])
    G = []
    for txt in fixed_texts:
        lg = run_ouro_R_loops(model, enc(txt), R=4)[-1]
        lp = F.log_softmax(lg, dim=-1)[id_yes]
        G.append(flat_grad(lp, params).double())
    Q_src, _ = torch.linalg.qr(torch.stack(G, dim=1), mode="reduced")  # [P, 4]

    # Calibration grid (5x5) and held-out off-grid controls (12)
    gx = np.linspace(-0.9, 0.9, 5)
    u_tr = np.array([[x, y] for x in gx for y in gx], dtype=np.float64)
    u_te = np.random.default_rng(2026).uniform(-0.85, 0.85, size=(12, 2))
    Z_tr_raw = cubic_coeffs(u_tr)
    Z_te_raw = cubic_coeffs(u_te)
    rms = float(np.sqrt(np.mean(np.sum(Z_tr_raw ** 2, axis=1))))
    Phi_tr = cubic_features(u_tr)
    Phi_te = cubic_features(u_te)

    scales = [0.25, 0.5, 1.0, 2.0, 4.0]
    noise_stds = [0.0, 1e-4, 1e-3, 5e-3, 1e-2, 5e-2]
    quant_modes = ["fp32", "bf16", "fp16", "round_2dec"]

    results = {"experiment": "Rev7_Noise_Curvature_Tradeoff_Ouro_1.4B", "scales": scales, "noise_stds": noise_stds, "arms": {}}

    def apply_delta(snap, dw_flat):
        offset = 0
        with torch.no_grad():
            for p, s in zip(params, snap):
                n = p.numel()
                p.copy_(s + dw_flat[offset:offset + n].reshape(p.shape).to(p.dtype))
                offset += n

    for arm_name, arm_snap in snaps.items():
        restore(params, arm_snap)
        f0 = get_R_obs(model, diag_toks, id_yes, id_no, R=8)
        A = compute_A(model, params, Q_src, diag_toks, id_yes, id_no, R=8)
        svals = np.linalg.svd(A, compute_uv=False)
        arm_res = {
            "sigma_min": float(svals[-1]),
            "sigma_max": float(svals[0]),
            "kappa": float(svals[0] / svals[-1]),
            "by_scale": {},
        }

        for alpha in scales:
            Z_tr = Z_tr_raw * (0.015 * alpha / rms)
            Z_te = Z_te_raw * (0.015 * alpha / rms)
            Y_tr = np.zeros((len(Z_tr), len(f0)), dtype=np.float64)
            for i in range(len(Z_tr)):
                dw = Q_src @ torch.tensor(Z_tr[i], dtype=torch.float64, device=DEVICE)
                apply_delta(arm_snap, dw)
                Y_tr[i] = get_R_obs(model, diag_toks, id_yes, id_no, R=8) - f0
            restore(params, arm_snap)

            R_nl = Y_tr - Z_tr @ A.T
            nl_frob = float(np.linalg.norm(R_nl, "fro"))
            lin_frob = float(np.linalg.norm(Z_tr @ A.T, "fro"))

            scale_entry = {
                "nl_rem_frob": nl_frob,
                "rel_nl_rem": nl_frob / (lin_frob + 1e-18),
                "eff_inv_bound": nl_frob / float(svals[-1]),
                "by_noise": {},
                "by_quant": {},
            }

            # 1. Sweep additive observation noise (50 MC draws for sigma > 0)
            rng_mc = np.random.default_rng(1000 + int(alpha * 100))
            for sig in noise_stds:
                n_mc = 1 if sig == 0.0 else 50
                r2s, l2s = [], []
                for _ in range(n_mc):
                    Y_noisy = Y_tr + (rng_mc.normal(0.0, sig, size=Y_tr.shape) if sig > 0 else 0.0)
                    Z_hat, _ = fit_svd_ridge(Y_noisy, A, Phi_tr, Phi_te)
                    r2, l2 = eval_metrics(Z_te, Z_hat)
                    r2s.append(r2)
                    l2s.append(l2)
                scale_entry["by_noise"][str(sig)] = {
                    "r2_mean": float(np.mean(r2s)),
                    "r2_std": float(np.std(r2s)),
                    "rel_l2_mean": float(np.mean(l2s)),
                    "rel_l2_std": float(np.std(l2s)),
                }

            # 2. Realistic API logit quantization
            for qm in quant_modes:
                if qm == "fp32":
                    Yq = Y_tr
                elif qm == "bf16":
                    t_f0 = torch.tensor(f0, dtype=torch.bfloat16).double().numpy()
                    t_f1 = torch.tensor(Y_tr + f0, dtype=torch.bfloat16).double().numpy()
                    Yq = t_f1 - t_f0
                elif qm == "fp16":
                    t_f0 = torch.tensor(f0, dtype=torch.float16).double().numpy()
                    t_f1 = torch.tensor(Y_tr + f0, dtype=torch.float16).double().numpy()
                    Yq = t_f1 - t_f0
                else:
                    Yq = np.round(Y_tr + f0, 2) - np.round(f0, 2)
                Z_hat, _ = fit_svd_ridge(Yq, A, Phi_tr, Phi_te)
                r2, l2 = eval_metrics(Z_te, Z_hat)
                scale_entry["by_quant"][qm] = {"r2": r2, "rel_l2": l2}

            arm_res["by_scale"][str(alpha)] = scale_entry
            print(
                f"{arm_name:15s} | alpha={alpha:4.2f} | ||R_nl||={nl_frob:6.3f} | "
                f"R2(sig=0)={scale_entry['by_noise']['0.0']['r2_mean']:.4f} | "
                f"R2(sig=1e-2)={scale_entry['by_noise']['0.01']['r2_mean']:.4f} | "
                f"R2(bf16)={scale_entry['by_quant']['bf16']['r2']:.4f}",
                flush=True,
            )

        results["arms"][arm_name] = arm_res

    results["elapsed_sec"] = time.time() - t0
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {OUT_PATH} in {results['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

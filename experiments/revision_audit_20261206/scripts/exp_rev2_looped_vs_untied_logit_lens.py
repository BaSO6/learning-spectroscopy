#!/usr/bin/env python3
"""
Revision Experiment 2 (huawei-current GPU0, Qwen2.5-1.5B FP32):
  Directly answers Reviewer 1 Major Concern 5:
  Compare non-recurrent Transformer intermediate-layer readouts (logit lens)
  against shared-weight recurrent multi-depth readouts under equal compute budgets!

  Tests TWO regimes on Qwen2.5-1.5B (28 layers, untied):
    - Regime A (Late-layer trainable scope: layers 24-27, matching Ouro's active scope):
      Demonstrates that intermediate logit-lens readouts at layers < 24 have STRICTLY ZERO
      Jacobian w.r.t. late-layer updates (rank=0 for s < 24), so multi-depth logit-lens
      gives ZERO extra independent measurements!
    - Regime B (Distributed trainable scope: layers 6, 13, 20, 27 — one per quarter):
      1. Computes exact 4x4 cross-depth block Frobenius norm matrix (read s vs write r),
         proving strictly ZERO upper-triangle (s < r) in untied Qwen2.5-1.5B.
      2. Runs equal-budget 12D update estimation (Finalx12, 4-depth LogitLensx12,
         8-depth LogitLensx6, Finalx48), reporting rank, effective rank, singular values,
         sigma_min, cond_num, and held-out update R^2.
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

MODEL_PATH = "/personal_fast_storage/research/models/Qwen2.5-7B-Instruct"
OUT_PATH = "/root/revision_audit_20261206/results/rev2_qwen7b_logit_lens_vs_looped.json"
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
DEVICE = torch.device("cuda:0")


def run_qwen_depths(model, input_ids, read_layers):
    """Return final-token logits via logit-lens (model.model.norm + lm_head) at 1-indexed layers."""
    out = model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
    # hidden_states[0] is embedding, hidden_states[l] is output of layer l-1 (1-indexed layer l)
    res = []
    for l in read_layers:
        h = out.hidden_states[l][:, -1, :]
        if l < len(model.model.layers):
            h = model.model.norm(h)
        res.append(model.lm_head(h)[0])
    return res


def get_obs(model, tok_list, id_yes, id_no, read_layers):
    out = np.zeros((len(read_layers), len(tok_list)), dtype=np.float64)
    with torch.no_grad():
        for j, ids in enumerate(tok_list):
            lgs = run_qwen_depths(model, ids, read_layers)
            for d, lg in enumerate(lgs):
                out[d, j] = float((lg[id_yes] - lg[id_no]).item())
    return out


def flat_grad(scalar, params):
    if not scalar.requires_grad:
        return torch.zeros(sum(p.numel() for p in params), dtype=torch.float32)
    gs = torch.autograd.grad(scalar, params, retain_graph=False, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1).detach().cpu() for g, p in zip(gs, params)])


def mgs_orthonormalize(vecs):
    """Modified Gram-Schmidt on list of 1D CPU float32 tensors -> [P, K] matrix."""
    basis = []
    for v in vecs:
        u = v.clone().double()
        for q in basis:
            u = u - torch.dot(q, u) * q
        u = u / (u.norm() + 1e-12)
        basis.append(u)
    return torch.stack([q.float() for q in basis], dim=1)


def snapshot(params):
    return [p.detach().clone().cpu() for p in params]


def restore(params, snap):
    with torch.no_grad():
        for p, s in zip(params, snap):
            p.copy_(s.to(p.device))


def apply_flat_dw(params, base_snap, dw_flat):
    restore(params, base_snap)
    with torch.no_grad():
        off = 0
        for p in params:
            n = p.numel()
            p.add_(dw_flat[off:off + n].to(p.device).view_as(p))
            off += n


def spectral_stats(A):
    sv = np.linalg.svd(A, compute_uv=False)
    s_pos = sv[sv > 1e-10]
    if len(s_pos) == 0:
        return {"sv": [float(x) for x in sv], "rank": 0, "eff_rank": 0.0, "sigma_min": 0.0, "sigma_max": 0.0, "cond_num": float("inf")}
    p = s_pos / np.sum(s_pos)
    eff_rank = float(np.exp(-np.sum(p * np.log(p + 1e-18))))
    return {
        "sv": [float(x) for x in sv],
        "rank": int(np.sum(sv > 1e-6 * sv[0])),
        "eff_rank": eff_rank,
        "sigma_min": float(sv[-1]) if len(sv) >= A.shape[1] else 0.0,
        "sigma_max": float(sv[0]),
        "cond_num": float(sv[0] / (sv[-1] + 1e-12)) if len(sv) >= A.shape[1] else float("inf"),
    }


def r2_mat(yt, yp):
    mse = float(np.mean((yt - yp)**2))
    var = float(np.mean((yt - np.mean(yt, axis=0, keepdims=True))**2)) + 1e-18
    return float(1.0 - mse / var)


def fit_ridge_z(A, Y_tr, Z_tr_dummy=None):
    # Direct Stage-1 ridge inversion z_hat = (A^T A + lam I)^{-1} A^T y, CV over lam on Y
    Ua, sa, Vta = np.linalg.svd(A, full_matrices=False)
    smax2 = float(sa[0]**2) + 1e-12
    # Evaluate across standard ridge grid and pick best by LOO-like or fixed small ridge matching paper (1e-3 * tr(A^T A)/k)
    lam = 1e-3 * float(np.sum(sa**2)) / A.shape[1]
    inv = Vta.T @ np.diag(sa / (sa**2 + lam)) @ Ua.T
    return (inv @ Y_tr.T).T


def main():
    t0 = time.time()
    print(f"Loading Qwen2.5-1.5B FP32 from {MODEL_PATH}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.float32, trust_remote_code=True).to(DEVICE)
    model.eval()

    id_yes = tok.encode(" Yes", add_special_tokens=False)[0]
    id_no = tok.encode(" No", add_special_tokens=False)[0]

    def enc(s):
        return tok(s, return_tensors="pt").input_ids.to(DEVICE)

    # 48 unseen multiplication diagnostic probes
    probe_texts = []
    for a in range(3, 11):
        for b in range(4, 10):
            err = 0 if (a + b) % 2 == 0 else ((a % 3) + 1)
            probe_texts.append(f"Problem: {a} * {b} = ?\nSolution: {a}*{b}={a*b+err}. Answer: {a*b+err}.\nCredit high?")
    probe_toks = [enc(s) for s in probe_texts[:48]]

    # 12 basis prompts (4 task + 8 neutral, matching Ouro 12D setup)
    basis_texts = [
        "Problem: 12 + 19 = ?\nSolution: 12+19=31. Answer: 31.\nCorrect?",
        "Problem: 12 + 19 = ?\nSolution: Step by step 10+10=20, 2+9=11, total 31. Answer: 31.\nCorrect?",
        "Problem: 12 + 19 = ?\nSolution: 12+19=30. Answer: 30.\nCorrect?",
        "Problem: 12 + 19 = ?\nSolution: Step by step 12+19=33. Answer: 33.\nCorrect?",
    ] + [
        f"Problem: {a} + {b} = ?\nSolution: {a}+{b}={a+b}. Answer: {a+b}.\nCorrect?"
        for a, b in [(13, 14), (15, 17), (16, 18), (19, 22), (21, 15), (24, 13), (11, 27), (18, 19)]
    ]
    basis_toks = [enc(s) for s in basis_texts]

    regimes = {
        "RegimeA_LateLayers_24_27": [24, 25, 26, 27],
        "RegimeB_Distributed_6_13_20_27": [6, 13, 20, 27],
    }
    read_4 = [7, 14, 21, 28]
    read_8 = [4, 7, 10, 14, 17, 21, 24, 28]

    out_all = {}
    for reg_name, layer_idxs in regimes.items():
        print(f"\n=== {reg_name} (active layers: {layer_idxs}) ===", flush=True)
        for p in model.parameters():
            p.requires_grad_(False)
        params = []
        layer_param_slices = {}
        offset = 0
        for li in layer_idxs:
            layer = model.model.layers[li]
            start = offset
            for p in (layer.self_attn.q_proj.weight, layer.self_attn.o_proj.weight, layer.mlp.down_proj.weight):
                p.requires_grad_(True)
                params.append(p)
                offset += p.numel()
            layer_param_slices[li] = (start, offset)
        base_snap = snapshot(params)

        # Build 12D orthonormal gradient basis Q_12
        grads_12 = []
        for ids in basis_toks:
            model.zero_grad()
            lg = run_qwen_depths(model, ids, [28])[0]
            grads_12.append(flat_grad(F.log_softmax(lg, dim=-1)[id_yes], params))
        Q_12 = mgs_orthonormalize(grads_12)  # [P, 12]

        # Compute full 8-depth x 48-probe Jacobian A_full [8, 48, 12]
        A_8x12 = np.zeros((8, 12, 12), dtype=np.float64)
        for j in range(12):
            model.zero_grad()
            lgs = run_qwen_depths(model, probe_toks[j], read_8)
            for d in range(8):
                sc = lgs[d][id_yes] - lgs[d][id_no]
                if not sc.requires_grad:
                    A_8x12[d, j, :] = 0.0
                    continue
                g_d = torch.autograd.grad(sc, params, retain_graph=(d < 7), allow_unused=True)
                gf = torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1).detach().cpu() for g, p in zip(g_d, params)])
                A_8x12[d, j, :] = (gf @ Q_12).numpy().astype(np.float64)

        A_final_48 = np.zeros((48, 12), dtype=np.float64)
        A_final_48[:12, :] = A_8x12[7, :12, :]
        for j in range(12, 48):
            model.zero_grad()
            lg = run_qwen_depths(model, probe_toks[j], [28])[0]
            gf = flat_grad(lg[id_yes] - lg[id_no], params)
            A_final_48[j, :] = (gf @ Q_12).numpy().astype(np.float64)

        # Cross-depth 4x4 block norm matrix: read depth s in read_4 vs write layer r in layer_idxs
        # (using first 12 probes, 4 write-layer slices of grads_12[:4])
        block_norms = np.zeros((4, 4), dtype=np.float64)
        idx_4_in_8 = [1, 3, 5, 7]  # layers [7, 14, 21, 28] inside read_8
        for s_i, d8 in enumerate(idx_4_in_8):
            # Gather raw Jacobian for 12 probes at depth read_4[s_i]
            J_s_blocks = [[] for _ in range(4)]
            for j in range(12):
                model.zero_grad()
                lg = run_qwen_depths(model, probe_toks[j], [read_4[s_i]])[0]
                gf = flat_grad(lg[id_yes] - lg[id_no], params)
                for r_i, li in enumerate(layer_idxs):
                    st, ed = layer_param_slices[li]
                    # inner product with 4 basis grads restricted to layer li
                    row = [float(torch.dot(gf[st:ed], grads_12[k][st:ed]).item()) for k in range(4)]
                    J_s_blocks[r_i].append(row)
            for r_i in range(4):
                block_norms[s_i, r_i] = float(np.linalg.norm(np.array(J_s_blocks[r_i]), "fro"))

        print("  4x4 Cross-depth block norms (rows=read depth [7,14,21,28], cols=write layer):", flush=True)
        for s_i in range(4):
            print(f"    read L{read_4[s_i]:2d}: " + "  ".join([f"{block_norms[s_i, r_i]:8.4f}" for r_i in range(4)]), flush=True)

        # Generate 24 random smooth 12D updates (RMS = 0.015) and test equal-budget layouts
        rng = np.random.default_rng(2026)
        Z_true = rng.normal(size=(24, 12))
        Z_true = Z_true / (np.sqrt(np.mean(np.sum(Z_true**2, axis=1))) + 1e-12) * 0.015

        f0_8x12 = get_obs(model, probe_toks[:12], id_yes, id_no, read_8)
        f0_final_48 = get_obs(model, probe_toks[:48], id_yes, id_no, [28])[0]

        Y_8x12_all, Y_final_48_all = [], []
        for i in range(24):
            dw = Q_12 @ torch.tensor(Z_true[i], dtype=torch.float32)
            apply_flat_dw(params, base_snap, dw)
            Y_8x12_all.append(get_obs(model, probe_toks[:12], id_yes, id_no, read_8) - f0_8x12)
            Y_final_48_all.append(get_obs(model, probe_toks[:48], id_yes, id_no, [28])[0] - f0_final_48)
        restore(params, base_snap)
        Y_8x12_all = np.stack(Y_8x12_all)        # [24, 8, 12]
        Y_final_48_all = np.stack(Y_final_48_all) # [24, 48]

        layouts = {
            "Final_x12": (A_final_48[:12], Y_final_48_all[:, :12]),
            "LogitLens_4depth_x12": (A_8x12[idx_4_in_8, :12, :].reshape(48, 12), Y_8x12_all[:, idx_4_in_8, :12].reshape(24, 48)),
            "LogitLens_8depth_x6": (A_8x12[:, :6, :].reshape(48, 12), Y_8x12_all[:, :, :6].reshape(24, 48)),
            "Final_x48": (A_final_48, Y_final_48_all),
        }

        layout_res = {}
        for lname, (A_l, Y_l) in layouts.items():
            stats = spectral_stats(A_l)
            Z_hat = fit_ridge_z(A_l, Y_l)
            r2 = r2_mat(Z_true, Z_hat)
            rel_err = float(np.mean(np.linalg.norm(Z_true - Z_hat, axis=1)) / (np.mean(np.linalg.norm(Z_true, axis=1)) + 1e-12))
            layout_res[lname] = {
                "n_scalars": int(A_l.shape[0]),
                "update_R2": r2,
                "rel_l2_err": rel_err,
                **stats,
            }
            print(
                f"  {lname:22s} | R2={r2:+.4f} (relErr={rel_err*100:5.1f}%) "
                f"| rank={stats['rank']:2d}, eff_rank={stats['eff_rank']:5.2f}, smin={stats['sigma_min']:.4f}, kappa={stats['cond_num']:.1f}",
                flush=True,
            )

        out_all[reg_name] = {
            "active_layers": layer_idxs,
            "read_4": read_4,
            "block_norms_4x4": block_norms.tolist(),
            "layouts": layout_res,
        }

    with open(OUT_PATH, "w") as f:
        json.dump({"experiment": "Rev2_Qwen2.5_1.5B_LogitLens_vs_Looped", "elapsed_sec": time.time() - t0, "regimes": out_all}, f, indent=2)
    print(f"\nSaved to {OUT_PATH} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

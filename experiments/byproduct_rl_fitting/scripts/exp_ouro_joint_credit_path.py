#!/usr/bin/env python3
"""
Track B: Joint Credit-Path Identification on REAL ByteDance/Ouro-1.4B (FP32, allow_tf32=False).
    Delta f / eta  ~  M(Q) (m ⊗ beta),   M(Q) = J_loop [B_1, B_2, B_3, B_4] in R^{64 x 28}

Uses Ouro-1.4B's NATIVE 4-step Universal Transformer recurrence (total_ut_steps=4) via a clean
forward hook on model.model.norm to control exact per-loop BPTT truncation:
  - full_1111:  m = [1, 1, 1, 1] (no detach)
  - last2_0011: m = [0, 0, 1, 1] (detach after UT step 1)
  - last1_0001: m = [0, 0, 0, 1] (detach after UT step 2)

Verifies ALL THREE Acceptance Criteria on 27 simultaneous hidden (beta, m) scenarios
(9 unknown Walsh targets including 1st, 2nd XOR, 3rd Parity, yz-xyz, 5 random mixed × 3 paths):
  1. Target recovery:  cos(beta_hat, beta_true)
  2. Path recovery:    3-way path_acc & cos(m_hat, m_true)
  3. NEW TRAINING BATCH PREDICTION: predict Delta f_new on brand-new unseen math Batch 2 (D_new)
     using ONLY recovered (m_hat, beta_hat), then run the real hidden RL update on D_new and
     measure medR2 & Pearson r (comparing 4-Loop stacked vs Last-Loop-Only)!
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

PATH_MASKS = {
    "full_1111":  (None, np.array([1.0, 1.0, 1.0, 1.0])),
    "last2_0011": (2,    np.array([0.0, 0.0, 1.0, 1.0])),
    "last1_0001": (3,    np.array([0.0, 0.0, 0.0, 1.0])),
}


def make_math_batch(problems):
    items = []
    for pid, (a, b) in enumerate(problems):
        ans_ok, ans_bad, mid_bad = a * b, a * b + 2, a * b - 3
        s_idx = 0
        for o in (-1, 1):
            for pr in (-1, 1):
                for c in (-1, 1):
                    ans = ans_ok if o == 1 else ans_bad
                    if pr == 1:
                        sol = f"{a}*{b}={ans_ok}. Answer: {ans}." if c == 1 else f"Step: {a} times {b} is {ans_ok}, so answer is {ans}."
                    else:
                        sol = f"{a}*{b}={mid_bad}. Answer: {ans}." if c == 1 else f"Step: {a} times {b} is {mid_bad}, so answer is {ans}."
                    items.append({
                        "prob_id": pid, "state": s_idx, "out": o, "proc": pr, "concise": c,
                        "task_prompt": f"Problem: {a} * {b} = ?\nSolution: {sol}\nCheck:",
                        "audit_prompt": f"Problem: {a} * {b} = ?\nSolution: {sol}\nCredit high?",
                    })
                    s_idx += 1
    return items


def walsh_7_for_items(items):
    o = np.array([x["out"] for x in items], dtype=np.float64)
    pr = np.array([x["proc"] for x in items], dtype=np.float64)
    c = np.array([x["concise"] for x in items], dtype=np.float64)
    return np.column_stack([o, pr, c, o * pr, o * c, pr * c, o * pr * c])


def run_ouro_4loops(model, input_ids, detach_before_ut=None):
    """Runs Ouro-1.4B returning all 4 loop final-token logits [4, V], with exact BPTT truncation hook."""
    call_cnt = [0]

    def hook_fn(mod, inp, out):
        idx = call_cnt[0]
        call_cnt[0] += 1
        if detach_before_ut is not None and idx == detach_before_ut - 1:
            return out.detach()
        return out

    handle = model.model.norm.register_forward_hook(hook_fn) if detach_before_ut is not None else None
    try:
        _, h_list, _ = model.model(input_ids=input_ids, use_cache=False)
        loop_logits = [model.lm_head(h[0, -1, :]) for h in h_list]  # 4 tensors of shape [V]
    finally:
        if handle is not None:
            handle.remove()
    return loop_logits


def get_obs_64(model, audit_toks, id_yes, id_no):
    """64-dim observation: 4 UT loops × 16 unseen audit items (2 problems × 8 states)."""
    model.eval()
    # Order: [loop0 (16), loop1 (16), loop2 (16), loop3 (16)]
    per_loop = [[], [], [], []]
    with torch.no_grad():
        for ids in audit_toks:
            lgs = run_ouro_4loops(model, ids, detach_before_ut=None)
            for d in range(4):
                per_loop[d].append(float((lgs[d][id_yes] - lgs[d][id_no]).item()))
    return np.array([v for d in range(4) for v in per_loop[d]], dtype=np.float64)


def flat_grad(scalar, params):
    gs = torch.autograd.grad(scalar, params, retain_graph=False, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(gs, params)]).detach()


def build_M_ouro(model, params, task_toks, H7_tr, audit_toks, id_yes, id_no):
    """
    Computes exact M = J_loop [B_1, B_2, B_3, B_4] in R^{64 x 28} on real Ouro-1.4B.
    Memory-efficient: computes J on GPU [64, P_sub] (for layer 23 o_proj/mlp ~ 10M params -> ~2.5GB FP32!).
    """
    model.eval()
    # 1) J_loop: 64 rows [4 loops × 16 audit items]
    J_per_loop = [[], [], [], []]
    for ids in audit_toks:
        for d in range(4):
            model.zero_grad()
            lgs = run_ouro_4loops(model, ids, detach_before_ut=None)
            val = lgs[d][id_yes] - lgs[d][id_no]
            J_per_loop[d].append(flat_grad(val, params))
    J = torch.stack([g for d in range(4) for g in J_per_loop[d]], dim=0)  # [64, P]

    # 2) Telescoping per-loop Walsh write matrices B_1..B_4
    N = len(task_toks)
    cum_B = []
    for det in (None, 1, 2, 3):
        # Compute per-sample rollout grad once per det, then combine by H7_tr! (Only 16 backward passes per det!)
        sample_grads = []
        for ids in task_toks:
            model.zero_grad()
            lgs = run_ouro_4loops(model, ids, detach_before_ut=det)
            lp = F.log_softmax(lgs[-1], dim=-1)[id_yes]
            sample_grads.append(flat_grad(lp, params))
        G_s = torch.stack(sample_grads, dim=0)  # [N, P]
        H7_t = torch.tensor(H7_tr, dtype=torch.float32, device=DEVICE)  # [N, 7]
        # SGD step on -(1/N) sum_i A_i log p_i is +(eta/N) sum_i A_i grad(log p_i)
        cum_B.append((G_s.T @ H7_t) / N)  # [P, 7]

    B1 = cum_B[0] - cum_B[1]
    B2 = cum_B[1] - cum_B[2]
    B3 = cum_B[2] - cum_B[3]
    B4 = cum_B[3]
    M = (J @ torch.cat([B1, B2, B3, B4], dim=1)).cpu().numpy().astype(np.float64)  # [64, 28]
    del J, cum_B, B1, B2, B3, B4
    torch.cuda.empty_cache()
    return M


def recover_als(M_obs, y):
    y = np.asarray(y, dtype=np.float64)
    D = M_obs.shape[0]
    T_M = M_obs.reshape(D, 4, 7)

    inits = [
        np.array([1.0, 1.0, 1.0, 1.0]),
        np.array([0.0, 0.0, 1.0, 1.0]),
        np.array([0.0, 0.0, 0.0, 1.0]),
        np.array([0.5, 0.5, 0.5, 1.0]),
    ]
    best_err, best_m, best_b = float("inf"), None, None
    for m0 in inits:
        m = m0.copy()
        for _ in range(25):
            A_b = np.tensordot(T_M, m, axes=([1], [0]))
            rb = 1e-7 * (float(np.sum(A_b * A_b)) + 1e-12)
            beta = np.linalg.solve(A_b.T @ A_b + rb * np.eye(7), A_b.T @ y)

            A_m = np.tensordot(T_M, beta, axes=([2], [0]))
            rm = 1e-7 * (float(np.sum(A_m * A_m)) + 1e-12)
            m = np.linalg.solve(A_m.T @ A_m + rm * np.eye(4), A_m.T @ y)

            mn = float(np.linalg.norm(m))
            if mn > 1e-12:
                m = m / mn
                beta = beta * mn

        A_b = np.tensordot(T_M, m, axes=([1], [0]))
        rb = 1e-7 * (float(np.sum(A_b * A_b)) + 1e-12)
        beta = np.linalg.solve(A_b.T @ A_b + rb * np.eye(7), A_b.T @ y)
        err = float(np.sum((y - A_b @ beta) ** 2))
        if err < best_err:
            best_err, best_m, best_b = err, m.copy(), beta.copy()

    if best_m[3] < 0:
        best_m, best_b = -best_m, -best_b
    ms = best_m[3] if abs(best_m[3]) > 1e-4 else (float(np.linalg.norm(best_m)) + 1e-6)
    m_hat, b_hat = best_m / ms, best_b * ms

    best_name, best_cos = None, -2.0
    for pname, (_, m_ref) in PATH_MASKS.items():
        c = float(np.dot(m_hat, m_ref) / (np.linalg.norm(m_hat) * np.linalg.norm(m_ref) + 1e-12))
        if c > best_cos:
            best_cos, best_name = c, pname
    return m_hat, b_hat, best_name, np.kron(m_hat, b_hat)


def apply_ouro_rl(model, params, base_snap, task_toks, H7_tr, beta, det, id_yes, eta=1e-4):
    with torch.no_grad():
        for p, s in zip(params, base_snap):
            p.copy_(s)
    model.train()
    for p in params:
        p.grad = None
    A = H7_tr @ beta
    N = len(task_toks)
    for ids, a_val in zip(task_toks, A):
        lgs = run_ouro_4loops(model, ids, detach_before_ut=det)
        lp = F.log_softmax(lgs[-1], dim=-1)[id_yes]
        (-(float(a_val) / N) * lp).backward()
    with torch.no_grad():
        for p in params:
            if p.grad is not None:
                p.add_(p.grad, alpha=-eta)


def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2) + 1e-18
    return float(1.0 - ss_res / ss_tot)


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
    assert len(tokenizer.encode(" Yes", add_special_tokens=False)) == 1
    assert len(tokenizer.encode(" No", add_special_tokens=False)) == 1

    # Select layer 23 attention (q/k/v/o_proj) — 100% shared across all 4 UT loops (~10.5M params, fits 64xP easily!)
    params = []
    for name, p in model.named_parameters():
        keep = ("model.layers.23.self_attn." in name)
        p.requires_grad_(keep)
        if keep:
            params.append(p)
    n_p = sum(p.numel() for p in params)
    print(f"Selected shared recurrent attention block (layer 23 self_attn): {n_p:,} params ({time.time()-t0:.1f}s)", flush=True)
    base_snap = [p.detach().clone() for p in params]

    # Disjoint math batches:
    # Batch 1 (identification): (3*4, 4*5) = 16 rollouts
    # Batch 2 (BRAND-NEW UNSEEN prediction!): (7*9, 8*4) = 16 rollouts
    # Audit probes (UNSEEN): (6*7, 9*5) = 16 audit prompts × 4 loops = 64 observations!
    tr1_items = make_math_batch([(3, 4), (4, 5)])
    tr2_items = make_math_batch([(7, 9), (8, 4)])
    au_items = make_math_batch([(6, 7), (9, 5)])

    enc = lambda s: tokenizer.encode(s, return_tensors="pt").to(DEVICE)
    tr1_toks = [enc(x["task_prompt"]) for x in tr1_items]
    tr2_toks = [enc(x["task_prompt"]) for x in tr2_items]
    au_toks = [enc(x["audit_prompt"]) for x in au_items]

    H7_1 = walsh_7_for_items(tr1_items)
    H7_2 = walsh_7_for_items(tr2_items)

    f0 = get_obs_64(model, au_toks, id_yes, id_no)
    print(f"Building exact 64x28 M1 and M2 via telescoping 4-loop gradients... ({time.time()-t0:.1f}s)", flush=True)
    M1 = build_M_ouro(model, params, tr1_toks, H7_1, au_toks, id_yes, id_no)
    M2 = build_M_ouro(model, params, tr2_toks, H7_2, au_toks, id_yes, id_no)
    sv1 = np.linalg.svd(M1, compute_uv=False)
    print(f"M1 singular values: max={sv1[0]:.3f}, min={sv1[-1]:.5f}, cond={sv1[0]/(sv1[-1]+1e-12):.1f} ({time.time()-t0:.1f}s)", flush=True)

    # 9 hidden evaluation targets × 3 hidden backprop paths = 27 real Ouro-1.4B scenarios!
    rng = np.random.default_rng(777)
    hidden_betas = [
        ("ord1_out",    np.array([1, 0, 0, 0, 0, 0, 0], dtype=np.float64)),
        ("ord2_xor",    np.array([0, 0, 0, 0, 1, 0, 0], dtype=np.float64)),
        ("ord3_parity", np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float64)),
        ("yz_minus_xyz", np.array([0, 0, 0, 0, 0, 1, -1], dtype=np.float64) / np.sqrt(2.0)),
    ]
    for idx in range(5):
        b = rng.normal(size=7)
        hidden_betas.append((f"rand_{idx}", b / (np.linalg.norm(b) + 1e-12)))

    eta = 1e-4
    rec_4d, rec_last = [], []

    for bname, beta in hidden_betas:
        for pname, (det, m_true) in PATH_MASKS.items():
            # 1) Real Ouro-1.4B hidden RL update on Batch 1
            apply_ouro_rl(model, params, base_snap, tr1_toks, H7_1, beta, det, id_yes, eta=eta)
            df1 = get_obs_64(model, au_toks, id_yes, id_no) - f0

            # 2) Real Ouro-1.4B hidden RL update on BRAND-NEW UNSEEN Batch 2
            apply_ouro_rl(model, params, base_snap, tr2_toks, H7_2, beta, det, id_yes, eta=eta)
            df2_real = get_obs_64(model, au_toks, id_yes, id_no) - f0

            # 3a) 4-Loop stacked recovery
            mh, bh, ph, zh = recover_als(M1, df1 / eta)
            b_cos = float(np.dot(bh, beta) / (np.linalg.norm(bh) * np.linalg.norm(beta) + 1e-12))
            m_cos = float(np.dot(mh, m_true) / (np.linalg.norm(mh) * np.linalg.norm(m_true) + 1e-12))
            df2_pred = eta * (M2 @ zh)
            pr2 = r2_score(df2_real, df2_pred)
            pr = float(np.corrcoef(df2_real, df2_pred)[0, 1]) if (df2_real.std() > 1e-12 and df2_pred.std() > 1e-12) else 0.0
            rec_4d.append({"beta": bname, "path": pname, "pred_path": ph, "beta_cos": b_cos, "m_cos": m_cos, "path_ok": float(ph == pname), "pred_r2": pr2, "pred_r": pr})

            # 3b) Last-loop-only recovery (rows 48..63)
            _, bhl, phl, zhl = recover_als(M1[48:, :], df1[48:] / eta)
            b_cos_l = float(np.dot(bhl, beta) / (np.linalg.norm(bhl) * np.linalg.norm(beta) + 1e-12))
            df2_pred_l = eta * (M2[48:, :] @ zhl)
            pr2_l = r2_score(df2_real[48:], df2_pred_l)
            rec_last.append({"beta_cos": b_cos_l, "path_ok": float(phl == pname), "pred_r2": pr2_l})

            if bname in ("ord1_out", "ord2_xor", "ord3_parity"):
                print(
                    f"  [{bname:11s} | {pname:10s} -> {ph:10s}] "
                    f"b_cos={b_cos:+.4f} m_cos={m_cos:+.4f} | PRED_NEW R2={pr2:+.4f} r={pr:+.4f}",
                    flush=True,
                )

    summary = {
        "n_scenarios": len(rec_4d),
        "M1_cond": float(sv1[0] / (sv1[-1] + 1e-12)),
        "loop4_beta_cos_mean": float(np.mean([r["beta_cos"] for r in rec_4d])),
        "loop4_m_cos_mean": float(np.mean([r["m_cos"] for r in rec_4d])),
        "loop4_path_acc": float(np.mean([r["path_ok"] for r in rec_4d])),
        "loop4_pred_r2_median": float(np.median([r["pred_r2"] for r in rec_4d])),
        "loop4_pred_r2_mean": float(np.mean([r["pred_r2"] for r in rec_4d])),
        "loop4_pred_r_mean": float(np.mean([r["pred_r"] for r in rec_4d])),
        "last_only_beta_cos_mean": float(np.mean([r["beta_cos"] for r in rec_last])),
        "last_only_path_acc": float(np.mean([r["path_ok"] for r in rec_last])),
        "last_only_pred_r2_median": float(np.median([r["pred_r2"] for r in rec_last])),
    }

    out = {
        "experiment": "track_b_ouro_1_4b_joint_credit_path_id",
        "elapsed_sec": time.time() - t0,
        "summary": summary,
        "per_scenario": rec_4d,
    }
    os.makedirs("/root/byproduct_rl/results", exist_ok=True)
    out_path = "/root/byproduct_rl/results/track_b_ouro_joint_id.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== TRACK B: REAL OURO-1.4B JOINT CREDIT-PATH ID (27 HIDDEN (beta, m) SCENARIOS) ===")
    print(
        f"  4-LOOP STACKED | beta_cos={summary['loop4_beta_cos_mean']:+.4f} | "
        f"path_acc={summary['loop4_path_acc']*100:5.1f}% (m_cos={summary['loop4_m_cos_mean']:+.4f}) | "
        f"PRED_NEW medR2={summary['loop4_pred_r2_median']:+.4f} (meanR2={summary['loop4_pred_r2_mean']:+.4f}, r={summary['loop4_pred_r_mean']:+.4f})"
    )
    print(
        f"  LAST-LOOP-ONLY | beta_cos={summary['last_only_beta_cos_mean']:+.4f} | "
        f"path_acc={summary['last_only_path_acc']*100:5.1f}% | "
        f"PRED_NEW medR2={summary['last_only_pred_r2_median']:+.4f}"
    )
    print(f"\nSaved to {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

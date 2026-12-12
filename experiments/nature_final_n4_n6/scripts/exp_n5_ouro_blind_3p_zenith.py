#!/usr/bin/env python3
"""
N5: GENUINE THIRD-PARTY BLIND EVALUATION ON REAL ByteDance/Ouro-1.4B FP32 (79.7M Attn+MLP)!
Imports `sealed_third_party_trainer.py` (authored independently by an isolated third-party subagent;
its formula, coefficients, and mechanism are COMPLETELY UNKNOWN to this observer script!).
Compares D0_plain vs D4_prospective on:
  - Continuous operator reconstruction U_hat(x, y, s, h) across 3 unseen weight states s in {-0.7, 0.0, +0.7}
  - 1st & mixed 2nd derivatives (dx, dy, ds, dh, dxy, dxh, dxs): direction cosine + relative magnitude error
  - Stochastic uncertainty calibration (95% coverage, width/true_std, Gaussian NLL) on fresh K=128 draws
  - 16-step EXCLUSIVE TRAINING DYNAMICS CLONING on real Ouro-1.4B!
Zenith 1x A100-80GB, strict IEEE-754 FP32 (allow_tf32=False).
"""
import hashlib
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sealed_third_party_trainer as blind_3p

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

MODEL_PATH = "/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B"
OUT_PATH = "/root/nature_final_n4_n6/results/n5_ouro_blind_3p.json"
DEVICE = torch.device("cuda")


def sha256_params(params):
    h = hashlib.sha256()
    for p in params:
        h.update(p.detach().cpu().numpy().tobytes()[:4096])
    return h.hexdigest()[:16]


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


def fit_gp_rbf_with_std(X_tr, Y_tr):
    d2_tr = np.sum((X_tr[:, None, :] - X_tr[None, :, :])**2, axis=-1)
    perm = np.random.default_rng(42).permutation(len(X_tr))
    folds = np.array_split(perm, 5)
    best_cfg, best_cv = (1.5, 1e-4), float("inf")
    for ell in (0.7, 1.2, 1.8, 2.8, 4.0):
        K_all = np.exp(-0.5 * d2_tr / (ell**2))
        for noise in (1e-6, 1e-4, 1e-3, 1e-2):
            cv = 0.0
            for fi in range(5):
                vi = folds[fi]
                ti = np.concatenate([folds[j] for j in range(5) if j != fi])
                alpha = np.linalg.solve(K_all[np.ix_(ti, ti)] + noise * np.eye(len(ti)), Y_tr[ti])
                cv += float(np.sum((Y_tr[vi] - K_all[np.ix_(vi, ti)] @ alpha)**2))
            if cv < best_cv:
                best_cv, best_cfg = cv, (ell, noise)
    ell, noise = best_cfg
    K_tr = np.exp(-0.5 * d2_tr / (ell**2)) + noise * np.eye(len(X_tr))
    K_inv = np.linalg.inv(K_tr)
    alpha = K_inv @ Y_tr
    res = Y_tr - (np.exp(-0.5 * d2_tr / (ell**2)) @ alpha)
    coord_scale = np.std(res, axis=0) + 1e-6

    def predict(X_te):
        d2_te = np.sum((X_te[:, None, :] - X_tr[None, :, :])**2, axis=-1)
        K_te = np.exp(-0.5 * d2_te / (ell**2))
        mean = K_te @ alpha
        var_f = np.maximum(1e-6, 1.0 - np.sum((K_te @ K_inv) * K_te, axis=1) + noise)
        std = np.sqrt(var_f)[:, None] * (coord_scale[None, :] * 3.0)
        return mean, std
    return predict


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
        for p in (layer.self_attn.q_proj.weight, layer.self_attn.o_proj.weight, layer.mlp.down_proj.weight):
            p.requires_grad_(True); params.append(p)
    init_snap = snapshot(params)
    init_hash = sha256_params(params)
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
            loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        return snapshot(params), sha256_params(params)

    fit_6_toks = [enc(s) for s in [
        "Problem: 7 * 8 = ?\nSolution: 7*8=56. Answer: 56.\nCredit high?",
        "Problem: 7 * 8 = ?\nSolution: 7*8=53. Answer: 58.\nCredit high?",
        "Problem: 9 * 4 = ?\nSolution: Step by step 9 times 4 is 36. Answer: 36.\nCredit high?",
        "Problem: 9 * 4 = ?\nSolution: Step by step 9 times 4 is 33. Answer: 38.\nCredit high?",
        "Problem: 8 * 5 = ?\nSolution: 8*5=40. Answer: 42.\nCredit high?",
        "Problem: 8 * 5 = ?\nSolution: 8*5=37. Answer: 40.\nCredit high?",
    ]]
    new_6_toks = [
        enc(f"Problem: {a} * {b} = ?\nSolution: {a}*{b}={a*b+e}. Answer: {a*b+e}.\nCredit high?")
        for a, b, e in [(7, 9, 0), (7, 9, 2), (8, 6, 0), (8, 6, 3), (9, 5, 0), (9, 5, 2)]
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

    arms_out = {}
    rng_ep = np.random.default_rng(20261205)
    X_tr = rng_ep.uniform(-0.95, 0.95, size=(72, 4))  # 72 black-box episodes in 4D [x, y, s, h]!

    for arm_name in ("D0_plain", "D4_prospective"):
        t_a = time.time()
        print(f"\n=== N5 REAL OURO-1.4B (79.7M) GENUINE 3RD-PARTY BLIND TEST: {arm_name} ===", flush=True)
        arm_snap, arm_hash = train_arm(arm_name, n_steps=16, lr=3e-5)
        restore(params, arm_snap)

        fixed_grads = []
        for s in fixed_texts:
            model.zero_grad()
            fixed_grads.append(flat_grad(F.log_softmax(run_ouro_R_loops(model, enc(s), R=4)[-1], dim=-1)[id_yes], params))
        all_sub = list(fixed_grads)
        for s in extra_neu:
            model.zero_grad()
            all_sub.append(flat_grad(F.log_softmax(run_ouro_R_loops(model, enc(s), R=4)[-1], dim=-1)[id_yes], params))
        Q_12, _ = torch.linalg.qr(torch.stack(all_sub, dim=1))

        A_obs = np.zeros((48, 12), dtype=np.float64)
        for j in range(6):
            for d in range(8):
                model.zero_grad()
                lg = run_ouro_R_loops(model, fit_6_toks[j], R=d + 1)[-1]
                A_obs[d*6 + j, :] = (flat_grad(lg[id_yes] - lg[id_no], params) @ Q_12).cpu().numpy().astype(np.float64)
        f0_fit = get_R_obs(model, fit_6_toks, id_yes, id_no, R=8)
        f0_new = get_R_obs(model, new_6_toks, id_yes, id_no, R=4)[3]

        # Collect 72 black-box observations from SEALED THIRD-PARTY TRAINER (discrete K=64!)
        Y_tr = []
        for i in range(len(X_tr)):
            x, y, s, h = X_tr[i]
            dw = blind_3p.compute_update([x, y], float(s), float(h), fixed_grads, eta=1.0e-4, stoch_rng=None, K=64)
            apply_flat_dw(params, arm_snap, dw)
            Y_tr.append((get_R_obs(model, fit_6_toks, id_yes, id_no, R=8) - f0_fit).reshape(-1))
        restore(params, arm_snap)

        AtA = A_obs.T @ A_obs
        lam = 1e-3 * float(np.trace(AtA) / 12.0)
        Z_hat = np.linalg.solve(AtA + lam * np.eye(12), A_obs.T @ np.stack(Y_tr).T).T
        pred_fn = fit_gp_rbf_with_std(X_tr, Z_hat)

        # Call SEALED THIRD-PARTY GRADER!
        grade = blind_3p.grade_blind_submission(pred_fn, fixed_grads, Q_12, eta=1.0e-4, seed=202612)

        # 16-step EXCLUSIVE TRAINING DYNAMICS CLONING on real Ouro-1.4B!
        rng_cl = np.random.default_rng(77777)
        U_seq = rng_cl.uniform(-0.85, 0.85, size=(16, 2))
        z_t, z_c = np.zeros(12), np.zeros(12)
        h_t, h_c = 0.0, 0.0
        tr_t, tr_c = [], []
        for t_s in range(16):
            s_t = float(np.tanh(np.linalg.norm(z_t) * 20.0))
            s_c = float(np.tanh(np.linalg.norm(z_c) * 20.0))
            dw_t = blind_3p.compute_update(U_seq[t_s], s_t, h_t, fixed_grads, eta=1.0e-4, stoch_rng=None, K=64)
            z_t = z_t + (dw_t @ Q_12).cpu().numpy().astype(np.float64)
            dz_c, _ = pred_fn(np.array([[U_seq[t_s, 0], U_seq[t_s, 1], s_c, h_c]]))
            z_c = z_c + dz_c[0]
            h_t = float(np.tanh(0.6 * h_t + 0.4 * U_seq[t_s, 0]))
            h_c = float(np.tanh(0.6 * h_c + 0.4 * U_seq[t_s, 0]))
            tr_t.append(z_t.copy()); tr_c.append(z_c.copy())
        tr_t, tr_c = np.stack(tr_t), np.stack(tr_c)

        apply_flat_dw(params, arm_snap, Q_12 @ torch.tensor(tr_t[-1], dtype=torch.float32, device=DEVICE))
        r_true_end = get_R_obs(model, new_6_toks, id_yes, id_no, R=4)[3] - f0_new
        apply_flat_dw(params, arm_snap, Q_12 @ torch.tensor(tr_c[-1], dtype=torch.float32, device=DEVICE))
        r_clone_end = get_R_obs(model, new_6_toks, id_yes, id_no, R=4)[3] - f0_new
        restore(params, arm_snap)

        clone_res = {
            "clone_16step_traj_R2": r2_mat(tr_t, tr_c),
            "clone_16step_traj_cos": dir_cos(tr_t, tr_c),
            "clone_end_unseen_probe_cos": float(np.dot(r_true_end, r_clone_end) / (np.linalg.norm(r_true_end) * np.linalg.norm(r_clone_end) + 1e-12)),
        }
        arms_out[arm_name] = {"hash": arm_hash, "blind_grade": grade, "clone_16step": clone_res, "arm_sec": time.time() - t_a}
        print(f"  [{arm_name:14s}] Blind ParamR2={grade['param_R2']:+.4f} cos={grade['dir_cos']:+.4f} | "
              f"States={grade['per_state_R2']} | "
              f"Derivs: dx={grade['derivatives']['dx']['cos']:+.3f} dxy={grade['derivatives']['dxy']['cos']:+.3f} dh={grade['derivatives']['dh']['cos']:+.3f} ds={grade['derivatives']['ds']['cos']:+.3f} | "
              f"Clone16 R2={clone_res['clone_16step_traj_R2']:+.4f} ProbeCos={clone_res['clone_end_unseen_probe_cos']:+.4f} ({time.time()-t_a:.1f}s)", flush=True)

    restore(params, init_snap)
    out = {"experiment": "N5_real_Ouro_1.4B_genuine_blind_3rd_party", "init_hash": init_hash, "elapsed_sec": time.time() - t0, "arms": arms_out}
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

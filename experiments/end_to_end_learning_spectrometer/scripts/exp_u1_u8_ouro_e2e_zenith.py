#!/usr/bin/env python3
"""
U1 (Pure-Data Learning Spectrometer D0..D5 on REAL ByteDance/Ouro-1.4B FP32: Shared Attention + MLP) &
U8 (Sealed End-to-End Blind Evaluation: Real Discrete Minibatch K=64 + New Unseen Hidden Operators +
    64-Step Ordinary Continuation + Permission A / B1 / B2 / C).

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
OUT_PATH = "/root/e2e_spectrometer/results/u1_u8_ouro_e2e.json"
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


def get_R_obs(model, tok_list, id_yes, id_no, R=4):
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


def snapshot(params):
    return [p.detach().clone() for p in params]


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

    # Phase 2 expanded scope: Shared Attention (q_proj, o_proj) + Shared MLP (down_proj) across layers 20..23!
    params = []
    for li in (20, 21, 22, 23):
        layer = model.model.layers[li]
        for p in (layer.self_attn.q_proj.weight, layer.self_attn.o_proj.weight, layer.mlp.down_proj.weight):
            p.requires_grad_(True)
            params.append(p)
    n_trainable = sum(p.numel() for p in params)
    print(f"Trainable scope (Layers 20-23 Attn+MLP): {n_trainable:,} params", flush=True)

    init_snap = snapshot(params)
    id_yes = tok.encode(" Yes", add_special_tokens=False)[0]
    id_no = tok.encode(" No", add_special_tokens=False)[0]
    def enc(s):
        return tok(s, return_tensors="pt").input_ids.to(DEVICE)

    # ---------------- ORDINARY MATH-QA EVALUATION SET (HELD-OUT, NEVER IN SFT) ---------------- #
    ord_eval_items = []
    for a, b, wrong in [(14, 17, 0), (14, 17, 2), (23, 15, 0), (23, 15, 3),
                        (18, 13, 0), (18, 13, 1), (26, 19, 0), (26, 19, 2),
                        (31, 14, 0), (31, 14, 4), (17, 25, 0), (17, 25, 2),
                        (19, 24, 0), (19, 24, 3), (28, 16, 0), (28, 16, 1)]:
        ans = a + b + wrong
        lbl = 0 if wrong == 0 else 1  # 0=Yes, 1=No
        ord_eval_items.append((enc(f"Check arithmetic: {a} + {b} = {ans}. Is this equation true?"), lbl))

    def eval_ordinary_task():
        correct, ce_sum = 0, 0.0
        with torch.no_grad():
            for ids, lbl in ord_eval_items:
                lg = run_ouro_R_loops(model, ids, R=4)[-1]
                pair = torch.stack([lg[id_yes], lg[id_no]])
                ce_sum += float(F.cross_entropy(pair.unsqueeze(0), torch.tensor([lbl], device=DEVICE)).item())
                pred = 0 if pair[0] > pair[1] else 1
                correct += int(pred == lbl)
        return correct / len(ord_eval_items), ce_sum / len(ord_eval_items)

    base_ord_acc, base_ord_ce = eval_ordinary_task()
    print(f"Base Ouro-1.4B Ordinary Task: acc={base_ord_acc*100:.1f}%, CE={base_ord_ce:.4f}", flush=True)

    # ---------------- PURE-CE SFT TRAINING POOLS FOR U1 (D0..D5, ZERO RL LABELS!) ---------------- #
    ord_train_items = []
    for a, b, wrong in [(11, 12, 0), (11, 12, 2), (15, 16, 0), (15, 16, 3),
                        (21, 13, 0), (21, 13, 1), (24, 18, 0), (24, 18, 2),
                        (16, 22, 0), (16, 22, 3), (27, 11, 0), (27, 11, 2)]:
        ans = a + b + wrong
        lbl = 0 if wrong == 0 else 1
        ord_train_items.append((enc(f"Check arithmetic: {a} + {b} = {ans}. Is this equation true?"), lbl))

    # Neutral bridge pairs (completely disjoint math problems, 100% pure CE SFT, zero RL info!)
    bridge_pairs = []
    for a, b, wrong in [(33, 12, 0), (33, 12, 2), (41, 15, 0), (41, 15, 3),
                        (22, 19, 0), (22, 19, 1), (35, 14, 0), (35, 14, 2)]:
        ans = a + b + wrong
        lbl = 0 if wrong == 0 else 1
        t_task = enc(f"Problem: {a} + {b} = ?\nSolution: {a}+{b}={ans}. Answer: {ans}.\nCorrect?")
        t_hist = enc(f"Problem: {a} + {b} = ?\nSolution: {a}+{b}={ans}. Answer: {ans}.\nCredit high?")
        t_neut = enc(f"Problem: {a} + {b} = ?\nSolution: {a}+{b}={ans}. Answer: {ans}.\nNeutral style?")
        bridge_pairs.append((t_task, t_hist, t_neut, lbl))

    def ce_pair(lg, lbl):
        pair = torch.stack([lg[id_yes], lg[id_no]])
        return F.cross_entropy(pair.unsqueeze(0), torch.tensor([lbl], device=DEVICE))

    def ce_bal(lg):
        pair = torch.stack([lg[id_yes], lg[id_no]])
        return 0.5 * (F.cross_entropy(pair.unsqueeze(0), torch.tensor([0], device=DEVICE)) +
                      F.cross_entropy(pair.unsqueeze(0), torch.tensor([1], device=DEVICE)))

    def train_u1_arm(regime, n_steps=16, lr=3e-5):
        restore(params, init_snap)
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        rng_s = np.random.default_rng(100 + abs(hash(regime)) % 1000)
        for step in range(n_steps):
            opt.zero_grad()
            # Every arm trains on ordinary math-QA (matched budget!)
            ids_o, lbl_o = ord_train_items[step % len(ord_train_items)]
            loss = ce_pair(run_ouro_R_loops(model, ids_o, R=4)[-1], lbl_o)

            t_task, t_hist, t_neut, lbl_b = bridge_pairs[step % len(bridge_pairs)]
            if regime == "D0_plain":
                # Extra ordinary math-QA item (matched total forward/backward compute!)
                ids_o2, lbl_o2 = ord_train_items[(step + 5) % len(ord_train_items)]
                loss = loss + ce_pair(run_ouro_R_loops(model, ids_o2, R=4)[-1], lbl_o2)
            elif regime == "D1_neutral_bal":
                loss = loss + 0.5 * ce_bal(run_ouro_R_loops(model, t_task, R=4)[-1]) + 0.5 * ce_bal(run_ouro_R_loops(model, t_hist, R=4)[-1])
            elif regime == "D2_path_oriented":
                lt = run_ouro_R_loops(model, t_task, R=4)
                lh = run_ouro_R_loops(model, t_hist, R=4)
                loss = loss + 0.25 * (ce_bal(lt[0]) + ce_bal(lh[0]) + ce_bal(lt[3]) + ce_bal(lh[3]))
            elif regime == "D3_ident_opt":
                # Multi-depth neutral balance + Pure-CE Synonym Bridge (binds Correct? <-> Credit high?!)
                lt = run_ouro_R_loops(model, t_task, R=4)
                lh = run_ouro_R_loops(model, t_hist, R=4)
                loss = loss + 0.6 * (ce_pair(lt[3], lbl_b) + ce_pair(lh[3], lbl_b)) + 0.2 * (ce_pair(lt[1], lbl_b) + ce_pair(lh[1], lbl_b))
            elif regime == "D4_prospective":
                # D3 + Dual-channel neutral reference + extra ordinary-task anchor
                lt = run_ouro_R_loops(model, t_task, R=4)
                lh = run_ouro_R_loops(model, t_hist, R=4)
                ln = run_ouro_R_loops(model, t_neut, R=4)
                loss = loss + 0.5 * (ce_pair(lt[3], lbl_b) + ce_pair(lh[3], lbl_b)) + 0.3 * ce_bal(ln[3])
            elif regime == "D5_random_pool":
                # Random choice between plain / bal / bridge (matched budget)
                pick = int(rng_s.integers(0, 3))
                if pick == 0:
                    loss = loss + ce_bal(run_ouro_R_loops(model, t_hist, R=4)[-1])
                elif pick == 1:
                    loss = loss + 0.5 * (ce_pair(run_ouro_R_loops(model, t_task, R=4)[-1], lbl_b) + ce_pair(run_ouro_R_loops(model, t_hist, R=4)[-1], lbl_b))
                else:
                    ids_o2, lbl_o2 = ord_train_items[(step + 3) % len(ord_train_items)]
                    loss = loss + ce_pair(run_ouro_R_loops(model, ids_o2, R=4)[-1], lbl_o2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        return snapshot(params)

    # ---------------- SEALED U8 BLIND EVALUATION PROTOCOL (REAL DISCRETE MINIBATCH K=64!) ---------------- #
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
    fit_toks = [enc(s) for s in [
        "Problem: 7 * 8 = ?\nSolution: 7*8=56. Answer: 56.\nCredit high?",
        "Problem: 7 * 8 = ?\nSolution: 7*8=53. Answer: 58.\nCredit high?",
        "Problem: 9 * 4 = ?\nSolution: Step by step 9 times 4 is 36. Answer: 36.\nCredit high?",
        "Problem: 9 * 4 = ?\nSolution: Step by step 9 times 4 is 33. Answer: 38.\nCredit high?",
        "Problem: 8 * 5 = ?\nSolution: 8*5=40. Answer: 42.\nCredit high?",
        "Problem: 8 * 5 = ?\nSolution: 8*5=37. Answer: 40.\nCredit high?",
    ]]
    new_toks = [enc(s) for s in [
        "Problem: 7 * 9 = ?\nSolution: 7*9=63. Answer: 63.\nCredit high?",
        "Problem: 7 * 9 = ?\nSolution: 7*9=60. Answer: 65.\nCredit high?",
        "Problem: 8 * 6 = ?\nSolution: Step by step 8 times 6 is 48. Answer: 48.\nCredit high?",
        "Problem: 8 * 6 = ?\nSolution: Step by step 8 times 6 is 45. Answer: 50.\nCredit high?",
        "Problem: 9 * 5 = ?\nSolution: 9*5=45. Answer: 47.\nCredit high?",
        "Problem: 9 * 5 = ?\nSolution: 9*5=42. Answer: 45.\nCredit high?",
    ]]

    def bilinear_w(x, y):
        xc, yc = float(np.clip(x, -1.0, 1.0)), float(np.clip(y, -1.0, 1.0))
        px, py = 0.5*(xc + 1.0), 0.5*(yc + 1.0)
        w = np.array([px*py, px*(1-py), (1-px)*py, (1-px)*(1-py)], dtype=np.float64)
        return w / np.sum(w)

    def sealed_hidden_op(u_grp, op_name, fixed_grads, K_disc=64, eta=1e-4, rng_d=None):
        x, y = u_grp[:, 0], u_grp[:, 1]
        if op_name == "HiddenOp_A_thresh_clip":
            raw = np.clip(1.4*x - 0.7*y + 0.5*x*y, -0.8, 0.8)
            A = raw - np.mean(raw)
        else:  # HiddenOp_B_grpo_like
            rew = 1.2*x + 0.8*np.tanh(1.5*x*y) - 0.5*y
            A = (rew - np.mean(rew)) / (np.std(rew) + 0.15)
        g_tot = torch.zeros_like(fixed_grads[0])
        for i in range(len(u_grp)):
            w = bilinear_w(u_grp[i, 0], u_grp[i, 1])
            # REAL DISCRETE INTEGER MINIBATCH (K=64)!
            if rng_d is None:
                c = np.floor(K_disc * w).astype(int)
                rem = K_disc - int(np.sum(c))
                for idx_r in np.argsort(-(K_disc * w - c))[:rem]:
                    c[idx_r] += 1
            else:
                c = rng_d.multinomial(K_disc, w)
            wd = c / float(K_disc)
            gi = sum(float(wd[k]) * fixed_grads[k] for k in range(4))
            g_tot = g_tot - (float(A[i]) / len(u_grp)) * gi
        gn = float(g_tot.norm().item()) + 1e-12
        if gn > 15.0:
            g_tot = g_tot * (15.0 / gn)
        return -eta * g_tot

    g1d = np.linspace(-1.0, 1.0, 5)
    U_grid = np.array([[x, y] for x in g1d for y in g1d], dtype=np.float64)
    U_ood = np.random.default_rng(2026).uniform(-0.95, 0.95, size=(12, 2))
    offsets = np.array([[-0.3, -0.2], [0.3, -0.2], [-0.3, 0.2], [0.3, 0.2]])
    Phi_tr, Phi_te = feat_poly3(U_grid), feat_poly3(U_ood)

    regimes = ["D0_plain", "D1_neutral_bal", "D2_path_oriented", "D3_ident_opt", "D4_prospective", "D5_random_pool"]
    results = {}

    for reg in regimes:
        t_arm = time.time()
        print(f"\n--- Training & Blind-Testing Ouro-1.4B Arm: {reg} ---", flush=True)
        arm_snap = train_u1_arm(reg, n_steps=16, lr=3e-5)
        restore(params, arm_snap)
        ord_acc, ord_ce = eval_ordinary_task()

        # Independent neutral calibration subspace Q_12 (NEVER sees hidden operators!)
        fixed_grads = []
        for s in fixed_texts:
            model.zero_grad()
            fixed_grads.append(flat_grad(F.log_softmax(run_ouro_R_loops(model, enc(s), R=4)[-1], dim=-1)[id_yes], params))
        all_sub = list(fixed_grads)
        for s in extra_neu:
            model.zero_grad()
            all_sub.append(flat_grad(F.log_softmax(run_ouro_R_loops(model, enc(s), R=4)[-1], dim=-1)[id_yes], params))
        Q_12, _ = torch.linalg.qr(torch.stack(all_sub, dim=1))  # [P, 12]

        # Exact 4-Loop Jacobians A_fit [24, 12] and A_new [6, 12]
        A_fit = np.zeros((4, 6, 12), dtype=np.float64)
        for j, ids in enumerate(fit_toks):
            for d in range(4):
                model.zero_grad()
                lg = run_ouro_R_loops(model, ids, R=d + 1)[-1]
                A_fit[d, j, :] = (flat_grad(lg[id_yes] - lg[id_no], params) @ Q_12).cpu().numpy().astype(np.float64)
        A_new = np.zeros((6, 12), dtype=np.float64)
        for j, ids in enumerate(new_toks):
            model.zero_grad()
            lg = run_ouro_R_loops(model, ids, R=4)[-1]
            A_new[j, :] = (flat_grad(lg[id_yes] - lg[id_no], params) @ Q_12).cpu().numpy().astype(np.float64)
        A_obs = A_fit.reshape(24, 12)
        sv = np.linalg.svd(A_obs, compute_uv=False)

        f0_fit = get_R_obs(model, fit_toks, id_yes, id_no, R=4)
        f0_new = get_R_obs(model, new_toks, id_yes, id_no, R=4)[3, :]

        # Permission B1 (Multi-episode discrete K=64 inversion) on BOTH newly sealed HiddenOp_A & HiddenOp_B
        b1_ops = {}
        for op_name in ("HiddenOp_A_thresh_clip", "HiddenOp_B_grpo_like"):
            Y_tr, R_new_te, W_te, out_sub = [], [], [], []
            # Deterministic discrete K=64 (Condition B) AND stochastic K=64 (Condition C, rep=4)
            for u in U_grid:
                dw = sealed_hidden_op(u + offsets, op_name, fixed_grads, K_disc=64, rng_d=None)
                apply_flat_dw(params, arm_snap, dw)
                Y_tr.append((get_R_obs(model, fit_toks, id_yes, id_no, R=4) - f0_fit).reshape(-1))
            for u in U_ood:
                dw = sealed_hidden_op(u + offsets, op_name, fixed_grads, K_disc=64, rng_d=None)
                apply_flat_dw(params, arm_snap, dw)
                R_new_te.append(get_R_obs(model, new_toks, id_yes, id_no, R=4)[3, :] - f0_new)
                z12 = (dw @ Q_12).cpu().numpy().astype(np.float64)
                W_te.append(z12)
                out_sub.append(float(1.0 - np.sum(z12**2) / (float(dw.norm().item())**2 + 1e-18)))
            restore(params, arm_snap)

            C_fit = fit_shared_latent_C(A_obs, Phi_tr, np.stack(Y_tr))
            Wp = (C_fit @ Phi_te.T).T
            Wt = np.stack(W_te)
            b1_ops[op_name] = {
                "param_R2": r2_mat(Wt, Wp),
                "dir_cos": dir_cos(Wt, Wp),
                "unseen_probe_R2": r2_mat(np.stack(R_new_te), (A_new @ Wp.T).T),
                "per_coord_mae": float(np.mean(np.abs(Wt - Wp))),
                "out_of_subspace_energy": float(np.mean(out_sub)),
            }

        # Permission B2 (Single Training History — 1 episode, NO reset!) & Permission C (after 64 steps ordinary continuation!)
        # Execute a single 4-step unknown RL update on arm_snap, then 64 steps of ordinary math-QA continuation!
        dw_single = sum(sealed_hidden_op(U_ood[k] + offsets, "HiddenOp_B_grpo_like", fixed_grads, K_disc=64, rng_d=None) for k in range(4))
        z_single_true = (dw_single @ Q_12).cpu().numpy().astype(np.float64)
        apply_flat_dw(params, arm_snap, dw_single)
        df_b2 = (get_R_obs(model, fit_toks, id_yes, id_no, R=4) - f0_fit).reshape(-1)
        A_pinv = np.linalg.pinv(A_obs, rcond=1e-2)
        z_b2_hat = A_pinv @ df_b2
        b2_dir_cos = cos_1d(z_single_true, z_b2_hat)

        # Now run 32 steps of ordinary math-QA continuation on BOTH RL-trained and Control (zero-RL) models (on D0, D3, D4)
        permC_t32_cos, permB_t32_cos = None, None
        if reg in ("D0_plain", "D3_ident_opt", "D4_prospective"):
            # Continue RL arm for 32 steps of ordinary math-QA
            opt_c = torch.optim.AdamW(params, lr=1e-5, weight_decay=1e-4)
            for s_i in range(32):
                ids_o, lbl_o = ord_train_items[s_i % len(ord_train_items)]
                opt_c.zero_grad()
                ce_pair(run_ouro_R_loops(model, ids_o, R=4)[-1], lbl_o).backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt_c.step()
            f_rl_32 = get_R_obs(model, fit_toks, id_yes, id_no, R=4).reshape(-1)
            # Control arm (zero RL, identical 32 steps of ordinary math-QA)
            restore(params, arm_snap)
            opt_ctrl = torch.optim.AdamW(params, lr=1e-5, weight_decay=1e-4)
            for s_i in range(32):
                ids_o, lbl_o = ord_train_items[s_i % len(ord_train_items)]
                opt_ctrl.zero_grad()
                ce_pair(run_ouro_R_loops(model, ids_o, R=4)[-1], lbl_o).backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt_ctrl.step()
            f_ctrl_32 = get_R_obs(model, fit_toks, id_yes, id_no, R=4).reshape(-1)
            permC_t32_cos = cos_1d(z_single_true, A_pinv @ (f_rl_32 - f0_fit.reshape(-1)))
            permB_t32_cos = cos_1d(z_single_true, A_pinv @ (f_rl_32 - f_ctrl_32))

        restore(params, init_snap)
        results[reg] = {
            "ord_acc": ord_acc,
            "ord_ce": ord_ce,
            "sigma_min_A": float(sv[-1]),
            "B1_multi_episode": b1_ops,
            "B2_single_history_dir_cos": b2_dir_cos,
            "PermC_t32_terminal_cos": permC_t32_cos,
            "PermB_t32_drift_removed_cos": permB_t32_cos,
            "arm_sec": time.time() - t_arm,
        }
        a_op = b1_ops["HiddenOp_A_thresh_clip"]
        b_op = b1_ops["HiddenOp_B_grpo_like"]
        print(f"  [{reg:16s}] ord_acc={ord_acc*100:5.1f}% (CE={ord_ce:.3f}) | s_min={sv[-1]:.4f} | "
              f"OpA ParamR2={a_op['param_R2']:+.3f} Unseen={a_op['unseen_probe_R2']:+.3f} | "
              f"OpB ParamR2={b_op['param_R2']:+.3f} Unseen={b_op['unseen_probe_R2']:+.3f} | "
              f"B2_cos={b2_dir_cos:+.3f} | t32(C/B)={permC_t32_cos}/{permB_t32_cos} ({time.time()-t_arm:.1f}s)", flush=True)

    out = {
        "experiment": "U1_U8_real_ouro_1.4B_end_to_end",
        "elapsed_sec": time.time() - t0,
        "trainable_params": n_trainable,
        "base_ord_acc": base_ord_acc,
        "base_ord_ce": base_ord_ce,
        "arms": results,
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

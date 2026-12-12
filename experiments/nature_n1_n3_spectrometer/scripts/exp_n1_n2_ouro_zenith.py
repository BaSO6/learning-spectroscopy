#!/usr/bin/env python3
"""
N1 (Matched Ouro-1.4B Arm: D0, D4, D5 across the EXACT SAME 3 newly sealed operators + SHA-256 hashes!) &
N2 (Unified High-Order Operator Reconstruction on Real Ouro-1.4B 79.7M Attn+MLP):
  - Recovers 1st & 2nd derivatives (DIRECTION cos + MAGNITUDE rel_err + relative interaction strength error!)
  - Evaluates recovered operator on UNSEEN DATA AND UNSEEN MODEL WEIGHT STATES W' = W_0 + Delta_W_shift!
  - Uncertainty calibration beyond coverage: Gaussian NLL, 95% interval width (sharpness), and empirical coverage!
  - Computes exact Bayesian Posterior Trace tr(Sigma_post) = tr((Sigma_z^{-1} + A_R^T Sigma_eps^{-1} A_R)^{-1})!
Zenith 1x A100-80GB, strict IEEE-754 FP32 (allow_tf32=False).
"""
import hashlib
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
OUT_PATH = "/root/nature_n1_n3/results/n1_n2_ouro_1.4b.json"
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
            n = p.numel()
            p.add_(dw_flat[off:off + n].view_as(p))
            off += n


def feat_taylor3(U):
    x, y = U[:, 0], U[:, 1]
    return np.column_stack([
        np.ones_like(x), x, y,
        0.5*(x**2), x*y, 0.5*(y**2),
        (x**3)/6.0, 0.5*(x**2)*y, 0.5*x*(y**2), (y**3)/6.0,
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

    params = []
    for li in (20, 21, 22, 23):
        layer = model.model.layers[li]
        for p in (layer.self_attn.q_proj.weight, layer.self_attn.o_proj.weight, layer.mlp.down_proj.weight):
            p.requires_grad_(True)
            params.append(p)
    n_trainable = sum(p.numel() for p in params)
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
        rng_s = np.random.default_rng(100 + abs(hash(regime)) % 1000)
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
            elif regime == "D5_random_pool":
                pick = int(rng_s.integers(0, 3))
                if pick == 0:
                    loss = loss + ce_bal(run_ouro_R_loops(model, t_hist, R=4)[-1])
                elif pick == 1:
                    loss = loss + 0.5 * (ce_pair(run_ouro_R_loops(model, t_task, R=4)[-1], lbl_b) +
                                         ce_pair(run_ouro_R_loops(model, t_hist, R=4)[-1], lbl_b))
                else:
                    ids_o2, lbl_o2 = ord_train_items[(step + 3) % len(ord_train_items)]
                    loss = loss + ce_pair(run_ouro_R_loops(model, ids_o2, R=4)[-1], lbl_o2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        return snapshot(params), sha256_params(params)

    fit_6_toks = [enc(s) for s in [
        "Problem: 7 * 8 = ?\nSolution: 7*8=56. Answer: 56.\nCredit high?",
        "Problem: 7 * 8 = ?\nSolution: 7*8=53. Answer: 58.\nCredit high?",
        "Problem: 9 * 4 = ?\nSolution: Step by step 9 times 4 is 36. Answer: 36.\nCredit high?",
        "Problem: 9 * 4 = ?\nSolution: Step by step 9 times 4 is 33. Answer: 38.\nCredit high?",
        "Problem: 8 * 5 = ?\nSolution: 8*5=40. Answer: 42.\nCredit high?",
        "Problem: 8 * 5 = ?\nSolution: 8*5=37. Answer: 40.\nCredit high?",
    ]]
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

    g1d = np.linspace(-0.9, 0.9, 6)
    U_grid = np.array([[x, y] for x in g1d for y in g1d], dtype=np.float64)
    U_ood = np.random.default_rng(2026).uniform(-0.85, 0.85, size=(16, 2))
    offsets = np.array([[-0.2, -0.15], [0.2, -0.15], [-0.2, 0.15], [0.2, 0.15]])
    Phi_tr, Phi_te = feat_taylor3(U_grid), feat_taylor3(U_ood)

    arms_out = {}
    for arm_name in ("D0_plain", "D4_prospective", "D5_random_pool"):
        t_a = time.time()
        print(f"\n=== N1+N2 OURO-1.4B (79.7M) ARM: {arm_name} ===", flush=True)
        arm_snap, arm_hash = train_arm(arm_name, n_steps=16, lr=3e-5)
        restore(params, arm_snap)

        ord_ok = 0
        with torch.no_grad():
            for ids, lbl in ord_eval_items:
                lg = run_ouro_R_loops(model, ids, R=4)[-1]
                ord_ok += int((0 if lg[id_yes] > lg[id_no] else 1) == lbl)
        ord_acc = ord_ok / len(ord_eval_items)

        fixed_grads = []
        for s in fixed_texts:
            model.zero_grad()
            fixed_grads.append(flat_grad(F.log_softmax(run_ouro_R_loops(model, enc(s), R=4)[-1], dim=-1)[id_yes], params))
        all_sub = list(fixed_grads)
        for s in extra_neu:
            model.zero_grad()
            all_sub.append(flat_grad(F.log_softmax(run_ouro_R_loops(model, enc(s), R=4)[-1], dim=-1)[id_yes], params))
        Q_12, _ = torch.linalg.qr(torch.stack(all_sub, dim=1))

        # 8-Loop x 6 = 48 obs Jacobian A_obs [48, 12] & A_new [8, 12]
        A_8 = np.zeros((8, 6, 12), dtype=np.float64)
        for j in range(6):
            for d in range(8):
                model.zero_grad()
                lg = run_ouro_R_loops(model, fit_6_toks[j], R=d + 1)[-1]
                A_8[d, j, :] = (flat_grad(lg[id_yes] - lg[id_no], params) @ Q_12).cpu().numpy().astype(np.float64)
        A_obs = A_8.reshape(48, 12)
        A_new = np.zeros((8, 12), dtype=np.float64)
        for j in range(8):
            model.zero_grad()
            lg = run_ouro_R_loops(model, new_8_toks[j], R=4)[-1]
            A_new[j, :] = (flat_grad(lg[id_yes] - lg[id_no], params) @ Q_12).cpu().numpy().astype(np.float64)

        f0_fit = get_R_obs(model, fit_6_toks, id_yes, id_no, R=8)     # [8, 6]
        f0_new = get_R_obs(model, new_8_toks, id_yes, id_no, R=4)[3]  # [8]

        def eval_sealed_op(u, op_name, grads_basis, eta=1.0e-4, stoch_rng=None, K=64):
            if op_name == "SealedOp1_CubicInteract":
                x, y = float(u[0]), float(u[1])
                c0 = 1.0*x + 0.5*(x**2) + 0.9*x*y + 0.35*(x**3)
                c1 = -0.8*y + 0.4*(y**2) - 0.7*x*y + 0.45*(x**2)*y
                c2 = 0.6*x*y + 0.3*x*(y**2)
                return -eta * (c0 * grads_basis[0] + c1 * grads_basis[1] + c2 * grads_basis[2])
            else:
                u_grp = u + offsets
                x, y = u_grp[:, 0], u_grp[:, 1]
                if op_name == "SealedOp2_GRPO_Discrete":
                    rew = 1.2*x + 0.8*np.tanh(1.5*x*y) - 0.5*y
                    A = (rew - np.mean(rew)) / (np.std(rew) + 0.15)
                else:
                    raw = np.where(x - 0.4*y > 0.15, np.tanh(1.8*(x - 0.4*y - 0.15)), -0.6*np.maximum(0.0, 0.15 - (x - 0.4*y)))
                    A = raw - np.mean(raw)
                g_tot = torch.zeros_like(grads_basis[0])
                for i in range(len(u_grp)):
                    w = bilinear_w(u_grp[i, 0], u_grp[i, 1])
                    if stoch_rng is None:
                        c = np.floor(K * w).astype(int)
                        for idx_r in np.argsort(-(K * w - c))[:K - int(np.sum(c))]:
                            c[idx_r] += 1
                    else:
                        c = stoch_rng.multinomial(K, w)
                    wd = c / float(K)
                    gi = sum(float(wd[k]) * grads_basis[k] for k in range(4))
                    g_tot = g_tot - (float(A[i]) / len(u_grp)) * gi
                gn = float(g_tot.norm().item()) + 1e-12
                if gn > 15.0:
                    g_tot = g_tot * (15.0 / gn)
                return -eta * g_tot

        op_res = {}
        C_grpo = None
        for op_name in ("SealedOp1_CubicInteract", "SealedOp2_GRPO_Discrete", "SealedOp3_ThresholdSat"):
            Y_tr, R_new_te, W_te = [], [], []
            for u in U_grid:
                apply_flat_dw(params, arm_snap, eval_sealed_op(u, op_name, fixed_grads))
                Y_tr.append((get_R_obs(model, fit_6_toks, id_yes, id_no, R=8) - f0_fit).reshape(-1))
            for u in U_ood:
                dw = eval_sealed_op(u, op_name, fixed_grads)
                apply_flat_dw(params, arm_snap, dw)
                R_new_te.append(get_R_obs(model, new_8_toks, id_yes, id_no, R=4)[3] - f0_new)
                W_te.append((dw @ Q_12).cpu().numpy().astype(np.float64))
            restore(params, arm_snap)

            Y_tr_arr = np.stack(Y_tr)
            C_hat = fit_shared_latent_C(A_obs, Phi_tr, Y_tr_arr)
            Wp = (C_hat @ Phi_te.T).T
            Wt = np.stack(W_te)
            entry = {
                "param_R2": r2_mat(Wt, Wp),
                "dir_cos": dir_cos(Wt, Wp),
                "unseen_probe_R2": r2_mat(np.stack(R_new_te), (A_new @ Wp.T).T),
                "per_episode_l2_err": [float(v) for v in np.linalg.norm(Wt - Wp, axis=1)],
            }
            if op_name == "SealedOp1_CubicInteract":
                h_fd = 0.15
                def tz(pt):
                    return (eval_sealed_op(pt, op_name, fixed_grads) @ Q_12).cpu().numpy().astype(np.float64)
                tdx = (tz([h_fd, 0]) - tz([-h_fd, 0])) / (2*h_fd)
                tdy = (tz([0, h_fd]) - tz([0, -h_fd])) / (2*h_fd)
                tdxy = (tz([h_fd, h_fd]) - tz([h_fd, -h_fd]) - tz([-h_fd, h_fd]) + tz([-h_fd, -h_fd])) / (4*h_fd**2)
                true_ratio = float(np.linalg.norm(tdxy) / (np.linalg.norm(tdx) + 1e-12))
                hat_ratio = float(np.linalg.norm(C_hat[:, 4]) / (np.linalg.norm(C_hat[:, 1]) + 1e-12))
                entry.update({
                    "dx_cos": cos_1d(tdx, C_hat[:, 1]),
                    "dy_cos": cos_1d(tdy, C_hat[:, 2]),
                    "dxy_cos": cos_1d(tdxy, C_hat[:, 4]),
                    "dx_rel_mag_err": abs(np.linalg.norm(C_hat[:, 1]) - np.linalg.norm(tdx)) / (np.linalg.norm(tdx) + 1e-12),
                    "dxy_rel_mag_err": abs(np.linalg.norm(C_hat[:, 4]) - np.linalg.norm(tdxy)) / (np.linalg.norm(tdxy) + 1e-12),
                    "true_xy_to_dx_ratio": true_ratio,
                    "hat_xy_to_dx_ratio": hat_ratio,
                    "rel_interaction_strength_err": abs(hat_ratio - true_ratio) / (true_ratio + 1e-12),
                })
            if op_name == "SealedOp2_GRPO_Discrete":
                C_grpo = C_hat
                # Exact Bayesian Posterior Trace tr((Sigma_z^{-1} + A_R^T Sigma_eps^{-1} A_R)^{-1}) for R=4 vs R=8!
                Sigma_z = (Wt.T @ Wt) / len(Wt) + 1e-10 * np.eye(12)
                Sz_inv = np.linalg.inv(Sigma_z)
                resid = Y_tr_arr - (A_obs @ C_hat @ Phi_tr.T).T
                sig2_all = np.var(resid, axis=0) + 1e-8
                bayes_tr = {}
                for R_chk in (1, 4, 8):
                    Ar = A_8[:R_chk, :, :].reshape(6 * R_chk, 12)
                    s2 = sig2_all[:6 * R_chk]
                    Sp = np.linalg.inv(Sz_inv + Ar.T @ (Ar / s2[:, None]))
                    bayes_tr[f"R_{R_chk}"] = float(np.trace(Sp))
                entry["bayes_posterior_trace"] = bayes_tr
            op_res[op_name] = entry

        # N2: UNSEEN WEIGHT STATE W' = W_0 + Delta_W_shift (4 steps of unrelated LM continuation!)
        # + Predictive Uncertainty Calibration (Gaussian NLL + Sharpness + 95% Coverage) on D4!
        n2_extra = {}
        if arm_name in ("D0_plain", "D4_prospective"):
            restore(params, arm_snap)
            # Shift weight state W' by 8 steps of unseen-domain LM SFT!
            shift_txt = enc("Plate tectonics describes the large-scale motion of Earth's lithospheric plates over the asthenosphere.")
            opt_sh = torch.optim.AdamW(params, lr=1.5e-5, weight_decay=1e-4)
            for _ in range(8):
                opt_sh.zero_grad()
                model.model.total_ut_steps = 4
                model(input_ids=shift_txt, labels=shift_txt, use_cache=False).loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt_sh.step()
            shift_snap = snapshot(params)
            # Recompute true task gradients AT THE NEW UNSEEN STATE W'!
            shift_grads = []
            for s in fixed_texts:
                model.zero_grad()
                shift_grads.append(flat_grad(F.log_softmax(run_ouro_R_loops(model, enc(s), R=4)[-1], dim=-1)[id_yes], params))
            f0_new_shift = get_R_obs(model, new_8_toks, id_yes, id_no, R=4)[3]
            W_te_shift, R_new_shift = [], []
            for u in U_ood:
                dw_sh = eval_sealed_op(u, "SealedOp2_GRPO_Discrete", shift_grads)
                apply_flat_dw(params, shift_snap, dw_sh)
                R_new_shift.append(get_R_obs(model, new_8_toks, id_yes, id_no, R=4)[3] - f0_new_shift)
                W_te_shift.append((dw_sh @ Q_12).cpu().numpy().astype(np.float64))
            restore(params, arm_snap)

            Wp_from_W0 = (C_grpo @ Phi_te.T).T
            W_te_shift = np.stack(W_te_shift)
            n2_extra["unseen_state_Wprime_param_R2"] = r2_mat(W_te_shift, Wp_from_W0)
            n2_extra["unseen_state_Wprime_dir_cos"] = dir_cos(W_te_shift, Wp_from_W0)
            n2_extra["unseen_state_Wprime_unseen_probe_R2"] = r2_mat(np.stack(R_new_shift), (A_new @ Wp_from_W0.T).T)

            # Sharpness (mean 95% interval width / true std) & Gaussian NLL on 8 fresh stochastic draws (K=128)
            rng_st = np.random.default_rng(9191)
            draws_all = []
            for u in U_ood:
                draws_all.append(np.stack([(eval_sealed_op(u, "SealedOp2_GRPO_Discrete", fixed_grads, stoch_rng=rng_st, K=128) @ Q_12).cpu().numpy().astype(np.float64) for _ in range(8)]))
            draws_all = np.stack(draws_all)  # [16, 8, 12]
            emp_std = np.std(draws_all, axis=1).mean(axis=0) + 1e-8  # true stochastic std per coord
            # Calibrate predictive std from training residuals (K=128, rep=4)
            rng_tr_s = np.random.default_rng(7171)
            Y_tr_st = []
            for u in U_grid:
                dws = [eval_sealed_op(u, "SealedOp2_GRPO_Discrete", fixed_grads, stoch_rng=rng_tr_s, K=128) for _ in range(4)]
                apply_flat_dw(params, arm_snap, sum(dws) / 4.0)
                Y_tr_st.append((get_R_obs(model, fit_6_toks, id_yes, id_no, R=8) - f0_fit).reshape(-1))
            restore(params, arm_snap)
            Y_tr_st = np.stack(Y_tr_st)
            C_st = fit_shared_latent_C(A_obs, Phi_tr, Y_tr_st)
            Wp_st = (C_st @ Phi_te.T).T
            res_st = Y_tr_st - (A_obs @ C_st @ Phi_tr.T).T
            pred_std = np.std((np.linalg.pinv(A_obs, rcond=1e-2) @ res_st.T).T, axis=0) * 2.0 + 1e-8
            z_err = (draws_all - Wp_st[:, None, :]) / pred_std[None, None, :]
            nll = float(np.mean(0.5 * np.log(2.0 * np.pi * (pred_std[None, None, :]**2)) + 0.5 * (z_err**2)))
            cov95 = float(np.mean(np.abs(z_err) <= 1.96))
            rel_sharpness = float(np.mean(2.0 * 1.96 * pred_std) / (np.mean(emp_std) + 1e-12))
            n2_extra["stoch_K128_NLL"] = nll
            n2_extra["stoch_K128_cov95"] = cov95
            n2_extra["stoch_K128_width_to_true_std_ratio"] = rel_sharpness

        arms_out[arm_name] = {
            "checkpoint_hash": arm_hash,
            "ord_acc": ord_acc,
            "sigma_min_A": float(np.linalg.svd(A_obs, compute_uv=False)[-1]),
            "operators": op_res,
            "n2_unseen_state_and_calibration": n2_extra,
            "arm_sec": time.time() - t_a,
        }
        o1, o2, o3 = op_res["SealedOp1_CubicInteract"], op_res["SealedOp2_GRPO_Discrete"], op_res["SealedOp3_ThresholdSat"]
        print(f"  [{arm_name:14s}] ord={ord_acc*100:.1f}% | Op1 R2={o1['param_R2']:+.4f} dxy={o1['dxy_cos']:+.4f} strErr={o1['rel_interaction_strength_err']*100:.1f}% | "
              f"Op2(GRPO) R2={o2['param_R2']:+.4f} Unseen={o2['unseen_probe_R2']:+.4f} | Op3(Thresh) R2={o3['param_R2']:+.4f} Unseen={o3['unseen_probe_R2']:+.4f}", flush=True)
        if n2_extra:
            print(f"    N2 Unseen-State W': ParamR2={n2_extra['unseen_state_Wprime_param_R2']:+.4f} cos={n2_extra['unseen_state_Wprime_dir_cos']:+.4f} UnseenProbe={n2_extra['unseen_state_Wprime_unseen_probe_R2']:+.4f} | "
                  f"Calib: cov95={n2_extra['stoch_K128_cov95']*100:.1f}% width/std={n2_extra['stoch_K128_width_to_true_std_ratio']:.2f} NLL={n2_extra['stoch_K128_NLL']:.2f}", flush=True)

    restore(params, init_snap)
    out = {
        "experiment": "N1_N2_real_Ouro_1.4B_79.7M",
        "init_hash": init_hash,
        "trainable_params": n_trainable,
        "elapsed_sec": time.time() - t0,
        "arms": arms_out,
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

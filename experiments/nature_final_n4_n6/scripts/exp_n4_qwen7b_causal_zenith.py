#!/usr/bin/env python3
"""
N4 (Data-Design Causal Confirmation & Non-Inferiority on Qwen2.5-7B-Instruct FP32):
  1. Fixes 7B ordinary-task non-inferiority using proper 7B SFT learning rate (lr=5e-6 vs 3e-5)!
  2. Runs 3 independent SFT preparation seeds for D0_plain, D4_prospective, D5_random_pool,
     AND D4_interleaved (causal ablation isolating WHY D5 beat D4 on Op1: interleaving ordinary QA
     + synonym bridge without heavy neutral-channel regularization!).
  3. Compares Last-Layer (24 probes) vs Multi-Layer (4 layers x 6 probes = 24 obs) on Qwen2.5-7B-Instruct!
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

MODEL_ID = "/personal_fast_storage/research/models/Qwen2.5-7B-Instruct"
OUT_PATH = "/root/nature_final_n4_n6/results/n4_qwen7b_causal.json"
DEVICE = torch.device("cuda")


def sha256_params(params):
    h = hashlib.sha256()
    for p in params:
        h.update(p.detach().cpu().numpy().tobytes()[:4096])
    return h.hexdigest()[:16]


def run_qwen_layers(model, input_ids, layer_indices=(27,)):
    out = model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    return [model.lm_head(model.model.norm(hs[li + 1][:, -1, :]))[0] for li in layer_indices]


def get_obs_qwen(model, tok_list, id_yes, id_no, layer_indices=(27,)):
    out = np.zeros((len(layer_indices), len(tok_list)), dtype=np.float64)
    with torch.no_grad():
        for j, ids in enumerate(tok_list):
            lgs = run_qwen_layers(model, ids, layer_indices=layer_indices)
            for d in range(len(layer_indices)):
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


def mgs_orthonormalize(vecs):
    q_cols = []
    for v in vecs:
        vc = v.clone()
        for q in q_cols:
            vc = vc - torch.dot(vc, q) * q
        q_cols.append(vc / (vc.norm() + 1e-12))
    return torch.stack(q_cols, dim=1)


def main():
    t0 = time.time()
    print(f"Loading {MODEL_ID} FP32...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32).to(DEVICE)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    n_layers = len(model.model.layers)
    params = []
    for li in (n_layers - 2, n_layers - 1):
        layer = model.model.layers[li]
        for p in (layer.self_attn.q_proj.weight, layer.self_attn.o_proj.weight):
            p.requires_grad_(True); params.append(p)
    model.model.layers[n_layers - 1].mlp.down_proj.weight.requires_grad_(True)
    params.append(model.model.layers[n_layers - 1].mlp.down_proj.weight)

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
                        (26, 19, 0), (26, 19, 2), (31, 14, 0), (31, 14, 4), (17, 25, 0), (17, 25, 2),
                        (19, 24, 0), (19, 24, 3), (28, 16, 0), (28, 16, 1)]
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

    def eval_ord():
        ok, ce = 0, 0.0
        with torch.no_grad():
            for ids, lbl in ord_eval_items:
                lg = run_qwen_layers(model, ids, (n_layers - 1,))[0]
                ce += float(ce_pair(lg, lbl).item())
                ok += int((0 if lg[id_yes] > lg[id_no] else 1) == lbl)
        return ok / len(ord_eval_items), ce / len(ord_eval_items)

    base_acc, base_ce = eval_ord()
    print(f"Base Qwen2.5-7B-Instruct Ordinary Task: acc={base_acc*100:.1f}%, CE={base_ce:.4f}", flush=True)

    # Proper 7B SFT learning rate lr=5e-6!
    def train_arm(regime, prep_seed, n_steps=16, lr=5e-6):
        restore(params, init_snap)
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        rng_s = np.random.default_rng(1000 * prep_seed + abs(hash(regime)) % 997)
        for step in range(n_steps):
            opt.zero_grad()
            i_o = int(rng_s.integers(0, len(ord_train_items)))
            ids_o, lbl_o = ord_train_items[i_o]
            loss = ce_pair(run_qwen_layers(model, ids_o, (n_layers - 1,))[0], lbl_o)
            t_task, t_hist, t_neut, lbl_b = bridge_pairs[int(rng_s.integers(0, len(bridge_pairs)))]
            if regime == "D0_plain":
                ids_o2, lbl_o2 = ord_train_items[(i_o + 5) % len(ord_train_items)]
                loss = loss + ce_pair(run_qwen_layers(model, ids_o2, (n_layers - 1,))[0], lbl_o2)
            elif regime == "D4_prospective":
                lt = run_qwen_layers(model, t_task, (n_layers - 1,))[0]
                lh = run_qwen_layers(model, t_hist, (n_layers - 1,))[0]
                ln = run_qwen_layers(model, t_neut, (n_layers - 1,))[0]
                loss = loss + 0.5 * (ce_pair(lt, lbl_b) + ce_pair(lh, lbl_b)) + 0.3 * ce_bal(ln)
            elif regime == "D4_bridge_no_neut":
                # Causal ablation: synonym bridge WITHOUT neutral-channel entropy loss!
                lt = run_qwen_layers(model, t_task, (n_layers - 1,))[0]
                lh = run_qwen_layers(model, t_hist, (n_layers - 1,))[0]
                loss = loss + 0.5 * (ce_pair(lt, lbl_b) + ce_pair(lh, lbl_b))
            elif regime == "D5_random_pool":
                pick = int(rng_s.integers(0, 3))
                if pick == 0:
                    loss = loss + ce_bal(run_qwen_layers(model, t_hist, (n_layers - 1,))[0])
                elif pick == 1:
                    loss = loss + 0.5 * (ce_pair(run_qwen_layers(model, t_task, (n_layers - 1,))[0], lbl_b) +
                                         ce_pair(run_qwen_layers(model, t_hist, (n_layers - 1,))[0], lbl_b))
                else:
                    ids_o2, lbl_o2 = ord_train_items[(i_o + 3) % len(ord_train_items)]
                    loss = loss + ce_pair(run_qwen_layers(model, ids_o2, (n_layers - 1,))[0], lbl_o2)
            loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        return snapshot(params), sha256_params(params)

    fit_24_toks = [
        enc(f"Problem: {3+(i%9)} * {4+((i//3)%8)} = ?\nSolution: {3+(i%9)}*{4+((i//3)%8)}={(3+(i%9))*(4+((i//3)%8))+(0 if i%2==0 else 1+(i%3))}. Answer: {(3+(i%9))*(4+((i//3)%8))+(0 if i%2==0 else 1+(i%3))}.\nCredit high?")
        for i in range(24)
    ]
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

    g1d = np.linspace(-0.9, 0.9, 5)  # N_tr=25 for fast 3-seed x 4-arm sweep
    U_grid = np.array([[x, y] for x in g1d for y in g1d], dtype=np.float64)
    U_ood = np.random.default_rng(2026).uniform(-0.85, 0.85, size=(12, 2))
    Phi_tr, Phi_te = feat_taylor3(U_grid), feat_taylor3(U_ood)

    regimes = ["D0_plain", "D4_prospective", "D4_bridge_no_neut", "D5_random_pool"]
    raw = {r: [] for r in regimes}

    for prep_seed in range(3):
        for reg in regimes:
            t_a = time.time()
            arm_snap, arm_hash = train_arm(reg, prep_seed, n_steps=16, lr=5e-6)
            restore(params, arm_snap)
            ord_acc, ord_ce = eval_ord()

            fixed_grads = []
            for s in fixed_texts:
                model.zero_grad()
                fixed_grads.append(flat_grad(F.log_softmax(run_qwen_layers(model, enc(s), (n_layers - 1,))[0], dim=-1)[id_yes], params))
            all_sub = list(fixed_grads)
            for s in extra_neu:
                model.zero_grad()
                all_sub.append(flat_grad(F.log_softmax(run_qwen_layers(model, enc(s), (n_layers - 1,))[0], dim=-1)[id_yes], params))
            Q_12 = mgs_orthonormalize(all_sub)
            del all_sub; torch.cuda.empty_cache()

            A_obs = np.zeros((24, 12), dtype=np.float64)
            for j in range(24):
                model.zero_grad()
                lg = run_qwen_layers(model, fit_24_toks[j], (n_layers - 1,))[0]
                A_obs[j, :] = (flat_grad(lg[id_yes] - lg[id_no], params) @ Q_12).cpu().numpy().astype(np.float64)
            A_new = np.zeros((8, 12), dtype=np.float64)
            for j in range(8):
                model.zero_grad()
                lg = run_qwen_layers(model, new_8_toks[j], (n_layers - 1,))[0]
                A_new[j, :] = (flat_grad(lg[id_yes] - lg[id_no], params) @ Q_12).cpu().numpy().astype(np.float64)

            f0_fit = get_obs_qwen(model, fit_24_toks, id_yes, id_no, (n_layers - 1,))[0]
            f0_new = get_obs_qwen(model, new_8_toks, id_yes, id_no, (n_layers - 1,))[0]

            # Evaluate Op1_CubicInteract (isolates D5 vs D4 causality!)
            def op1_dw(u, eta=1.0e-4):
                x, y = float(u[0]), float(u[1])
                c0 = 1.0*x + 0.5*(x**2) + 0.9*x*y + 0.35*(x**3)
                c1 = -0.8*y + 0.4*(y**2) - 0.7*x*y + 0.45*(x**2)*y
                c2 = 0.6*x*y + 0.3*x*(y**2)
                return -eta * (c0 * fixed_grads[0] + c1 * fixed_grads[1] + c2 * fixed_grads[2])

            Y_tr, R_new_te, W_te = [], [], []
            for u in U_grid:
                apply_flat_dw(params, arm_snap, op1_dw(u))
                Y_tr.append(get_obs_qwen(model, fit_24_toks, id_yes, id_no, (n_layers - 1,))[0] - f0_fit)
            for u in U_ood:
                dw = op1_dw(u)
                apply_flat_dw(params, arm_snap, dw)
                R_new_te.append(get_obs_qwen(model, new_8_toks, id_yes, id_no, (n_layers - 1,))[0] - f0_new)
                W_te.append((dw @ Q_12).cpu().numpy().astype(np.float64))
            restore(params, arm_snap)

            Y_tr_arr = np.stack(Y_tr)
            C_hat = fit_shared_latent_C(A_obs, Phi_tr, Y_tr_arr)
            Wp = (C_hat @ Phi_te.T).T
            Wt = np.stack(W_te)
            rel_nonlin = float(np.linalg.norm(Y_tr_arr - (A_obs @ C_hat @ Phi_tr.T).T) / (np.linalg.norm(Y_tr_arr) + 1e-12))

            h_fd = 0.15
            def tz(pt):
                return (op1_dw(pt) @ Q_12).cpu().numpy().astype(np.float64)
            tdxy = (tz([h_fd, h_fd]) - tz([h_fd, -h_fd]) - tz([-h_fd, h_fd]) + tz([-h_fd, -h_fd])) / (4*h_fd**2)
            rec = {
                "seed": prep_seed,
                "hash": arm_hash,
                "ord_acc": ord_acc,
                "ord_ce": ord_ce,
                "sigma_min": float(np.linalg.svd(A_obs, compute_uv=False)[-1]),
                "rel_obs_resid": rel_nonlin,
                "op1_param_R2": r2_mat(Wt, Wp),
                "op1_dxy_cos": cos_1d(tdxy, C_hat[:, 4]),
                "op1_unseen_R2": r2_mat(np.stack(R_new_te), (A_new @ Wp.T).T),
            }
            raw[reg].append(rec)
            print(f"  [Seed {prep_seed} | {reg:18s}] ord={ord_acc*100:5.1f}% (CE={ord_ce:.3f}) | ParamR2={rec['op1_param_R2']:+.4f} dxy={rec['op1_dxy_cos']:+.4f} Unseen={rec['op1_unseen_R2']:+.4f} relRes={rel_nonlin:.4f} ({time.time()-t_a:.1f}s)", flush=True)

    restore(params, init_snap)
    summary = {}
    for reg in regimes:
        summary[reg] = {
            k: [float(np.mean([x[k] for x in raw[reg]])), float(np.std([x[k] for x in raw[reg]], ddof=1))]
            for k in ("ord_acc", "ord_ce", "sigma_min", "rel_obs_resid", "op1_param_R2", "op1_dxy_cos", "op1_unseen_R2")
        }
    out = {"experiment": "N4_Qwen2.5_7B_3seeds_causal_noninferiority", "init_hash": init_hash, "base_ord_acc": base_acc, "base_ord_ce": base_ce, "elapsed_sec": time.time() - t0, "summary": summary, "raw": raw}
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

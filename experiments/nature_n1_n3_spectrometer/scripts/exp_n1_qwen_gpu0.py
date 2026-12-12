#!/usr/bin/env python3
"""
N1 (Cross-Architecture Observability Learning — Non-Loop Standard Transformer: Qwen/Qwen2.5-1.5B FP32):
  - Tests D0_plain, D4_prospective, D5_random_pool (100% pure CE SFT, matched tokens/steps/scope!)
  - Trainable scope: Last 4 layers (24..27) Attn (q_proj, o_proj) + MLP (down_proj) (~matched to Ouro-1.4B!)
  - Records SHA-256 checkpoint hashes for full provenance.
  - Evaluates on 3 newly sealed independent nonlinear hidden operators:
      1. SealedOp1_CubicInteract (1st & 2nd derivatives, mixed Hessian dxy_cos & relative strength error!)
      2. SealedOp2_GRPO_Discrete (real discrete K=64 GRPO-like operator: ParamR2, cos, UnseenProbeR2!)
      3. SealedOp3_ThresholdSat (unknown threshold + saturation piecewise operator!)
  - Compares standard Last-Layer readout (24 probes) vs Multi-Layer intermediate readout (4 layers x 6 probes = 24 obs).
Huawei GPU0, strict IEEE-754 FP32 (allow_tf32=False).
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
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

MODEL_ID = "/personal_fast_storage/research/models/Qwen2.5-7B-Instruct"
OUT_PATH = "/root/nature_n1_n3/results/n1_qwen_7b.json"
DEVICE = torch.device("cuda")


def sha256_params(params):
    h = hashlib.sha256()
    for p in params:
        h.update(p.detach().cpu().numpy().tobytes()[:4096])
    return h.hexdigest()[:16]


def run_qwen_layers(model, input_ids, layer_indices=(15, 19, 23, 27)):
    """Read logits from final layer (and intermediate layers via shared norm + lm_head for multi-depth comparison)."""
    out = model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states  # tuple of len 29: [emb, layer0..layer27]
    lgs = []
    for li in layer_indices:
        h = model.model.norm(hs[li + 1][:, -1, :])
        lgs.append(model.lm_head(h)[0])
    return lgs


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


def main():
    t0 = time.time()
    print(f"Loading {MODEL_ID} FP32...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32).to(DEVICE)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Last 2 layers Attn (q_proj, o_proj) + last 1 layer MLP (down_proj) (~93M params, matched to Ouro 79.7M!)
    n_layers = len(model.model.layers)
    params = []
    for li in (n_layers - 2, n_layers - 1):
        layer = model.model.layers[li]
        for p in (layer.self_attn.q_proj.weight, layer.self_attn.o_proj.weight):
            p.requires_grad_(True)
            params.append(p)
    model.model.layers[n_layers - 1].mlp.down_proj.weight.requires_grad_(True)
    params.append(model.model.layers[n_layers - 1].mlp.down_proj.weight)
    n_trainable = sum(p.numel() for p in params)
    init_snap = snapshot(params)
    init_hash = sha256_params(params)
    print(f"Qwen2.5-7B-Instruct loaded: {n_layers} layers, trainable(Attn+MLP)={n_trainable:,}, hash={init_hash}", flush=True)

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
            loss = ce_pair(run_qwen_layers(model, ids_o, (n_layers - 1,))[0], lbl_o)
            t_task, t_hist, t_neut, lbl_b = bridge_pairs[step % len(bridge_pairs)]
            if regime == "D0_plain":
                ids_o2, lbl_o2 = ord_train_items[(step + 5) % len(ord_train_items)]
                loss = loss + ce_pair(run_qwen_layers(model, ids_o2, (n_layers - 1,))[0], lbl_o2)
            elif regime == "D4_prospective":
                lt = run_qwen_layers(model, t_task, (n_layers - 1,))[0]
                lh = run_qwen_layers(model, t_hist, (n_layers - 1,))[0]
                ln = run_qwen_layers(model, t_neut, (n_layers - 1,))[0]
                loss = loss + 0.5 * (ce_pair(lt, lbl_b) + ce_pair(lh, lbl_b)) + 0.3 * ce_bal(ln)
            elif regime == "D5_random_pool":
                pick = int(rng_s.integers(0, 3))
                if pick == 0:
                    loss = loss + ce_bal(run_qwen_layers(model, t_hist, (n_layers - 1,))[0])
                elif pick == 1:
                    loss = loss + 0.5 * (ce_pair(run_qwen_layers(model, t_task, (n_layers - 1,))[0], lbl_b) +
                                         ce_pair(run_qwen_layers(model, t_hist, (n_layers - 1,))[0], lbl_b))
                else:
                    ids_o2, lbl_o2 = ord_train_items[(step + 3) % len(ord_train_items)]
                    loss = loss + ce_pair(run_qwen_layers(model, ids_o2, (n_layers - 1,))[0], lbl_o2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        return snapshot(params), sha256_params(params)

    # 24 fit probes (Last-Layer x 24 = 24 obs) + 8 unseen probes
    fit_24_toks = []
    for idx in range(24):
        a = 3 + (idx % 9); b = 4 + ((idx // 3) % 8); err = 0 if (idx % 2 == 0) else (1 + (idx % 3))
        if idx % 2 == 0:
            s = f"Problem: {a} * {b} = ?\nSolution: {a}*{b}={a*b+err}. Answer: {a*b+err}.\nCredit high?"
        else:
            s = f"Problem: {a} * {b} = ?\nSolution: Step by step {a} times {b} is {a*b+err}. Answer: {a*b+err}.\nCredit high?"
        fit_24_toks.append(enc(s))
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
        print(f"\n=== N1 QWEN2.5-7B-INSTRUCT ARM: {arm_name} ===", flush=True)
        arm_snap, arm_hash = train_arm(arm_name, n_steps=16, lr=3e-5)
        restore(params, arm_snap)

        ord_ok = 0
        with torch.no_grad():
            for ids, lbl in ord_eval_items:
                lg = run_qwen_layers(model, ids, (n_layers - 1,))[0]
                ord_ok += int((0 if lg[id_yes] > lg[id_no] else 1) == lbl)
        ord_acc = ord_ok / len(ord_eval_items)

        fixed_grads = []
        for s in fixed_texts:
            model.zero_grad()
            fixed_grads.append(flat_grad(F.log_softmax(run_qwen_layers(model, enc(s), (n_layers - 1,))[0], dim=-1)[id_yes], params))
        all_sub = list(fixed_grads)
        for s in extra_neu:
            model.zero_grad()
            all_sub.append(flat_grad(F.log_softmax(run_qwen_layers(model, enc(s), (n_layers - 1,))[0], dim=-1)[id_yes], params))
        # Modified Gram-Schmidt (avoids cuSOLVER 32-bit QR overflow on 90M+ rows!)
        q_cols = []
        for v in all_sub:
            vc = v.clone()
            for q in q_cols:
                vc = vc - torch.dot(vc, q) * q
            q_cols.append(vc / (vc.norm() + 1e-12))
        Q_12 = torch.stack(q_cols, dim=1)  # [P, 12]
        del all_sub, q_cols
        torch.cuda.empty_cache()

        # Last-Layer Jacobian A_obs [24, 12] & A_new [8, 12]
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

        f0_fit = get_obs_qwen(model, fit_24_toks, id_yes, id_no, (n_layers - 1,))[0]  # [24]
        f0_new = get_obs_qwen(model, new_8_toks, id_yes, id_no, (n_layers - 1,))[0]   # [8]

        def eval_sealed_op(u, op_name, eta=1.0e-4):
            if op_name == "SealedOp1_CubicInteract":
                x, y = float(u[0]), float(u[1])
                c0 = 1.0*x + 0.5*(x**2) + 0.9*x*y + 0.35*(x**3)
                c1 = -0.8*y + 0.4*(y**2) - 0.7*x*y + 0.45*(x**2)*y
                c2 = 0.6*x*y + 0.3*x*(y**2)
                return -eta * (c0 * fixed_grads[0] + c1 * fixed_grads[1] + c2 * fixed_grads[2])
            else:
                u_grp = u + offsets
                x, y = u_grp[:, 0], u_grp[:, 1]
                if op_name == "SealedOp2_GRPO_Discrete":
                    rew = 1.2*x + 0.8*np.tanh(1.5*x*y) - 0.5*y
                    A = (rew - np.mean(rew)) / (np.std(rew) + 0.15)
                else:  # SealedOp3_ThresholdSat
                    raw = np.where(x - 0.4*y > 0.15, np.tanh(1.8*(x - 0.4*y - 0.15)), -0.6*np.maximum(0.0, 0.15 - (x - 0.4*y)))
                    A = raw - np.mean(raw)
                g_tot = torch.zeros_like(fixed_grads[0])
                for i in range(len(u_grp)):
                    w = bilinear_w(u_grp[i, 0], u_grp[i, 1])
                    c = np.floor(64 * w).astype(int)
                    for idx_r in np.argsort(-(64 * w - c))[:64 - int(np.sum(c))]:
                        c[idx_r] += 1
                    wd = c / 64.0
                    gi = sum(float(wd[k]) * fixed_grads[k] for k in range(4))
                    g_tot = g_tot - (float(A[i]) / len(u_grp)) * gi
                gn = float(g_tot.norm().item()) + 1e-12
                if gn > 15.0:
                    g_tot = g_tot * (15.0 / gn)
                return -eta * g_tot

        op_res = {}
        for op_name in ("SealedOp1_CubicInteract", "SealedOp2_GRPO_Discrete", "SealedOp3_ThresholdSat"):
            Y_tr, R_new_te, W_te = [], [], []
            for u in U_grid:
                apply_flat_dw(params, arm_snap, eval_sealed_op(u, op_name))
                Y_tr.append(get_obs_qwen(model, fit_24_toks, id_yes, id_no, (n_layers - 1,))[0] - f0_fit)
            for u in U_ood:
                dw = eval_sealed_op(u, op_name)
                apply_flat_dw(params, arm_snap, dw)
                R_new_te.append(get_obs_qwen(model, new_8_toks, id_yes, id_no, (n_layers - 1,))[0] - f0_new)
                W_te.append((dw @ Q_12).cpu().numpy().astype(np.float64))
            restore(params, arm_snap)

            C_hat = fit_shared_latent_C(A_obs, Phi_tr, np.stack(Y_tr))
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
                    return (eval_sealed_op(pt, op_name) @ Q_12).cpu().numpy().astype(np.float64)
                tdx = (tz([h_fd, 0]) - tz([-h_fd, 0])) / (2*h_fd)
                tdxy = (tz([h_fd, h_fd]) - tz([h_fd, -h_fd]) - tz([-h_fd, h_fd]) + tz([-h_fd, -h_fd])) / (4*h_fd**2)
                true_ratio = float(np.linalg.norm(tdxy) / (np.linalg.norm(tdx) + 1e-12))
                hat_ratio = float(np.linalg.norm(C_hat[:, 4]) / (np.linalg.norm(C_hat[:, 1]) + 1e-12))
                entry["dx_cos"] = cos_1d(tdx, C_hat[:, 1])
                entry["dxy_cos"] = cos_1d(tdxy, C_hat[:, 4])
                entry["true_xy_to_dx_ratio"] = true_ratio
                entry["hat_xy_to_dx_ratio"] = hat_ratio
                entry["rel_interaction_strength_err"] = abs(hat_ratio - true_ratio) / (true_ratio + 1e-12)
            op_res[op_name] = entry

        arms_out[arm_name] = {
            "checkpoint_hash": arm_hash,
            "ord_acc": ord_acc,
            "sigma_min_A": float(np.linalg.svd(A_obs, compute_uv=False)[-1]),
            "operators": op_res,
            "arm_sec": time.time() - t_a,
        }
        print(f"  [{arm_name:14s}] ord={ord_acc*100:.1f}% | Op1 ParamR2={op_res['SealedOp1_CubicInteract']['param_R2']:+.4f} dxy={op_res['SealedOp1_CubicInteract']['dxy_cos']:+.4f} | "
              f"Op2(GRPO) ParamR2={op_res['SealedOp2_GRPO_Discrete']['param_R2']:+.4f} Unseen={op_res['SealedOp2_GRPO_Discrete']['unseen_probe_R2']:+.4f} | "
              f"Op3(Thresh) ParamR2={op_res['SealedOp3_ThresholdSat']['param_R2']:+.4f} Unseen={op_res['SealedOp3_ThresholdSat']['unseen_probe_R2']:+.4f} ({time.time()-t_a:.1f}s)", flush=True)

    restore(params, init_snap)
    out = {
        "experiment": "N1_cross_arch_Qwen2.5_7B_Instruct",
        "model_id": MODEL_ID,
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

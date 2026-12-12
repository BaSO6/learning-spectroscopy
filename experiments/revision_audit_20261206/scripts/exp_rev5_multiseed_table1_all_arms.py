#!/usr/bin/env python3
"""
Revision Experiment 5 (huawei-current GPU0, Ouro-1.4B FP32):
  Complete 3-Seed Table 1 Control Matrix across ALL 4 prepared recipes
  (D0_plain, D0_compute_matched, D4_prospective, D5_random_pool) + W0_untouched,
  using explicit deterministic seeds (0, 1, 2) instead of PYTHONHASHSEED!
  Reports exact mean +/- std of R^2, rel_l2, sigma_min, kappa(A), ||R_nl||_F, and ||R_nl||_F / sigma_min.
"""
import json
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ["HF_HUB_OFFLINE"] = "1"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

MODEL_PATH = "ByteDance/Ouro-1.4B"
OUT_PATH = "/home/ma-user/revision_audit_20261206/results/rev5_multiseed_table1_all_arms.json"
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
DEVICE = torch.device("cuda:0")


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
        0.5 * (x**2), x * y, 0.5 * (y**2),
        (x**3) / 6.0, 0.5 * (x**2) * y, 0.5 * x * (y**2), (y**3) / 6.0,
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


def main():
    t0 = time.time()
    print(f"Loading Ouro-1.4B FP32 on {DEVICE}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.float32, trust_remote_code=True, local_files_only=True).to(DEVICE)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    params = []
    for li in (20, 21, 22, 23):
        layer = model.model.layers[li]
        for p in (layer.self_attn.q_proj.weight, layer.self_attn.o_proj.weight, layer.mlp.down_proj.weight):
            p.requires_grad_(True)
            params.append(p)
    init_snap = snapshot(params)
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

    REGIME_SEED_OFFSET = {"W0_untouched": 0, "D0_plain": 10, "D0_compute_matched": 20, "D4_prospective": 30, "D5_random_pool": 40}

    def train_arm(regime, seed=0, n_steps=16, lr=3e-5):
        restore(params, init_snap)
        if regime == "W0_untouched":
            return snapshot(params)
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        rng_s = np.random.default_rng(1000 + REGIME_SEED_OFFSET[regime] * 100 + seed * 37)
        ord_perm = np.arange(len(ord_train_items)) if seed == 0 else rng_s.permutation(len(ord_train_items))
        br_perm = np.arange(len(bridge_pairs)) if seed == 0 else rng_s.permutation(len(bridge_pairs))
        for step in range(n_steps):
            opt.zero_grad()
            ids_o, lbl_o = ord_train_items[int(ord_perm[step % len(ord_train_items)])]
            loss = ce_pair(run_ouro_R_loops(model, ids_o, R=4)[-1], lbl_o)
            t_task, t_hist, t_neut, lbl_b = bridge_pairs[int(br_perm[step % len(bridge_pairs)])]
            if regime == "D0_plain":
                ids_o2, lbl_o2 = ord_train_items[int(ord_perm[(step + 5) % len(ord_train_items)])]
                loss = loss + ce_pair(run_ouro_R_loops(model, ids_o2, R=4)[-1], lbl_o2)
            elif regime == "D0_compute_matched":
                ids_o2, lbl_o2 = ord_train_items[int(ord_perm[(step + 3) % len(ord_train_items)])]
                ids_o3, lbl_o3 = ord_train_items[int(ord_perm[(step + 6) % len(ord_train_items)])]
                ids_o4, lbl_o4 = ord_train_items[int(ord_perm[(step + 9) % len(ord_train_items)])]
                loss = (loss
                        + 0.5 * ce_pair(run_ouro_R_loops(model, ids_o2, R=4)[-1], lbl_o2)
                        + 0.5 * ce_pair(run_ouro_R_loops(model, ids_o3, R=4)[-1], lbl_o3)
                        + 0.3 * ce_pair(run_ouro_R_loops(model, ids_o4, R=4)[-1], lbl_o4))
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
                    ids_o2, lbl_o2 = ord_train_items[int(ord_perm[(step + 3) % len(ord_train_items)])]
                    loss = loss + ce_pair(run_ouro_R_loops(model, ids_o2, R=4)[-1], lbl_o2)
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
    fit_6_toks = [enc(s) for s in [
        "Problem: 7 * 8 = ?\nSolution: 7*8=56. Answer: 56.\nCredit high?",
        "Problem: 7 * 8 = ?\nSolution: 7*8=53. Answer: 58.\nCredit high?",
        "Problem: 9 * 4 = ?\nSolution: Step by step 9 times 4 is 36. Answer: 36.\nCredit high?",
        "Problem: 9 * 4 = ?\nSolution: Step by step 9 times 4 is 33. Answer: 38.\nCredit high?",
        "Problem: 8 * 5 = ?\nSolution: 8*5=40. Answer: 42.\nCredit high?",
        "Problem: 8 * 5 = ?\nSolution: 8*5=37. Answer: 40.\nCredit high?",
    ]]

    # Build 3 canonical update sources from seed 0 of D0, D4, D5
    snaps_all = {}
    src_grads = {}
    regimes = ["D0_plain", "D0_compute_matched", "D4_prospective", "D5_random_pool"]
    snaps_all[("W0_untouched", 0)] = train_arm("W0_untouched", seed=0)
    for reg in regimes:
        for sd in (0, 1, 2):
            snaps_all[(reg, sd)] = train_arm(reg, seed=sd)
            if sd == 0 and reg in ("D0_plain", "D4_prospective", "D5_random_pool"):
                restore(params, snaps_all[(reg, 0)])
                gs = []
                for s in fixed_texts:
                    model.zero_grad()
                    gs.append(flat_grad(F.log_softmax(run_ouro_R_loops(model, enc(s), R=4)[-1], dim=-1)[id_yes], params))
                src_grads[reg] = gs

    g1d = np.linspace(-0.9, 0.9, 5)
    U_grid = np.array([[x, y] for x in g1d for y in g1d], dtype=np.float64)
    U_ood = np.random.default_rng(2026).uniform(-0.85, 0.85, size=(12, 2))
    Phi_tr, Phi_te = feat_taylor3(U_grid), feat_taylor3(U_ood)

    def make_source_updates(src_name):
        gs = src_grads[src_name]
        Q_src, _ = torch.linalg.qr(torch.stack(gs, dim=1))
        def raw_dw(u):
            x, y = float(u[0]), float(u[1])
            c0 = 1.0*x + 0.5*(x**2) + 0.9*x*y + 0.35*(x**3)
            c1 = -0.8*y + 0.4*(y**2) - 0.7*x*y + 0.45*(x**2)*y
            c2 = 0.6*x*y + 0.3*x*(y**2)
            c3 = -0.5*x + 0.4*y
            return c0*gs[0] + c1*gs[1] + c2*gs[2] + c3*gs[3]
        dws_tr = [raw_dw(u) for u in U_grid]
        dws_te = [raw_dw(u) for u in U_ood]
        rms = float(np.sqrt(np.mean([float(d.norm().item())**2 for d in dws_tr]))) + 1e-12
        scale = 0.015 / rms
        dws_tr = [d * scale for d in dws_tr]
        dws_te = [d * scale for d in dws_te]
        Wt_tr = np.stack([(d @ Q_src).cpu().numpy().astype(np.float64) for d in dws_tr])
        Wt_te = np.stack([(d @ Q_src).cpu().numpy().astype(np.float64) for d in dws_te])
        return Q_src, dws_tr, Wt_tr, Wt_te

    sources = ["D0_plain", "D4_prospective", "D5_random_pool"]
    raw_res = {reg: {src: [] for src in sources} for reg in ["W0_untouched"] + regimes}

    for src in sources:
        Q_src, dws_tr, Wt_tr, Wt_te = make_source_updates(src)
        print(f"\n=== Source: {src} ===", flush=True)
        for reg in ["W0_untouched"] + regimes:
            seeds = [0] if reg == "W0_untouched" else [0, 1, 2]
            for sd in seeds:
                restore(params, snaps_all[(reg, sd)])
                f0 = get_R_obs(model, fit_6_toks, id_yes, id_no, R=8)
                A = np.zeros((48, 4), dtype=np.float64)
                for j in range(6):
                    for d in range(8):
                        model.zero_grad()
                        lg = run_ouro_R_loops(model, fit_6_toks[j], R=d + 1)[-1]
                        A[d*6 + j, :] = (flat_grad(lg[id_yes] - lg[id_no], params) @ Q_src).cpu().numpy().astype(np.float64)
                Y_tr = []
                for dw in dws_tr:
                    apply_flat_dw(params, snaps_all[(reg, sd)], dw)
                    Y_tr.append((get_R_obs(model, fit_6_toks, id_yes, id_no, R=8) - f0).reshape(-1))
                restore(params, snaps_all[(reg, sd)])
                Y_tr = np.stack(Y_tr)
                R_nl = Y_tr - Wt_tr @ A.T
                sv = np.linalg.svd(A, compute_uv=False)
                C_hat = fit_shared_latent_C(A, Phi_tr, Y_tr)
                Wp_te = (C_hat @ Phi_te.T).T
                r2_v = r2_mat(Wt_te, Wp_te)
                rel_v = float(np.mean(np.linalg.norm(Wt_te - Wp_te, axis=1)) / (np.mean(np.linalg.norm(Wt_te, axis=1)) + 1e-12))
                nl_frob = float(np.linalg.norm(R_nl, "fro"))
                raw_res[reg][src].append({
                    "seed": sd,
                    "param_R2": r2_v,
                    "rel_l2_err": rel_v,
                    "sigma_min": float(sv[-1]),
                    "cond_num": float(sv[0] / (sv[-1] + 1e-12)),
                    "nl_rem_frob": nl_frob,
                    "eff_inv_bound": float(nl_frob / (sv[-1] + 1e-12)),
                })
            r2s = [x["param_R2"] for x in raw_res[reg][src]]
            errs = [x["rel_l2_err"] for x in raw_res[reg][src]]
            bnds = [x["eff_inv_bound"] for x in raw_res[reg][src]]
            print(f"  Rcv {reg:18s} | R2={np.mean(r2s):+.4f}±{np.std(r2s):.4f} | relErr={np.mean(errs)*100:5.1f}%±{np.std(errs)*100:4.1f}% | ||R_nl||/smin={np.mean(bnds):.4f}", flush=True)

    # Aggregate across all 3 sources per receiver
    summary = {}
    print("\n=== AGGREGATE ACROSS ALL 3 SOURCES (3 SEEDS PER PREPARED RECIPE) ===", flush=True)
    for reg in ["W0_untouched"] + regimes:
        per_seed_means = []
        per_seed_mins = []
        per_seed_errs = []
        n_sd = 1 if reg == "W0_untouched" else 3
        for sd_i in range(n_sd):
            vals = [raw_res[reg][s][sd_i]["param_R2"] for s in sources]
            ers = [raw_res[reg][s][sd_i]["rel_l2_err"] for s in sources]
            per_seed_means.append(float(np.mean(vals)))
            per_seed_mins.append(float(np.min(vals)))
            per_seed_errs.append(float(np.mean(ers)))
        summary[reg] = {
            "mean_R2": float(np.mean(per_seed_means)),
            "std_R2": float(np.std(per_seed_means)),
            "worst_source_mean_R2": float(np.mean(per_seed_mins)),
            "worst_source_std_R2": float(np.std(per_seed_mins)),
            "mean_rel_l2": float(np.mean(per_seed_errs)),
            "std_rel_l2": float(np.std(per_seed_errs)),
        }
        print(f"  {reg:18s} | Mean R2={summary[reg]['mean_R2']:.4f}±{summary[reg]['std_R2']:.4f} | Worst-src R2={summary[reg]['worst_source_mean_R2']:.4f}±{summary[reg]['worst_source_std_R2']:.4f} | Mean relErr={summary[reg]['mean_rel_l2']*100:.1f}%±{summary[reg]['std_rel_l2']*100:.1f}%", flush=True)

    with open(OUT_PATH, "w") as f:
        json.dump({"experiment": "Rev5_MultiSeed_Table1_All_Arms_Ouro_1.4B", "elapsed_sec": time.time() - t0, "summary": summary, "raw": raw_res}, f, indent=2)
    print(f"\nSaved to {OUT_PATH} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

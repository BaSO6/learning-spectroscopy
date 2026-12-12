#!/usr/bin/env python3
"""
Revision Experiment 1 (Zenith GPU0, Ouro-1.4B FP32):
  1. Complete Mechanistic Decomposition of Table 1 (resolving the sigma_min paradox):
     - Full singular value spectrum, condition number kappa(A), Frobenius norm ||A||_F
     - Exact finite-displacement nonlinear remainder ||R_nl||_F = ||Y - Z A^T||_F
     - Relative curvature error ||R_nl||_F / ||Z A^T||_F
     - Effective inverse error bound ||R_nl||_F / sigma_min(A)
     - OLS vs CV-ridge vs linear-oracle decomposition (curvature vs regularization bias)
  2. Rigorous Controls for Table 1:
     - W0_untouched (raw pretrained baseline, 0 prep steps)
     - D0_compute_matched (4 forward passes/step + matched loss weight 2.3)
     - D4_prospective across 3 independent preparation seeds (seed 0, 1, 2)
  3. Capability Preservation Benchmark:
     - Held-out arithmetic accuracy (12 items)
     - General LM Perplexity on 16 unseen diverse paragraphs
     - General factual/reasoning Yes/No QA accuracy (12 items)
"""
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

MODEL_PATH = "/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B"
OUT_PATH = "/root/revision_audit_20261206/results/rev1_table1_mechanistic_controls.json"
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

    best_lam, best_mult, best_cv = 1e-4 * s_a_max * s_p_max, 1e-4, float("inf")
    for mult in (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        lam = mult * s_a_max * s_p_max
        cv = 0.0
        for fi in range(5):
            vi = folds[fi]
            ti = np.concatenate([folds[j] for j in range(5) if j != fi])
            C_f = solve_C(Phi_tr[ti], Y_tr[ti], lam)
            cv += float(np.sum((Y_tr[vi] - (A_obs @ C_f @ Phi_tr[vi].T).T)**2))
        if cv < best_cv:
            best_cv, best_lam, best_mult = cv, lam, mult
    C_ridge = solve_C(Phi_tr, Y_tr, best_lam)
    C_ols = solve_C(Phi_tr, Y_tr, 0.0)
    return C_ridge, C_ols, best_mult, best_lam


def r2_mat(yt, yp):
    mse = float(np.mean((yt - yp)**2))
    var = float(np.mean((yt - np.mean(yt, axis=0, keepdims=True))**2)) + 1e-18
    return float(1.0 - mse / var)


def rel_l2(yt, yp):
    l2 = float(np.mean(np.linalg.norm(yt - yp, axis=1)))
    return l2, float(l2 / (np.mean(np.linalg.norm(yt, axis=1)) + 1e-12))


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

    # Diverse general LM paragraphs for perplexity evaluation (capability preservation)
    ppl_texts = [
        "The discovery of the cosmic microwave background radiation in 1965 provided compelling evidence for the Big Bang theory of the universe.",
        "Photosynthesis converts light energy into chemical energy by synthesizing glucose from carbon dioxide and water inside plant chloroplasts.",
        "In computer science, dynamic programming solves complex optimization problems by breaking them down into overlapping subproblems and caching intermediate results.",
        "The Treaty of Westphalia in 1648 ended the Thirty Years War in Europe and established the modern principle of state sovereignty.",
        "Shakespeare wrote Hamlet around the year 1600, exploring themes of revenge, madness, moral corruption, and political intrigue in Denmark.",
        "Gradient descent updates model parameters iteratively in the opposite direction of the loss gradient to find local or global minima.",
        "Coral reefs are among the most biodiverse marine ecosystems on Earth, supporting thousands of species of fish, invertebrates, and algae.",
        "The Industrial Revolution began in Great Britain in the late eighteenth century, driven by steam power, mechanized textile manufacturing, and coal mining.",
        "Antibiotics target essential bacterial processes such as cell wall synthesis or protein translation, making them ineffective against viral infections.",
        "A prime number is an integer greater than one that has no positive divisors other than one and itself.",
        "In Python, list comprehensions provide a concise syntax for constructing new lists by applying an expression to each element of an iterable.",
        "Tectonic plates move slowly over the Earth's asthenosphere, causing earthquakes, volcanic eruptions, and the formation of mountain ranges along their boundaries.",
        "Central banks adjust benchmark interest rates to manage inflation, stabilize currency values, and support sustainable employment growth.",
        "The human hippocampus plays a critical role in consolidating short-term memories into long-term declarative memory and supporting spatial navigation.",
        "Maxwell's equations unify electricity and magnetism into a single classical theory of electromagnetism and predict the existence of electromagnetic waves.",
        "Fermentation is an anaerobic metabolic process in which microorganisms convert sugars into acids, gases, or alcohol without requiring oxygen.",
    ]
    ppl_toks = [enc(t) for t in ppl_texts]

    # General factual Yes/No QA items (unrelated to arithmetic)
    qa_items = [
        (enc("Question: Is Paris the capital of France? Answer:"), 0),
        (enc("Question: Is Tokyo the capital of Brazil? Answer:"), 1),
        (enc("Question: Does water freeze at zero degrees Celsius under standard pressure? Answer:"), 0),
        (enc("Question: Is the Earth larger than the Sun? Answer:"), 1),
        (enc("Question: Are whales mammals? Answer:"), 0),
        (enc("Question: Is gold lighter than aluminum? Answer:"), 1),
        (enc("Question: Does a triangle have three sides? Answer:"), 0),
        (enc("Question: Did World War II end in 1918? Answer:"), 1),
        (enc("Question: Is oxygen required for human aerobic respiration? Answer:"), 0),
        (enc("Question: Is Python a compiled assembly language? Answer:"), 1),
        (enc("Question: Does light travel faster than sound in air? Answer:"), 0),
        (enc("Question: Is Antarctica located in the Northern Hemisphere? Answer:"), 1),
    ]

    def eval_capabilities():
        model.model.total_ut_steps = 4
        with torch.no_grad():
            # 1. Held-out arithmetic accuracy
            ord_ok = 0
            for ids, lbl in ord_eval_items:
                lg = run_ouro_R_loops(model, ids, R=4)[-1]
                ord_ok += int((0 if lg[id_yes] > lg[id_no] else 1) == lbl)
            ord_acc = ord_ok / len(ord_eval_items)

            # 2. General LM perplexity
            total_nll, total_toks = 0.0, 0
            for ids in ppl_toks:
                model.model.total_ut_steps = 4
                loss = model(input_ids=ids, labels=ids, use_cache=False).loss
                n_t = ids.shape[1] - 1
                total_nll += float(loss.item()) * n_t
                total_toks += n_t
            ppl = float(math.exp(total_nll / max(total_toks, 1)))

            # 3. General factual QA accuracy
            qa_ok = 0
            for ids, lbl in qa_items:
                lg = run_ouro_R_loops(model, ids, R=4)[-1]
                qa_ok += int((0 if lg[id_yes] > lg[id_no] else 1) == lbl)
            qa_acc = qa_ok / len(qa_items)
        return {"ord_eval_acc": ord_acc, "general_ppl": ppl, "general_qa_acc": qa_acc}

    def ce_pair(lg, lbl):
        return F.cross_entropy(torch.stack([lg[id_yes], lg[id_no]]).unsqueeze(0), torch.tensor([lbl], device=DEVICE))

    def ce_bal(lg):
        p = torch.stack([lg[id_yes], lg[id_no]]).unsqueeze(0)
        return 0.5 * (F.cross_entropy(p, torch.tensor([0], device=DEVICE)) + F.cross_entropy(p, torch.tensor([1], device=DEVICE)))

    def train_arm(regime, n_steps=16, lr=3e-5, seed=0):
        restore(params, init_snap)
        if regime == "W0_untouched":
            return snapshot(params)
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        rng_s = np.random.default_rng(100 + abs(hash(regime)) % 1000 + seed * 97)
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
                # Strictly matched to D4: 4 forward passes/step and identical total loss weight (1.0 + 0.5 + 0.5 + 0.3 = 2.3)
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

    rcv_specs = [
        ("W0_untouched", "W0_untouched", 0),
        ("D0_plain", "D0_plain", 0),
        ("D0_compute_matched", "D0_compute_matched", 0),
        ("D4_seed0", "D4_prospective", 0),
        ("D4_seed1", "D4_prospective", 1),
        ("D4_seed2", "D4_prospective", 2),
        ("D5_random_pool", "D5_random_pool", 0),
    ]

    snaps = {}
    capabilities = {}
    src_grads = {}
    for label, regime, seed in rcv_specs:
        print(f"Preparing {label}...", flush=True)
        snaps[label] = train_arm(regime, n_steps=16, lr=3e-5, seed=seed)
        restore(params, snaps[label])
        capabilities[label] = eval_capabilities()
        print(f"  {label}: {capabilities[label]}", flush=True)
        if label in ("D0_plain", "D4_seed0", "D5_random_pool"):
            gs = []
            for s in fixed_texts:
                model.zero_grad()
                gs.append(flat_grad(F.log_softmax(run_ouro_R_loops(model, enc(s), R=4)[-1], dim=-1)[id_yes], params))
            src_grads[label] = gs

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

    sources = ["D0_plain", "D4_seed0", "D5_random_pool"]
    receivers = [x[0] for x in rcv_specs]
    results_matrix = {s: {} for s in sources}

    for src in sources:
        Q_src, dws_tr, Wt_tr, Wt_te = make_source_updates(src)
        print(f"\n=== Source: {src} ===", flush=True)
        for rcv in receivers:
            restore(params, snaps[rcv])
            f0_rcv = get_R_obs(model, fit_6_toks, id_yes, id_no, R=8)
            A_rcv = np.zeros((48, 4), dtype=np.float64)
            for j in range(6):
                for d in range(8):
                    model.zero_grad()
                    lg = run_ouro_R_loops(model, fit_6_toks[j], R=d + 1)[-1]
                    A_rcv[d*6 + j, :] = (flat_grad(lg[id_yes] - lg[id_no], params) @ Q_src).cpu().numpy().astype(np.float64)

            Y_tr = []
            for dw in dws_tr:
                apply_flat_dw(params, snaps[rcv], dw)
                Y_tr.append((get_R_obs(model, fit_6_toks, id_yes, id_no, R=8) - f0_rcv).reshape(-1))
            restore(params, snaps[rcv])
            Y_tr = np.stack(Y_tr)  # [25, 48]

            # Exact linear prediction vs true finite-displacement observation
            Y_lin = Wt_tr @ A_rcv.T  # [25, 48]
            R_nl = Y_tr - Y_lin      # Exact nonlinear curvature remainder!

            sv = np.linalg.svd(A_rcv, compute_uv=False)
            s_max, s_min = float(sv[0]), float(sv[-1])
            cond_num = float(s_max / (s_min + 1e-12))
            frob_A = float(np.linalg.norm(A_rcv, "fro"))
            nl_rem_frob = float(np.linalg.norm(R_nl, "fro"))
            lin_sig_frob = float(np.linalg.norm(Y_lin, "fro"))
            rel_nl_rem = float(nl_rem_frob / (lin_sig_frob + 1e-12))
            eff_inv_bound = float(nl_rem_frob / (s_min + 1e-12))
            # Per-sample mean ||r_i|| / sigma_min(A) vs ||z_i||
            per_sample_nl = float(np.mean(np.linalg.norm(R_nl, axis=1)))
            per_sample_z = float(np.mean(np.linalg.norm(Wt_tr, axis=1)))
            norm_inv_bound = float((per_sample_nl / (s_min + 1e-12)) / (per_sample_z + 1e-12))

            C_ridge, C_ols, best_mult, best_lam = fit_shared_latent_C(A_rcv, Phi_tr, Y_tr)
            Wp_ridge = (C_ridge @ Phi_te.T).T
            Wp_ols = (C_ols @ Phi_te.T).T

            # Linear oracle (pure regularization bias with 0 curvature!)
            C_lin_ridge, _, _, _ = fit_shared_latent_C(A_rcv, Phi_tr, Y_lin)
            Wp_lin_oracle = (C_lin_ridge @ Phi_te.T).T

            r2_ridge = r2_mat(Wt_te, Wp_ridge)
            l2_ridge, rel_ridge = rel_l2(Wt_te, Wp_ridge)
            r2_ols = r2_mat(Wt_te, Wp_ols)
            _, rel_ols = rel_l2(Wt_te, Wp_ols)
            r2_lin_oracle = r2_mat(Wt_te, Wp_lin_oracle)
            _, rel_lin_oracle = rel_l2(Wt_te, Wp_lin_oracle)

            entry = {
                "param_R2": r2_ridge,
                "rel_l2_err": rel_ridge,
                "mean_l2_err": l2_ridge,
                "ols_param_R2": r2_ols,
                "ols_rel_l2_err": rel_ols,
                "linear_oracle_R2": r2_lin_oracle,
                "linear_oracle_rel_l2": rel_lin_oracle,
                "svd_A": [float(x) for x in sv],
                "sigma_min": s_min,
                "sigma_max": s_max,
                "cond_num": cond_num,
                "frob_A": frob_A,
                "nl_rem_frob": nl_rem_frob,
                "lin_sig_frob": lin_sig_frob,
                "rel_nl_rem": rel_nl_rem,
                "eff_inv_bound": eff_inv_bound,
                "norm_inv_bound": norm_inv_bound,
                "best_ridge_mult": best_mult,
            }
            results_matrix[src][rcv] = entry
            print(
                f"  Rcv {rcv:18s} | R2={r2_ridge:+.4f} (OLS={r2_ols:+.4f}, LinOrac={r2_lin_oracle:+.4f}) "
                f"| smin={s_min:5.2f}, smax={s_max:6.1f}, kappa={cond_num:5.2f} "
                f"| ||R_nl||={nl_rem_frob:6.3f}, relNL={rel_nl_rem*100:5.2f}%, ||R_nl||/smin={eff_inv_bound:.4f}",
                flush=True,
            )

    out = {
        "experiment": "Rev1_Table1_Mechanistic_And_Controls_Ouro_1.4B",
        "elapsed_sec": time.time() - t0,
        "capabilities": capabilities,
        "matrix": results_matrix,
    }
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {OUT_PATH} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

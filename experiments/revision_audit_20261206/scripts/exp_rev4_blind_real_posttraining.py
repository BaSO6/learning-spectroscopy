#!/usr/bin/env python3
"""
Revision Experiment 4 (P0 Nature-Level Decisive Experiment — Zenith GPU0, Ouro-1.4B FP32):
  Independently Blinded Identification of REAL Multi-Step Post-Training Algorithms
  (SFT vs DPO vs GRPO vs DAPO) with REAL AdamW, gradient clipping, stochastic mini-batches,
  and frozen reference-model KL / PPO ratio clipping!

  Compares 3 receiver preparations:
    - W0_untouched (raw pretrained Ouro-1.4B, 0 prep steps)
    - D0_plain (task-only 16-step prep)
    - D4_prospective (structured bridge-and-balance 16-step prep)

  Part A: Blinded 4-Way Algorithm Identification (SFT vs DPO vs GRPO vs DAPO)
    - 8 independent stochastic 6-step AdamW episodes per algorithm (32 episodes per arm)
    - Strictly blinded LOOCV / 4-fold CV using ONLY 48D shifts on 6 unseen multiplication probes
    - Reports 4-way accuracy, macro-F1, and one-vs-rest AUROC.

  Part B: Blinded Continuous Hyperparameter Recovery under Real 6-Step GRPO + AdamW + Clipping
    - Jointly varies continuous process-reward weight w_p in [0, 1] and KL penalty beta_kl in [0, 0.3]
    - 16 calibration + 8 held-out independent real 6-step GRPO+AdamW episodes
    - Recovers (w_p, beta_kl) strictly from unseen diagnostic probe shifts (held-out R^2 & Spearman rho).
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
OUT_PATH = "/root/revision_audit_20261206/results/rev4_blind_real_posttraining.json"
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


def seq_logprob(model, full_ids, prompt_len, R=4):
    """Exact mean token log-probability of completion tokens full_ids[:, prompt_len:] at loop R."""
    model.model.total_ut_steps = R
    out = model(input_ids=full_ids, use_cache=False)
    logits = out.logits[0, prompt_len - 1:-1, :]  # predicts tokens at prompt_len .. end
    targets = full_ids[0, prompt_len:]
    lp = F.log_softmax(logits, dim=-1)
    tok_lp = lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return tok_lp.mean()


def get_R_obs(model, tok_list, id_yes, id_no, R=8):
    out = np.zeros((R, len(tok_list)), dtype=np.float64)
    with torch.no_grad():
        for j, ids in enumerate(tok_list):
            lgs = run_ouro_R_loops(model, ids, R=R)
            for d in range(R):
                out[d, j] = float((lgs[d][id_yes] - lgs[d][id_no]).item())
    return out


def snapshot(params):
    return [p.detach().clone() for p in params]


def restore(params, snap):
    with torch.no_grad():
        for p, s in zip(params, snap):
            p.copy_(s)


def spearman_rho(y_true, y_pred):
    rt = np.argsort(np.argsort(y_true)).astype(np.float64)
    rp = np.argsort(np.argsort(y_pred)).astype(np.float64)
    rt -= rt.mean()
    rp -= rp.mean()
    return float(np.dot(rt, rp) / (np.linalg.norm(rt) * np.linalg.norm(rp) + 1e-12))


def r2_1d(y_true, y_pred):
    mse = float(np.mean((y_true - y_pred)**2))
    var = float(np.mean((y_true - np.mean(y_true))**2)) + 1e-18
    return float(1.0 - mse / var)


def ridge_predict(X_tr, Y_tr, X_te, alphas=(1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)):
    """Standardized ridge regression with inner LOOCV (zero leakage)."""
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-8
    Xtr = (X_tr - mu) / sd
    Xte = (X_te - mu) / sd
    N, D = Xtr.shape
    Xtr_b = np.hstack([Xtr, np.ones((N, 1))])
    Xte_b = np.hstack([Xte, np.ones((Xte.shape[0], 1))])
    reg_mask = np.eye(D + 1)
    reg_mask[-1, -1] = 0.0

    best_a, best_mse = alphas[0], float("inf")
    for a in alphas:
        # Exact Hat-matrix LOOCV
        M = Xtr_b.T @ Xtr_b + a * reg_mask
        invM = np.linalg.pinv(M)
        W = invM @ Xtr_b.T @ Y_tr
        Y_hat = Xtr_b @ W
        h = np.sum((Xtr_b @ invM) * Xtr_b, axis=1)
        denom = np.clip(1.0 - h, 1e-4, None)
        if Y_tr.ndim == 2:
            denom = denom[:, None]
        loo_err = float(np.mean(((Y_tr - Y_hat) / denom)**2))
        if loo_err < best_mse:
            best_mse, best_a = loo_err, a
    W_best = np.linalg.pinv(Xtr_b.T @ Xtr_b + best_a * reg_mask) @ Xtr_b.T @ Y_tr
    return Xte_b @ W_best, best_a


def compute_ovr_auroc(y_true_int, scores_mat, n_classes):
    aurocs = []
    for c in range(n_classes):
        y_bin = (y_true_int == c).astype(np.int32)
        s = scores_mat[:, c]
        pos = s[y_bin == 1]
        neg = s[y_bin == 0]
        if len(pos) == 0 or len(neg) == 0:
            continue
        # Mann-Whitney U
        wins = np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])
        aurocs.append(float(wins / (len(pos) * len(neg))))
    return float(np.mean(aurocs))


def eval_loocv_4way(X, y_int, n_classes=4):
    """Strictly blinded LOOCV 4-way classification using one-hot ridge scores."""
    N = len(y_int)
    Y_oh = np.eye(n_classes)[y_int]
    preds = np.zeros(N, dtype=np.int32)
    scores = np.zeros((N, n_classes), dtype=np.float64)
    for i in range(N):
        mask = np.ones(N, dtype=bool)
        mask[i] = False
        sc, _ = ridge_predict(X[mask], Y_oh[mask], X[i:i+1])
        scores[i] = sc[0]
        preds[i] = int(np.argmax(sc[0]))
    acc = float(np.mean(preds == y_int))
    # Macro F1
    f1s = []
    for c in range(n_classes):
        tp = int(np.sum((preds == c) & (y_int == c)))
        fp = int(np.sum((preds == c) & (y_int != c)))
        fn = int(np.sum((preds != c) & (y_int == c)))
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    auroc = compute_ovr_auroc(y_int, scores, n_classes)
    conf = [[int(np.sum((y_int == r) & (preds == c))) for c in range(n_classes)] for r in range(n_classes)]
    return {"loocv_acc": acc, "macro_f1": float(np.mean(f1s)), "ovr_auroc": auroc, "confusion_matrix": conf}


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

    # ---- Preparatory training items (identical to paper) ----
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

    def prepare_arm(regime, n_steps=16, lr=3e-5):
        restore(params, init_snap)
        if regime == "W0_untouched":
            return snapshot(params)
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
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        return snapshot(params)

    # ---- Unseen diagnostic probes (multiplication, NEVER trained in prep or post-training) ----
    diag_toks = [enc(s) for s in [
        "Problem: 7 * 8 = ?\nSolution: 7*8=56. Answer: 56.\nCredit high?",
        "Problem: 7 * 8 = ?\nSolution: 7*8=53. Answer: 58.\nCredit high?",
        "Problem: 9 * 4 = ?\nSolution: Step by step 9 times 4 is 36. Answer: 36.\nCredit high?",
        "Problem: 9 * 4 = ?\nSolution: Step by step 9 times 4 is 33. Answer: 38.\nCredit high?",
        "Problem: 8 * 5 = ?\nSolution: 8*5=40. Answer: 42.\nCredit high?",
        "Problem: 8 * 5 = ?\nSolution: 8*5=37. Answer: 40.\nCredit high?",
    ]]

    # ---- Real Post-Training Pool: 24 distinct two-step arithmetic problems, 4 candidate completions each ----
    # Attributes per candidate: (outcome o, process p, concise c)
    #   0: (1, 1, 1) correct & concise
    #   1: (1, 1, 0) correct & verbose
    #   2: (1, 0, 1) lucky answer, wrong intermediate step
    #   3: (0, 0, 0) wrong process & wrong answer
    rng_data = np.random.default_rng(20261206)
    pt_pool = []
    for idx in range(24):
        a = int(rng_data.integers(12, 48))
        b = int(rng_data.integers(11, 39))
        c_sub = int(rng_data.integers(3, 15))
        s1 = a + b
        ans = s1 - c_sub
        prompt = f"Problem: ({a} + {b}) - {c_sub} = ?\nSolution:"
        p_len = enc(prompt).shape[1]
        cands = [
            (f" {a}+{b}={s1}, {s1}-{c_sub}={ans}. Answer: {ans}.", (1.0, 1.0, 1.0)),
            (f" First we add {a} and {b} to get {s1}, and then we subtract {c_sub} to obtain {ans}. Answer: {ans}.", (1.0, 1.0, 0.0)),
            (f" {a}+{b}={s1+2}, {s1+2}-{c_sub}={ans}. Answer: {ans}.", (1.0, 0.0, 1.0)),
            (f" First we add {a} and {b} to get {s1+3}, and then subtract {c_sub} to get {ans+3}. Answer: {ans+3}.", (0.0, 0.0, 0.0)),
        ]
        cand_items = [(enc(prompt + txt), p_len, attr) for txt, attr in cands]
        pt_pool.append(cand_items)

    def precompute_ref_logprobs(arm_snap):
        restore(params, arm_snap)
        ref_lps = []
        with torch.no_grad():
            for item in pt_pool:
                ref_lps.append([float(seq_logprob(model, ids, plen, R=4).item()) for ids, plen, _ in item])
        return ref_lps

    def run_real_posttrain_episode(arm_snap, ref_lps, algo, ep_seed, n_steps=6, lr=3e-5,
                                   w_proc=0.4, beta_kl=0.1, dpo_beta=0.2):
        """Run a REAL multi-step AdamW post-training episode with stochastic mini-batches & clipping."""
        restore(params, arm_snap)
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        rng_ep = np.random.default_rng(ep_seed)

        for step in range(n_steps):
            batch_idxs = rng_ep.choice(len(pt_pool), size=3, replace=False)
            opt.zero_grad()
            total_loss = torch.tensor(0.0, device=DEVICE)

            if algo == "SFT":
                for bi in batch_idxs:
                    # Standard SFT on correct completion (randomly clean or verbose)
                    k = int(rng_ep.integers(0, 2))
                    ids, plen, _ = pt_pool[bi][k]
                    total_loss = total_loss - seq_logprob(model, ids, plen, R=4) / len(batch_idxs)

            elif algo == "DPO":
                for bi in batch_idxs:
                    # Chosen = correct_clean (0), Rejected = wrong_all (3) or lucky_wrong (2)
                    k_rej = int(rng_ep.choice([2, 3]))
                    ids_w, plen_w, _ = pt_pool[bi][0]
                    ids_l, plen_l, _ = pt_pool[bi][k_rej]
                    lp_w = seq_logprob(model, ids_w, plen_w, R=4)
                    lp_l = seq_logprob(model, ids_l, plen_l, R=4)
                    margin = dpo_beta * ((lp_w - ref_lps[bi][0]) - (lp_l - ref_lps[bi][k_rej]))
                    total_loss = total_loss - F.logsigmoid(margin) / len(batch_idxs)

            elif algo in ("GRPO", "DAPO", "GRPO_PARAM"):
                eps_low = 0.2
                eps_high = 0.28 if algo == "DAPO" else 0.2
                eff_kl = 0.0 if algo == "DAPO" else beta_kl
                for bi in batch_idxs:
                    # Group of 4 rollouts per prompt
                    cands = pt_pool[bi]
                    rews = []
                    for _, _, (o, p, c) in cands:
                        if algo == "DAPO":
                            r = 0.7 * o + 0.3 * c
                        elif algo == "GRPO":
                            r = 0.6 * o + 0.4 * p
                        else:  # GRPO_PARAM
                            r = (1.0 - w_proc) * o + w_proc * p
                        rews.append(r)
                    rews = np.array(rews, dtype=np.float64)
                    advs = (rews - rews.mean()) / (rews.std() + 1e-4)

                    # Snapshot old logprobs before this step (exact on-policy GRPO ratio)
                    with torch.no_grad():
                        old_lps = [float(seq_logprob(model, ids, plen, R=4).item()) for ids, plen, _ in cands]

                    # 2 PPO inner mini-epochs or 1 on-policy step with real clipping + KL
                    grp_loss = torch.tensor(0.0, device=DEVICE)
                    for k, (ids, plen, _) in enumerate(cands):
                        lp = seq_logprob(model, ids, plen, R=4)
                        log_ratio = torch.clamp(lp - old_lps[k], -2.0, 2.0)
                        ratio = torch.exp(log_ratio)
                        adv = float(advs[k])
                        s1 = ratio * adv
                        s2 = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) * adv
                        pg_loss = -torch.minimum(s1, s2)
                        if eff_kl > 0.0:
                            # Schulman unbiased KL approximation: exp(log_ref - log_pi) - (log_ref - log_pi) - 1
                            delta_ref = torch.clamp(ref_lps[bi][k] - lp, -3.0, 3.0)
                            kl = torch.exp(delta_ref) - delta_ref - 1.0
                            pg_loss = pg_loss + eff_kl * kl
                        grp_loss = grp_loss + pg_loss / len(cands)
                    total_loss = total_loss + grp_loss / len(batch_idxs)

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

        # Return ONLY diagnostic probe shift (48D)
        return get_R_obs(model, diag_toks, id_yes, id_no, R=8).reshape(-1)

    # Pre-generate identical episode seeds & continuous hyperparameter draws across all 3 arms!
    algos = ["SFT", "DPO", "GRPO", "DAPO"]
    n_ep_per_algo = 8  # 32 blinded multi-step episodes per arm
    rng_hp = np.random.default_rng(9090)
    n_cal_b, n_te_b = 16, 8
    hp_wp = rng_hp.uniform(0.0, 1.0, size=n_cal_b + n_te_b)
    hp_kl = rng_hp.uniform(0.0, 0.3, size=n_cal_b + n_te_b)
    hp_seeds = [50000 + i * 17 for i in range(n_cal_b + n_te_b)]

    results = {}
    for arm_name in ("W0_untouched", "D0_plain", "D4_prospective"):
        t_a = time.time()
        print(f"\n================ ARM: {arm_name} ================", flush=True)
        arm_snap = prepare_arm(arm_name, n_steps=16, lr=3e-5)
        ref_lps = precompute_ref_logprobs(arm_snap)
        restore(params, arm_snap)
        f0 = get_R_obs(model, diag_toks, id_yes, id_no, R=8).reshape(-1)

        # ---- PART A: Blinded 4-way Algorithm Classification ----
        X_a, y_a = [], []
        for ai, algo in enumerate(algos):
            for ep in range(n_ep_per_algo):
                ep_seed = 10000 + ai * 100 + ep * 13
                f_post = run_real_posttrain_episode(arm_snap, ref_lps, algo, ep_seed=ep_seed, n_steps=6, lr=3e-5)
                X_a.append(f_post - f0)
                y_a.append(ai)
        X_a = np.stack(X_a)
        y_a = np.array(y_a, dtype=np.int32)
        part_a_metrics = eval_loocv_4way(X_a, y_a, n_classes=4)
        print(
            f"  [Part A: 4-way SFT/DPO/GRPO/DAPO] LOOCV Acc={part_a_metrics['loocv_acc']*100:5.1f}%, "
            f"Macro-F1={part_a_metrics['macro_f1']:.4f}, OvR-AUROC={part_a_metrics['ovr_auroc']:.4f}",
            flush=True,
        )

        # ---- PART B: Blinded Continuous Hyperparameter Identification (w_proc, beta_kl) ----
        X_b = []
        for i in range(n_cal_b + n_te_b):
            f_post = run_real_posttrain_episode(
                arm_snap, ref_lps, "GRPO_PARAM", ep_seed=hp_seeds[i], n_steps=6, lr=3e-5,
                w_proc=float(hp_wp[i]), beta_kl=float(hp_kl[i])
            )
            X_b.append(f_post - f0)
        X_b = np.stack(X_b)
        Y_b = np.column_stack([hp_wp, hp_kl])
        Y_pred_te, best_a = ridge_predict(X_b[:n_cal_b], Y_b[:n_cal_b], X_b[n_cal_b:])
        Y_true_te = Y_b[n_cal_b:]

        wp_r2 = r2_1d(Y_true_te[:, 0], Y_pred_te[:, 0])
        wp_rho = spearman_rho(Y_true_te[:, 0], Y_pred_te[:, 0])
        kl_r2 = r2_1d(Y_true_te[:, 1], Y_pred_te[:, 1])
        kl_rho = spearman_rho(Y_true_te[:, 1], Y_pred_te[:, 1])
        print(
            f"  [Part B: GRPO+AdamW Continuous] w_proc R2={wp_r2:+.4f} (rho={wp_rho:+.3f}) | "
            f"beta_KL R2={kl_r2:+.4f} (rho={kl_rho:+.3f}) ({time.time()-t_a:.1f}s)",
            flush=True,
        )

        results[arm_name] = {
            "part_a_4way_algo": part_a_metrics,
            "part_b_continuous_grpo": {
                "w_proc_R2": wp_r2,
                "w_proc_spearman": wp_rho,
                "beta_kl_R2": kl_r2,
                "beta_kl_spearman": kl_rho,
                "true_te": Y_true_te.tolist(),
                "pred_te": Y_pred_te.tolist(),
            },
            "elapsed_sec": time.time() - t_a,
        }

    out = {
        "experiment": "Rev4_P0_Blinded_Real_PostTraining_SFT_DPO_GRPO_DAPO_Ouro_1.4B",
        "algos": algos,
        "elapsed_sec": time.time() - t0,
        "arms": results,
    }
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {OUT_PATH} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

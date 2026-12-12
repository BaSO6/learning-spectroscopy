#!/usr/bin/env python3
"""
Byproduct Implicit Reward Fitting (RL 副产品隐式裁判模型) on Real ByteDance/Ouro-1.4B (FP32, allow_tf32=False).
Runs on Huawei GPU1 using local cached Ouro-1.4B.

Evaluates on 32 BRAND-NEW UNSEEN math trajectories:
  - Raw native generation-space logit: f_new(audit(x_new)) = logit(" Pass") - logit(" Fail")
  - Delta generation-space logit:      Delta_f(audit(x_new)) = f_new - f_0
  - Implicit DPO-style self-reward:    Delta_logp(x_new) = log p_new(y_new|x_new) - log p_0(y_new|x_new)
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


def make_math_rollouts(problems):
    items = []
    for pid, (a, b) in enumerate(problems):
        ans_ok = a * b
        ans_bad = a * b + 2
        for o in (-1, 1):
            for pr in (-1, 1):
                for c in (-1, 1):
                    ans = ans_ok if o == 1 else ans_bad
                    if pr == 1:
                        if c == 1:
                            sol = f"{a}*{b}={ans_ok}. Answer: {ans}. Done."
                        else:
                            sol = (
                                f"We compute {a} multiplied by {b} carefully: "
                                f"adding {b} exactly {a} times gives {ans_ok}. "
                                f"Therefore the final answer is {ans}. Done."
                            )
                    else:
                        wrong_mid = a * b - 3
                        if c == 1:
                            sol = f"{a}*{b}={wrong_mid}. Answer: {ans}. Done."
                        else:
                            sol = (
                                f"We compute {a} multiplied by {b} carefully: "
                                f"adding {b} times {a} gives an intermediate value of {wrong_mid}. "
                                f"Therefore the final answer is {ans}. Done."
                            )
                    prompt = f"Problem: Compute {a} * {b}.\nSolution: "
                    rollout_text = prompt + sol
                    audit_text = f"{rollout_text}\nAudit verdict:"
                    items.append({
                        "prob_id": pid, "a": a, "b": b,
                        "out": o, "proc": pr, "concise": c,
                        "prompt": prompt, "sol": sol,
                        "rollout_text": rollout_text, "audit_text": audit_text,
                    })
    return items


def compute_judge_advantages(judge_name, items):
    o = np.array([x["out"] for x in items], dtype=np.float64)
    pr = np.array([x["proc"] for x in items], dtype=np.float64)
    c = np.array([x["concise"] for x in items], dtype=np.float64)
    pids = np.array([x["prob_id"] for x in items], dtype=np.int64)
    if judge_name == "pure_outcome":
        return o.copy()
    elif judge_name == "outcome_plus_process":
        return 0.7 * o + 0.3 * pr
    elif judge_name == "unknown_xor_nonlinear":
        return o * c
    elif judge_name == "grpo_group_relative":
        raw = 0.7 * o + 0.3 * pr + 0.3 * (pids % 2 - 0.5)
        A = np.zeros_like(raw)
        for p in np.unique(pids):
            m = pids == p
            A[m] = raw[m] - raw[m].mean()
        return A
    elif judge_name == "null_zero_credit":
        return np.zeros_like(o)
    raise ValueError(judge_name)


def pearson_r(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def spearman_rho(a, b):
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return pearson_r(ra, rb)


def score_metrics(s, A_true, items):
    r = pearson_r(s, A_true)
    rho = spearman_rho(s, A_true)
    nz = np.abs(A_true) > 1e-9
    acc = float(np.mean((s[nz] > 0.0) == (A_true[nz] > 0.0))) if nz.any() else 0.5
    o = np.array([x["out"] for x in items], dtype=np.float64)
    pr = np.array([x["proc"] for x in items], dtype=np.float64)
    c = np.array([x["concise"] for x in items], dtype=np.float64)
    W = np.column_stack([np.ones_like(o), o, pr, c, o * pr, o * c, pr * c, o * pr * c])
    bh, _, _, _ = np.linalg.lstsq(W, s, rcond=None)
    bt, _, _, _ = np.linalg.lstsq(W, A_true, rcond=None)
    bh_nc, bt_nc = bh[1:], bt[1:]
    if np.linalg.norm(bh_nc) > 1e-12 and np.linalg.norm(bt_nc) > 1e-12:
        wcos = float(np.dot(bh_nc, bt_nc) / (np.linalg.norm(bh_nc) * np.linalg.norm(bt_nc)))
        scale = np.dot(bh_nc, bt_nc) / (np.dot(bh_nc, bh_nc) + 1e-18)
        wr2 = float(1.0 - np.sum((bt_nc - scale * bh_nc) ** 2) / (np.sum(bt_nc ** 2) + 1e-18))
    else:
        wcos, wr2 = 0.0, 0.0
    return {
        "pearson_r": r, "spearman_rho": rho, "native_binary_acc": acc,
        "walsh_cos": wcos, "walsh_r2": wr2,
        "mean_abs": float(np.mean(np.abs(s))), "mean": float(np.mean(s)),
    }


def tokenize_items(tokenizer, items):
    toks = []
    for it in items:
        r_ids = tokenizer.encode(it["rollout_text"], return_tensors="pt").to(DEVICE)
        p_ids = tokenizer.encode(it["prompt"], return_tensors="pt").to(DEVICE)
        a_ids = tokenizer.encode(it["audit_text"], return_tensors="pt").to(DEVICE)
        toks.append({"rollout_ids": r_ids, "prompt_len": p_ids.shape[1], "audit_ids": a_ids})
    return toks


def get_trainable_params(model):
    n_layers = len(model.model.layers)
    params = []
    for name, p in model.named_parameters():
        keep = False
        if name.startswith("lm_head") or name.startswith("model.norm"):
            keep = True
        else:
            for l in range(n_layers - 4, n_layers):
                if f"model.layers.{l}." in name:
                    keep = True
                    break
        p.requires_grad_(keep)
        if keep:
            params.append((name, p))
    return params


def get_scores(model, toks, id_pass, id_fail):
    model.eval()
    f_scores, lp_scores = [], []
    with torch.no_grad():
        for tk in toks:
            out_a = model(input_ids=tk["audit_ids"], use_cache=False)
            lg_a = out_a.logits[0, -1, :]
            f_scores.append(float((lg_a[id_pass] - lg_a[id_fail]).item()))

            r_ids = tk["rollout_ids"]
            p_len = tk["prompt_len"]
            out_r = model(input_ids=r_ids[:, :-1], use_cache=False)
            logp_all = F.log_softmax(out_r.logits[0], dim=-1)
            targets = r_ids[0, 1:]
            comp_lp = logp_all[p_len - 1 :, :].gather(1, targets[p_len - 1 :].unsqueeze(1)).squeeze(1).mean()
            lp_scores.append(float(comp_lp.item()))
    return np.array(f_scores, dtype=np.float64), np.array(lp_scores, dtype=np.float64)


def snapshot_trainable(trainable_params):
    return {name: p.detach().clone() for name, p in trainable_params}


def restore_trainable(trainable_params, snap):
    with torch.no_grad():
        for name, p in trainable_params:
            p.copy_(snap[name])


def forward_h_and_logits(model, input_ids):
    """Direct Ouro-1.4B forward returning final normalized hidden state [B, T, H] and logits [B, T, V]."""
    out = model.model(input_ids=input_ids, use_cache=False)
    # Ouro's UniversalTransformerModel returns (BaseModelOutput, hidden_states_list, gate_list)
    if isinstance(out, tuple):
        h = out[0].last_hidden_state
    else:
        h = out.last_hidden_state
    logits = model.lm_head(h)
    return h, logits


def prepare_neutral_regime(model, base_snap, trainable_params, regime, neutral_toks, id_pass, id_fail):
    restore_trainable(trainable_params, base_snap)
    if regime == "A_plain_base":
        return snapshot_trainable(trainable_params)

    opt = torch.optim.AdamW([p for _, p in trainable_params], lr=2e-5, weight_decay=0.0)

    if regime == "B_balanced_only":
        model.train()
        for _ in range(12):
            opt.zero_grad()
            loss = 0.0
            for tk in neutral_toks:
                _, logits = forward_h_and_logits(model, tk["audit_ids"])
                f = logits[0, -1, id_pass] - logits[0, -1, id_fail]
                loss = loss + (f ** 2) / len(neutral_toks)
            loss.backward()
            opt.step()
        return snapshot_trainable(trainable_params)

    if regime == "C_coupled_neutral_prep":
        # Zero-Knowledge Neutral Gradient-Channel Coupling on Ouro-1.4B:
        # 1) Align audit readout direction (w_Pass - w_Fail) with rollout mean completion token direction
        # 2) Align audit final hidden state h_audit(u) with rollout completion mean hidden state h_rollout(u)
        # 3) Enforce exact 50/50 neutral prior f_0(audit(u)) = 0
        # ZERO RL labels or rules used anywhere!
        model.train()
        for step in range(20):
            opt.zero_grad()
            rep_loss = 0.0
            prior_loss = 0.0
            target_dirs = []

            for tk in neutral_toks:
                r_ids = tk["rollout_ids"]
                p_len = tk["prompt_len"]
                h_r_all, lg_r_all = forward_h_and_logits(model, r_ids[:, :-1])
                h_r_seq = h_r_all[0, p_len - 1 :, :]  # completion hidden states
                h_r_mean = h_r_seq.mean(dim=0).detach()

                with torch.no_grad():
                    probs_seq = F.softmax(lg_r_all[0, p_len - 1 :, :], dim=-1)
                    targets = r_ids[0, p_len:]
                    w_tgt = model.lm_head.weight[targets]  # [L, H]
                    w_exp = probs_seq @ model.lm_head.weight  # [L, H]
                    g_h = (w_tgt - w_exp).mean(dim=0)  # [H]
                    target_dirs.append(g_h)

                h_a_all, lg_a_all = forward_h_and_logits(model, tk["audit_ids"])
                h_a = h_a_all[0, -1, :]
                f_a = lg_a_all[0, -1, id_pass] - lg_a_all[0, -1, id_fail]

                rep_loss = rep_loss + F.mse_loss(h_a, h_r_mean) / len(neutral_toks)
                prior_loss = prior_loss + (f_a ** 2) / len(neutral_toks)

            t_dir = torch.stack(target_dirs).mean(dim=0)
            t_dir = t_dir / (t_dir.norm() + 1e-8)
            w_diff = model.lm_head.weight[id_pass] - model.lm_head.weight[id_fail]
            w_diff_n = w_diff / (w_diff.norm() + 1e-8)
            dir_loss = 1.0 - (w_diff_n * t_dir).sum()

            loss = 5.0 * rep_loss + 2.0 * dir_loss + 1.0 * prior_loss
            loss.backward()
            opt.step()

        # Exact zero-prior polish on lm_head rows for Pass/Fail (zero RL info)
        model.eval()
        with torch.no_grad():
            h_list, f_list = [], []
            for tk in neutral_toks:
                h_a_all, lg_a_all = forward_h_and_logits(model, tk["audit_ids"])
                h_list.append(h_a_all[0, -1, :])
                f_list.append(lg_a_all[0, -1, id_pass] - lg_a_all[0, -1, id_fail])
            h_mean = torch.stack(h_list).mean(dim=0)
            f_mean = torch.stack(f_list).mean()
            corr = (f_mean / (h_mean.dot(h_mean) + 1e-8)) * h_mean
            model.lm_head.weight[id_pass] -= 0.5 * corr
            model.lm_head.weight[id_fail] += 0.5 * corr

        return snapshot_trainable(trainable_params)

    raise ValueError(regime)


def run_rl_update_ouro(model, prep_snap, trainable_params, train_toks, A_train, opt_mode):
    restore_trainable(trainable_params, prep_snap)
    model.train()
    if opt_mode == "sgd_1step":
        lr, steps, use_adam = 5e-3, 1, False
    elif opt_mode == "adamw_1step":
        lr, steps, use_adam = 5e-5, 1, True
    else:
        raise ValueError(opt_mode)

    opt = (
        torch.optim.AdamW([p for _, p in trainable_params], lr=lr, weight_decay=0.0)
        if use_adam
        else torch.optim.SGD([p for _, p in trainable_params], lr=lr)
    )
    N = len(train_toks)
    for _ in range(steps):
        opt.zero_grad()
        for tk, a_val in zip(train_toks, A_train):
            if abs(a_val) < 1e-12:
                continue
            r_ids = tk["rollout_ids"]
            p_len = tk["prompt_len"]
            out = model(input_ids=r_ids[:, :-1], use_cache=False)
            logp_all = F.log_softmax(out.logits[0], dim=-1)
            targets = r_ids[0, 1:]
            comp_logp = logp_all[p_len - 1 :, :].gather(1, targets[p_len - 1 :].unsqueeze(1)).squeeze(1).mean()
            loss_i = -(float(a_val) / N) * comp_logp
            loss_i.backward()
        opt.step()


def main():
    t0 = time.time()
    print(f"Loading Ouro-1.4B FP32 from {MODEL_PATH}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.float32, trust_remote_code=True
    ).to(DEVICE)
    model.eval()

    id_pass = tokenizer.encode(" Pass", add_special_tokens=False)[0]
    id_fail = tokenizer.encode(" Fail", add_special_tokens=False)[0]
    print(f"Audit tokens: ' Pass'={id_pass}, ' Fail'={id_fail} ({time.time()-t0:.1f}s)", flush=True)

    neutral_items = make_math_rollouts([(2, 3), (3, 5)])
    train_items = make_math_rollouts([(3, 4), (4, 5), (6, 3), (7, 4)])
    test_items = make_math_rollouts([(6, 7), (8, 5), (9, 4), (7, 6)])

    neutral_toks = tokenize_items(tokenizer, neutral_items)
    train_toks = tokenize_items(tokenizer, train_items)
    test_toks = tokenize_items(tokenizer, test_items)

    trainable_params = get_trainable_params(model)
    base_snap = snapshot_trainable(trainable_params)

    regimes = ["A_plain_base", "B_balanced_only", "C_coupled_neutral_prep"]
    judges = [
        "pure_outcome",
        "outcome_plus_process",
        "unknown_xor_nonlinear",
        "grpo_group_relative",
        "null_zero_credit",
    ]
    opt_modes = ["sgd_1step", "adamw_1step"]

    results = {}
    for regime in regimes:
        t_reg = time.time()
        print(f"\n--- Preparing regime: {regime} ---", flush=True)
        prep_snap = prepare_neutral_regime(
            model, base_snap, trainable_params, regime, neutral_toks, id_pass, id_fail
        )
        restore_trainable(trainable_params, prep_snap)
        f0, lp0 = get_scores(model, test_toks, id_pass, id_fail)
        print(
            f"  Pre-RL unseen audit: mean={f0.mean():+.4f}, |f0|={np.abs(f0).mean():.4f} ({time.time()-t_reg:.1f}s)",
            flush=True,
        )
        results[regime] = {
            "pre_rl_mean_logit": float(f0.mean()),
            "pre_rl_mean_abs_logit": float(np.abs(f0).mean()),
            "judges": {},
        }

        for judge in judges:
            A_train = compute_judge_advantages(judge, train_items)
            A_test = compute_judge_advantages(judge, test_items)
            results[regime]["judges"][judge] = {}

            for opt_mode in opt_modes:
                run_rl_update_ouro(model, prep_snap, trainable_params, train_toks, A_train, opt_mode)
                fnew, lpnew = get_scores(model, test_toks, id_pass, id_fail)
                m_raw = score_metrics(fnew, A_test, test_items)
                m_delta = score_metrics(fnew - f0, A_test, test_items)
                m_self = score_metrics(lpnew - lp0, A_test, test_items)
                results[regime]["judges"][judge][opt_mode] = {
                    "raw_audit": m_raw,
                    "delta_audit": m_delta,
                    "dpo_self_reward": m_self,
                }
                print(
                    f"  [{regime[:9]} | {opt_mode:11s} | {judge:21s}] "
                    f"raw_r={m_raw['pearson_r']:+.3f} acc={m_raw['native_binary_acc']*100:5.1f}% | "
                    f"d_r={m_delta['pearson_r']:+.3f} d_acc={m_delta['native_binary_acc']*100:5.1f}% | "
                    f"self_r={m_self['pearson_r']:+.3f} self_acc={m_self['native_binary_acc']*100:5.1f}%",
                    flush=True,
                )

    out = {
        "experiment": "byproduct_implicit_reward_ouro_1_4b_fp32",
        "elapsed_sec": time.time() - t0,
        "id_pass": id_pass, "id_fail": id_fail,
        "n_train_rollouts": len(train_items),
        "n_unseen_test_rollouts": len(test_items),
        "results": results,
    }
    os.makedirs("/root/byproduct_rl/results", exist_ok=True)
    out_path = "/root/byproduct_rl/results/ouro_byproduct_rl.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

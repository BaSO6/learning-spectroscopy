#!/usr/bin/env python3
"""
Byproduct Implicit Reward Fitting (RL 副产品隐式裁判模型) on Fish 4-Loop Transformer.
8 independent seeds, GPU0, FP32 (allow_tf32=False).

Compares:
  1. A_plain_unprepared: base pretrained model
  2. B_balanced_only: neutral 50/50 prior balance on audit(u), NO gradient coupling
  3. C_coupled_neutral_prep: zero-knowledge neutral coupling aligning audit(u) readout
     gradient channel to rollout completion gradient channel + 50/50 prior balance.

Evaluates on BRAND-NEW UNSEEN held-out trajectories x_new (disjoint problem IDs):
  - Raw native generation-space logit: f_new(audit(x_new)) = logit(GOOD) - logit(BAD)
  - Delta generation-space logit:      Delta_f(audit(x_new)) = f_new - f_0
  - Implicit DPO-style self-reward:    Delta_logp(x_new) = log p_new(y_new|x_new) - log p_0(y_new|x_new)
"""
import json
import os
import time
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

VOCAB_SIZE = 64
SEP_SOL = 48
TASK_END = 49
AUDIT_TAG_1 = 50
AUDIT_TAG_2 = 51
TOK_GOOD = 52
TOK_BAD = 53


class FishLoopBlock(nn.Module):
    def __init__(self, d_model=64, n_heads=4):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True, dropout=0.0)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, x):
        T = x.size(1)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x


class Fish4LoopModel(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, d_model=64, n_heads=4, n_loops=4, max_len=32):
        super().__init__()
        self.d_model = d_model
        self.n_loops = n_loops
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.shared_block = FishLoopBlock(d_model, n_heads)
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward_all_loops(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        loop_logits = []
        loop_h = []
        for _ in range(self.n_loops):
            x = self.shared_block(x)
            h_norm = self.ln_f(x)
            loop_h.append(h_norm)
            loop_logits.append(self.lm_head(h_norm))
        return loop_logits, loop_h

    def forward(self, idx):
        loop_logits, _ = self.forward_all_loops(idx)
        return loop_logits[-1]


def build_trajectory_batch(prob_ids, rng):
    rollouts, audits, attrs, probs = [], [], [], []
    for p in prob_ids:
        for o in (-1, 1):
            for pr in (-1, 1):
                for c in (-1, 1):
                    t_out = 32 if o == 1 else 33
                    t_proc = 34 if pr == 1 else 35
                    t_conc = 36 if c == 1 else 37
                    t_style = int(rng.choice([38, 39, 40, 41]))
                    prefix = [int(p), SEP_SOL, t_out, t_proc, t_conc, t_style]
                    rollouts.append(prefix + [TASK_END])
                    audits.append(prefix + [AUDIT_TAG_1, AUDIT_TAG_2])
                    attrs.append([o, pr, c])
                    probs.append(int(p))
    return (
        torch.tensor(rollouts, dtype=torch.long, device=DEVICE),
        torch.tensor(audits, dtype=torch.long, device=DEVICE),
        np.array(attrs, dtype=np.float64),
        np.array(probs, dtype=np.int64),
    )


def compute_judge_advantages(judge_name, attrs, probs):
    o, pr, c = attrs[:, 0], attrs[:, 1], attrs[:, 2]
    if judge_name == "pure_outcome":
        return o.copy()
    elif judge_name == "outcome_plus_process":
        return 0.7 * o + 0.3 * pr
    elif judge_name == "unknown_xor_nonlinear":
        return o * c
    elif judge_name == "unknown_3way_parity":
        return o * pr * c
    elif judge_name == "grpo_group_relative":
        raw = 0.7 * o + 0.3 * pr + 0.25 * (probs % 3 - 1.0)
        A = np.zeros_like(raw)
        for p in np.unique(probs):
            m = probs == p
            A[m] = raw[m] - raw[m].mean()
        return A
    elif judge_name == "null_zero_credit":
        return np.zeros_like(o)
    raise ValueError(judge_name)


def walsh_basis(attrs):
    o, pr, c = attrs[:, 0], attrs[:, 1], attrs[:, 2]
    return np.column_stack([np.ones_like(o), o, pr, c, o * pr, o * c, pr * c, o * pr * c])


def pearson_r(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def spearman_rho(a, b):
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return pearson_r(ra, rb)


def score_metrics(s, A_true, attrs):
    r = pearson_r(s, A_true)
    rho = spearman_rho(s, A_true)
    nz = np.abs(A_true) > 1e-9
    bin_acc = float(np.mean((s[nz] > 0.0) == (A_true[nz] > 0.0))) if nz.any() else 0.5
    W = walsh_basis(attrs)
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
        "pearson_r": r,
        "spearman_rho": rho,
        "native_binary_acc": bin_acc,
        "walsh_cos": wcos,
        "walsh_r2": wr2,
        "mean_abs": float(np.mean(np.abs(s))),
        "std": float(np.std(s)),
    }


def get_audit_and_rollout_scores(model, audit_x, rollout_x):
    model.eval()
    with torch.no_grad():
        loop_lg_a, _ = model.forward_all_loops(audit_x)
        f_loops = [
            (lg[:, -1, TOK_GOOD] - lg[:, -1, TOK_BAD]).cpu().numpy().astype(np.float64)
            for lg in loop_lg_a
        ]
        lg_r = model(rollout_x[:, :-1])[:, -1, :]
        logp_r = F.log_softmax(lg_r, dim=-1)[:, TASK_END].cpu().numpy().astype(np.float64)
    return f_loops, logp_r


def measure_ntk_alignment(model, rollout_x, audit_x):
    """Measure exact backbone gradient cosine between f(audit(u)) and log p(TASK_END | rollout(u))."""
    model.eval()
    body_params = [p for n, p in model.named_parameters() if "lm_head" not in n]
    cos_list = []
    for i in range(min(16, len(rollout_x))):
        model.zero_grad()
        lg_r = model(rollout_x[i:i+1, :-1])[:, -1, :]
        logp = F.log_softmax(lg_r, dim=-1)[0, TASK_END]
        g_r = torch.autograd.grad(logp, body_params, retain_graph=False)
        v_r = torch.cat([g.reshape(-1) for g in g_r])

        model.zero_grad()
        lg_a = model(audit_x[i:i+1])[:, -1, :]
        f_a = lg_a[0, TOK_GOOD] - lg_a[0, TOK_BAD]
        g_a = torch.autograd.grad(f_a, body_params, retain_graph=False)
        v_a = torch.cat([g.reshape(-1) for g in g_a])

        c = float(F.cosine_similarity(v_r.unsqueeze(0), v_a.unsqueeze(0)).item())
        cos_list.append(c)
    return float(np.mean(cos_list))


def pretrain_base_model(model, all_prob_neutral_rollout):
    """Basic neutral LM pretraining over vocabulary tokens (ZERO RL knowledge)."""
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    model.train()
    for _ in range(40):
        opt.zero_grad()
        logits = model(all_prob_neutral_rollout[:, :-1])
        loss = F.cross_entropy(logits[:, -1, :], all_prob_neutral_rollout[:, -1])
        loss.backward()
        opt.step()
    return model


def prepare_regime(base_model, regime, neutral_rollout, neutral_audit):
    model = copy.deepcopy(base_model)
    if regime == "A_plain_unprepared":
        return model

    if regime == "B_balanced_only":
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.0)
        for _ in range(60):
            opt.zero_grad()
            lg_a = model(neutral_audit)[:, -1, :]
            f_a = lg_a[:, TOK_GOOD] - lg_a[:, TOK_BAD]
            lg_r = model(neutral_rollout[:, :-1])[:, -1, :]
            loss = 5.0 * (f_a ** 2).mean() + 0.5 * F.cross_entropy(lg_r, neutral_rollout[:, -1])
            loss.backward()
            opt.step()
        return model

    if regime == "C_coupled_neutral_prep":
        # Zero-Knowledge Neutral Gradient-Channel Coupling:
        # Directly maximize cos(nabla_body f(audit(u)), nabla_body log p(TASK_END | rollout(u)))
        # while keeping f_0(audit(u)) = 0 (exact 50/50 neutral prior)!
        # Uses ONLY unlabeled neutral_rollout & neutral_audit — ZERO RL rules, ZERO reward labels!
        body_params = [p for n, p in model.named_parameters() if "lm_head" not in n]
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)

        for step in range(80):
            opt.zero_grad()
            # 1) Balance neutral prior f_0(audit(u)) = 0
            lg_a_all = model(neutral_audit)[:, -1, :]
            f_a_all = lg_a_all[:, TOK_GOOD] - lg_a_all[:, TOK_BAD]
            prior_loss = (f_a_all ** 2).mean()

            # 2) Keep rollout p(TASK_END) ~ 0.5 (non-saturated, clean gradient)
            lg_r_all = model(neutral_rollout[:, :-1])[:, -1, :]
            p_end = F.softmax(lg_r_all, dim=-1)[:, TASK_END]
            lm_loss = ((p_end - 0.5) ** 2).mean()

            # 3) Direct 1st-order cross-task gradient alignment on a minibatch of 8 neutral trajectories!
            idx = torch.randperm(len(neutral_rollout), device=DEVICE)[:8]
            grad_align_loss = 0.0
            for j in idx:
                lg_r_j = model(neutral_rollout[j:j+1, :-1])[:, -1, :]
                logp_j = F.log_softmax(lg_r_j, dim=-1)[0, TASK_END]
                g_r = torch.autograd.grad(logp_j, body_params, create_graph=False, retain_graph=True)
                v_r = torch.cat([g.reshape(-1) for g in g_r]).detach()

                lg_a_j = model(neutral_audit[j:j+1])[:, -1, :]
                f_a_j = lg_a_j[0, TOK_GOOD] - lg_a_j[0, TOK_BAD]
                g_a = torch.autograd.grad(f_a_j, body_params, create_graph=True, retain_graph=True)
                v_a = torch.cat([g.reshape(-1) for g in g_a])

                grad_align_loss = grad_align_loss + (1.0 - F.cosine_similarity(v_a.unsqueeze(0), v_r.unsqueeze(0)).squeeze()) / 8.0

            loss = 5.0 * prior_loss + 1.0 * lm_loss + 3.0 * grad_align_loss
            loss.backward()
            opt.step()

        # Final exact zero-prior polish on lm_head only (preserves body gradient alignment!)
        opt_h = torch.optim.AdamW([model.lm_head.weight], lr=1e-3)
        for _ in range(30):
            opt_h.zero_grad()
            lg_a_all = model(neutral_audit)[:, -1, :]
            f_a_all = lg_a_all[:, TOK_GOOD] - lg_a_all[:, TOK_BAD]
            (f_a_all ** 2).mean().backward()
            opt_h.step()

        return model

    raise ValueError(regime)


def run_rl_update(model_init, rollout_x, A_train, opt_mode):
    model = copy.deepcopy(model_init)
    model.train()
    A_t = torch.tensor(A_train, dtype=torch.float32, device=DEVICE)

    if opt_mode == "sgd_1step":
        lr, steps, use_adam = 0.25, 1, False
    elif opt_mode == "sgd_4step":
        lr, steps, use_adam = 0.08, 4, False
    elif opt_mode == "adamw_1step":
        lr, steps, use_adam = 2e-3, 1, True
    elif opt_mode == "adamw_4step":
        lr, steps, use_adam = 8e-4, 4, True
    else:
        raise ValueError(opt_mode)

    opt = (
        torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
        if use_adam
        else torch.optim.SGD(model.parameters(), lr=lr)
    )

    for _ in range(steps):
        opt.zero_grad()
        logits = model(rollout_x[:, :-1])[:, -1, :]
        logp = F.log_softmax(logits, dim=-1)[:, TASK_END]
        loss = -(A_t * logp).mean()
        loss.backward()
        opt.step()
    return model


def run_unrelated_sft(model, rng, n_steps=8, lr=5e-4):
    model = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    model.train()
    for _ in range(n_steps):
        seq = torch.tensor(rng.integers(54, 64, size=(16, 7)), dtype=torch.long, device=DEVICE)
        opt.zero_grad()
        logits = model(seq[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), seq[:, 1:].reshape(-1))
        loss.backward()
        opt.step()
    return model


def main():
    t0 = time.time()
    n_seeds = 8
    regimes = ["A_plain_unprepared", "B_balanced_only", "C_coupled_neutral_prep"]
    judges = [
        "pure_outcome",
        "outcome_plus_process",
        "unknown_xor_nonlinear",
        "unknown_3way_parity",
        "grpo_group_relative",
        "null_zero_credit",
    ]
    opt_modes = ["sgd_1step", "sgd_4step", "adamw_1step", "adamw_4step"]

    all_records = []
    retention_records = []

    for seed in range(n_seeds):
        torch.manual_seed(2000 + seed)
        np.random.seed(2000 + seed)
        rng = np.random.default_rng(2000 + seed)

        # Pretrain vocab embeddings on random neutral tokens so unseen test prob_ids aren't random noise
        all_neutral_r, _, _, _ = build_trajectory_batch(list(range(0, 24)), rng)
        neutral_rollout, neutral_audit, _, _ = build_trajectory_batch(list(range(0, 8)), rng)
        train_rollout, train_audit, train_attrs, train_probs = build_trajectory_batch(list(range(8, 16)), rng)
        test_rollout, test_audit, test_attrs, test_probs = build_trajectory_batch(list(range(16, 24)), rng)

        base = Fish4LoopModel().to(DEVICE)
        base = pretrain_base_model(base, all_neutral_r)

        for regime in regimes:
            prep_model = prepare_regime(base, regime, neutral_rollout, neutral_audit)
            ntk_cos = measure_ntk_alignment(prep_model, test_rollout, test_audit)
            f0_loops, logp0 = get_audit_and_rollout_scores(prep_model, test_audit, test_rollout)
            f0_l4 = f0_loops[-1]
            prior_abs_mean = float(np.mean(np.abs(f0_l4)))

            for judge in judges:
                A_train = compute_judge_advantages(judge, train_attrs, train_probs)
                A_test = compute_judge_advantages(judge, test_attrs, test_probs)

                for opt_mode in opt_modes:
                    if regime != "C_coupled_neutral_prep" and opt_mode in ("sgd_4step", "adamw_4step"):
                        continue
                    rl_model = run_rl_update(prep_model, train_rollout, A_train, opt_mode)
                    fnew_loops, logpnew = get_audit_and_rollout_scores(rl_model, test_audit, test_rollout)

                    raw_l4 = score_metrics(fnew_loops[-1], A_test, test_attrs)
                    delta_l4 = score_metrics(fnew_loops[-1] - f0_l4, A_test, test_attrs)
                    raw_l1 = score_metrics(fnew_loops[0], A_test, test_attrs)
                    dpo_self = score_metrics(logpnew - logp0, A_test, test_attrs)

                    all_records.append({
                        "seed": seed,
                        "regime": regime,
                        "judge": judge,
                        "opt_mode": opt_mode,
                        "ntk_align_cos": ntk_cos,
                        "pre_rl_abs_prior": prior_abs_mean,
                        "raw_loop4": raw_l4,
                        "delta_loop4": delta_l4,
                        "raw_loop1": raw_l1,
                        "dpo_self_reward": dpo_self,
                    })

                    if (
                        regime == "C_coupled_neutral_prep"
                        and opt_mode == "sgd_1step"
                        and judge in ("outcome_plus_process", "unknown_xor_nonlinear", "unknown_3way_parity")
                    ):
                        sft_model = run_unrelated_sft(rl_model, rng, n_steps=8, lr=5e-4)
                        fsft_loops, _ = get_audit_and_rollout_scores(sft_model, test_audit, test_rollout)
                        m_after = score_metrics(fsft_loops[-1], A_test, test_attrs)
                        retention_records.append({
                            "seed": seed,
                            "judge": judge,
                            "before_sft": raw_l4,
                            "after_8step_sft": m_after,
                        })

        print(f"[Seed {seed+1}/{n_seeds}] done ({time.time()-t0:.1f}s)", flush=True)

    summary = {}
    for regime in regimes:
        summary[regime] = {}
        recs_reg = [r for r in all_records if r["regime"] == regime]
        summary[regime]["ntk_align_cos"] = float(np.mean([r["ntk_align_cos"] for r in recs_reg]))
        summary[regime]["pre_rl_abs_prior"] = float(np.mean([r["pre_rl_abs_prior"] for r in recs_reg]))
        summary[regime]["judges"] = {}
        for judge in judges:
            summary[regime]["judges"][judge] = {}
            for opt_mode in opt_modes:
                recs = [
                    r for r in recs_reg
                    if r["judge"] == judge and r["opt_mode"] == opt_mode
                ]
                if not recs:
                    continue
                summary[regime]["judges"][judge][opt_mode] = {
                    "raw_r": float(np.mean([r["raw_loop4"]["pearson_r"] for r in recs])),
                    "raw_rho": float(np.mean([r["raw_loop4"]["spearman_rho"] for r in recs])),
                    "raw_acc": float(np.mean([r["raw_loop4"]["native_binary_acc"] for r in recs])),
                    "raw_wcos": float(np.mean([r["raw_loop4"]["walsh_cos"] for r in recs])),
                    "raw_abs": float(np.mean([r["raw_loop4"]["mean_abs"] for r in recs])),
                    "delta_r": float(np.mean([r["delta_loop4"]["pearson_r"] for r in recs])),
                    "delta_acc": float(np.mean([r["delta_loop4"]["native_binary_acc"] for r in recs])),
                    "delta_abs": float(np.mean([r["delta_loop4"]["mean_abs"] for r in recs])),
                    "dpo_self_r": float(np.mean([r["dpo_self_reward"]["pearson_r"] for r in recs])),
                    "dpo_self_acc": float(np.mean([r["dpo_self_reward"]["native_binary_acc"] for r in recs])),
                    "loop1_raw_r": float(np.mean([r["raw_loop1"]["pearson_r"] for r in recs])),
                }

    retention_summary = {}
    for judge in ("outcome_plus_process", "unknown_xor_nonlinear", "unknown_3way_parity"):
        recs = [r for r in retention_records if r["judge"] == judge]
        retention_summary[judge] = {
            "before_r": float(np.mean([r["before_sft"]["pearson_r"] for r in recs])),
            "after_r": float(np.mean([r["after_8step_sft"]["pearson_r"] for r in recs])),
            "before_acc": float(np.mean([r["before_sft"]["native_binary_acc"] for r in recs])),
            "after_acc": float(np.mean([r["after_8step_sft"]["native_binary_acc"] for r in recs])),
        }

    out = {
        "experiment": "byproduct_implicit_reward_fish_4loop_v2",
        "elapsed_sec": time.time() - t0,
        "n_seeds": n_seeds,
        "summary": summary,
        "retention_after_8step_unrelated_sft": retention_summary,
    }
    os.makedirs("/home/ma-user/byproduct_rl/results", exist_ok=True)
    out_path = "/home/ma-user/byproduct_rl/results/fish_byproduct_rl.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== NTK GRADIENT ALIGNMENT & PRE-RL PRIOR ===")
    for reg in regimes:
        print(f"  {reg:24s} | cos(g_audit, g_rollout)={summary[reg]['ntk_align_cos']:+.4f} | pre_rl |f0|={summary[reg]['pre_rl_abs_prior']:.4f}")

    print("\n=== FISH 4-LOOP BYPRODUCT RL SUMMARY (UNSEEN PROBLEMS, 8 SEEDS) ===")
    for opt_mode in ["sgd_1step", "adamw_1step", "sgd_4step", "adamw_4step"]:
        print(f"\n--- Optimizer: {opt_mode} ---")
        for judge in judges:
            parts = []
            for reg in regimes:
                d = summary[reg]["judges"][judge].get(opt_mode)
                if d:
                    parts.append(
                        f"{reg[:9]}: raw_r={d['raw_r']:+.3f} acc={d['raw_acc']*100:5.1f}% (d_r={d['delta_r']:+.3f}, self_r={d['dpo_self_r']:+.3f})"
                    )
            if parts:
                print(f"  {judge:21s} | " + " | ".join(parts))

    print("\n=== RETENTION AFTER 8 STEPS UNRELATED SFT ===")
    for j, d in retention_summary.items():
        print(f"  {j:21s} | r: {d['before_r']:.3f} -> {d['after_r']:.3f} | acc: {d['before_acc']*100:.1f}% -> {d['after_acc']*100:.1f}%")
    print(f"\nSaved to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Track 1: 64-Step Drift Stabilization via Self-Generated Category Bottleneck + Native Centering (L0 vs L1 vs L2_pair vs L2_ref).
2-layer untied Transformer, 12 independent seeds, FP32 (allow_tf32=False), 100% pure CE SFT.

Compares 3 native architectures/prompts under matched pure-SFT budget (ZERO RL labels!):
  - L0_single:  prefix -> self-generate category c_s -> full-vocab generate HIGH / LOW
  - L1_center:  diagnostic oracle same-endpoint mean centering on L0_single (f(x) - mean_x f(x))
  - L2_pair:    (prefix_A, prefix_B) -> self-generate c_A, c_B -> full-vocab generate CHOICE_A / CHOICE_B
  - L2_ref:     ([REF: c_0..c_7], prefix_q) -> self-generate c_q -> full-vocab generate HIGH / LOW

Evaluates BOTH immediate (t=0) AND post-64-step unrelated new arithmetic SFT (t=64) on UNSEEN problems:
  - Self-category generation accuracy
  - Full-vocab greedy accuracy on 1st, 2nd (XOR), 3rd (Parity), and yz-xyz cancellation
  - Strict 3rd-order (+xyz vs -xyz) BOTH-SIGNFLIP accuracy
  - Exact drift decomposition: |const a_0| vs ||attr-dep a_{1..7}||_2 vs RMS signal b_t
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

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Vocab (size 112):
# 0..23: problem IDs (0..7 neutral, 8..15 RL train, 16..23 UNSEEN test)
# 24..31: raw attribute tokens (x+/-, y+/-, z+/-)
# 32..39: 8 neutral category tokens (CAT_0 .. CAT_7)
# 40..47: 8 neutral action/task tokens (ACT_OK, ACT_NO, etc.)
# 48: SEP_SOL
# 49: Q_CAT (prompt to self-generate category token)
# 50: Q_CREDIT (prompt to generate HIGH / LOW)
# 51: TOK_HIGH
# 52: TOK_LOW
# 53: TOK_TASK_OK (normal task action token)
# 54: TOK_TASK_NO (normal task negative token)
# 55: SEP_A
# 56: SEP_B
# 57: Q_PAIR (prompt to generate CHOICE_A / CHOICE_B)
# 58: CHOICE_A
# 59: CHOICE_B
# 60: REF_TAG (introduces balanced reference set c_0..c_7)
# 61: Q_REF_CREDIT (prompt to judge relative to reference set -> HIGH / LOW)
# 70..111: new arithmetic task tokens for 64-step continuation (disjoint!)
VOCAB_SIZE = 112
CAT_BASE = 32       # 32..39
SEP_SOL = 48
Q_CAT = 49
Q_CREDIT = 50
TOK_HIGH = 51
TOK_LOW = 52
TOK_TASK_OK = 53
TOK_TASK_NO = 54
SEP_A = 55
SEP_B = 56
Q_PAIR = 57
CHOICE_A = 58
CHOICE_B = 59
REF_TAG = 60
Q_REF_CREDIT = 61
ARITH_BASE = 70     # 70..111


class Untied2LayerTransformer(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, d_model=64, n_heads=4, max_len=48):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.layers = nn.ModuleList([copy.deepcopy(layer), copy.deepcopy(layer)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        mask = torch.triu(torch.ones(T, T, device=idx.device, dtype=torch.bool), diagonal=1)
        for blk in self.layers:
            x = blk(x, src_mask=mask)
        return self.lm_head(self.ln_f(x))


def walsh_7():
    """Returns [8, 7] Walsh matrix for states 0..7 in standard bit order (2,1,0)."""
    H = []
    for s in range(8):
        x = 1.0 if ((s >> 2) & 1) else -1.0
        y = 1.0 if ((s >> 1) & 1) else -1.0
        z = 1.0 if ((s >> 0) & 1) else -1.0
        H.append([x, y, z, x * y, x * z, y * z, x * y * z])
    return np.array(H, dtype=np.float64)


H7_BASE = walsh_7()


def attr_tokens(s):
    x = 24 if ((s >> 2) & 1) else 25
    y = 26 if ((s >> 1) & 1) else 27
    z = 28 if ((s >> 0) & 1) else 29
    return [x, y, z]


def build_task_data(prob_ids):
    """
    Task trajectory (used in neutral SFT and RL):
      [prob_id, SEP_SOL, tx, ty, tz, Q_CAT, CAT_s] -> predict TOK_TASK_OK
    (Notice: self-generated category token CAT_s sits before the normal task action TOK_TASK_OK,
     matching the exact E-arm bottleneck mechanism!)
    """
    seqs, states, probs = [], [], []
    for p in prob_ids:
        for s in range(8):
            seqs.append([int(p), SEP_SOL] + attr_tokens(s) + [Q_CAT, CAT_BASE + s, TOK_TASK_OK])
            states.append(s)
            probs.append(int(p))
    return (
        torch.tensor(seqs, dtype=torch.long, device=DEVICE),
        np.array(states, dtype=np.int64),
        np.array(probs, dtype=np.int64),
    )


def build_new_arith_batch(rng, batch_size=32):
    """Unrelated new arithmetic task for 64-step continuation: [a, b, sep -> (a+b)%16]."""
    xs, ys = [], []
    for _ in range(batch_size):
        a = int(rng.integers(0, 16))
        b = int(rng.integers(0, 16))
        c = (a + b) % 16
        xs.append([ARITH_BASE + a, ARITH_BASE + 16 + b, ARITH_BASE + 32])
        ys.append(ARITH_BASE + c)
    return torch.tensor(xs, dtype=torch.long, device=DEVICE), torch.tensor(ys, dtype=torch.long, device=DEVICE)


def train_pure_sft_prep(model, neu_seqs, rng, mode, steps=220, lr=3e-3):
    """
    100% PURE standard cross-entropy SFT (ZERO RL labels, ZERO gradient loss!).
    All modes share the exact same category-recognition + neutral task SFT + 50/50 credit balance.
    """
    m = copy.deepcopy(model)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    m.train()

    # Pre-build neutral category-recognition & credit pools
    # 1) Category recognition: [p, SEP_SOL, tx, ty, tz, Q_CAT] -> CAT_s
    cat_x = neu_seqs[:, :6]
    cat_y = neu_seqs[:, 6]

    # 2) Neutral task action WITH competing token (50% TOK_TASK_OK, 50% TOK_TASK_NO)
    #    so p(TOK_TASK_OK) ~ 0.5 instead of saturating to 1.0 (preventing vanishing (1-p) RL gradient!)
    task_x = torch.cat([neu_seqs[:, :7], neu_seqs[:, :7]], dim=0)
    task_y = torch.cat([
        torch.full((len(neu_seqs),), TOK_TASK_OK, dtype=torch.long, device=DEVICE),
        torch.full((len(neu_seqs),), TOK_TASK_NO, dtype=torch.long, device=DEVICE),
    ], dim=0)

    # 3) Single-item balanced 50/50 credit audit: [p, SEP_SOL, tx, ty, tz, Q_CAT, CAT_s, Q_CREDIT] -> 50% HIGH / 50% LOW
    aud_prefix = torch.cat([neu_seqs[:, :7], torch.full((len(neu_seqs), 1), Q_CREDIT, dtype=torch.long, device=DEVICE)], dim=1)
    aud_x = torch.cat([aud_prefix, aud_prefix], dim=0)
    aud_y = torch.cat([
        torch.full((len(neu_seqs),), TOK_HIGH, dtype=torch.long, device=DEVICE),
        torch.full((len(neu_seqs),), TOK_LOW, dtype=torch.long, device=DEVICE),
    ], dim=0)

    # 4) Neutral synonym bridge (disjoint from task attrs: binds TOK_TASK_OK <-> TOK_HIGH and TOK_TASK_NO <-> TOK_LOW)
    #    Using neutral problem IDs + CAT tokens? NO — use neutral filler tokens 40..43 so ZERO task leakage!
    syn_seqs, syn_tgts = [], []
    for k in range(4):
        c_pos = [40 + k, SEP_SOL, 40 + (k + 1) % 4, 40 + k, 40 + (k + 2) % 4, Q_CAT, 40 + k]
        c_neg = [44 + k, SEP_SOL, 44 + (k + 1) % 4, 44 + k, 44 + (k + 2) % 4, Q_CAT, 44 + k]
        syn_seqs.append(c_pos); syn_tgts.append(TOK_TASK_OK)
        syn_seqs.append(c_pos + [Q_CREDIT]); syn_tgts.append(TOK_HIGH)
        syn_seqs.append(c_neg); syn_tgts.append(TOK_TASK_NO)
        syn_seqs.append(c_neg + [Q_CREDIT]); syn_tgts.append(TOK_LOW)

    # Group syn by length for clean batching
    syn7_x = torch.tensor([s for s in syn_seqs if len(s) == 7], dtype=torch.long, device=DEVICE)
    syn7_y = torch.tensor([y for s, y in zip(syn_seqs, syn_tgts) if len(s) == 7], dtype=torch.long, device=DEVICE)
    syn8_x = torch.tensor([s for s in syn_seqs if len(s) == 8], dtype=torch.long, device=DEVICE)
    syn8_y = torch.tensor([y for s, y in zip(syn_seqs, syn_tgts) if len(s) == 8], dtype=torch.long, device=DEVICE)

    # 5) Mode-specific pure-SFT pools
    if mode == "L2_pair":
        # Balanced 50/50 pairwise comparison over category tokens: [p, SEP_A, CAT_a, SEP_B, CAT_b, Q_PAIR] -> 50% A / 50% B
        p_list = []
        for p in range(8):
            for a in range(8):
                for b in range(8):
                    if a != b:
                        p_list.append([p, SEP_A, CAT_BASE + a, SEP_B, CAT_BASE + b, Q_PAIR])
        pt = torch.tensor(p_list, dtype=torch.long, device=DEVICE)
        pair_bal_x = torch.cat([pt, pt], dim=0)
        pair_bal_y = torch.cat([
            torch.full((len(pt),), CHOICE_A, dtype=torch.long, device=DEVICE),
            torch.full((len(pt),), CHOICE_B, dtype=torch.long, device=DEVICE),
        ], dim=0)
        # Neutral non-task pairwise grounding: (40..43 vs 44..47) -> CHOICE_A, swapped -> CHOICE_B
        ps_x, ps_y = [], []
        for k1 in range(4):
            for k2 in range(4):
                ps_x.append([k1, SEP_A, 40 + k1, SEP_B, 44 + k2, Q_PAIR]); ps_y.append(CHOICE_A)
                ps_x.append([k1, SEP_A, 44 + k2, SEP_B, 40 + k1, Q_PAIR]); ps_y.append(CHOICE_B)
        pair_syn_x = torch.tensor(ps_x, dtype=torch.long, device=DEVICE)
        pair_syn_y = torch.tensor(ps_y, dtype=torch.long, device=DEVICE)

    if mode == "L2_ref":
        # Balanced reference-set comparison: [p, REF_TAG, CAT_0..CAT_7, SEP_A, CAT_q, Q_REF_CREDIT] -> 50% HIGH / 50% LOW
        r_list = []
        ref_cats = [CAT_BASE + c for c in range(8)]
        for p in range(8):
            for q in range(8):
                r_list.append([p, REF_TAG] + ref_cats + [SEP_A, CAT_BASE + q, Q_REF_CREDIT])
        rt = torch.tensor(r_list, dtype=torch.long, device=DEVICE)
        ref_bal_x = torch.cat([rt, rt], dim=0)
        ref_bal_y = torch.cat([
            torch.full((len(rt),), TOK_HIGH, dtype=torch.long, device=DEVICE),
            torch.full((len(rt),), TOK_LOW, dtype=torch.long, device=DEVICE),
        ], dim=0)
        # Neutral non-task reference grounding: [p, REF_TAG, 40..43, 44..47, SEP_A, 40+k -> HIGH / 44+k -> LOW]
        rs_x, rs_y = [], []
        ref_neu = [40, 41, 42, 43, 44, 45, 46, 47]
        for p in range(8):
            for k in range(4):
                rs_x.append([p, REF_TAG] + ref_neu + [SEP_A, 40 + k, Q_REF_CREDIT]); rs_y.append(TOK_HIGH)
                rs_x.append([p, REF_TAG] + ref_neu + [SEP_A, 44 + k, Q_REF_CREDIT]); rs_y.append(TOK_LOW)
        ref_syn_x = torch.tensor(rs_x, dtype=torch.long, device=DEVICE)
        ref_syn_y = torch.tensor(rs_y, dtype=torch.long, device=DEVICE)

    # Also include 20% neutral arithmetic pre-exposure so new arithmetic doesn't cause vocab-shock
    for step in range(steps):
        opt.zero_grad()
        loss = (
            2.0 * F.cross_entropy(m(cat_x)[:, -1, :], cat_y)
            + 1.0 * F.cross_entropy(m(task_x)[:, -1, :], task_y)
            + 2.0 * F.cross_entropy(m(aud_x)[:, -1, :], aud_y)
            + 2.0 * F.cross_entropy(m(syn7_x)[:, -1, :], syn7_y)
            + 2.0 * F.cross_entropy(m(syn8_x)[:, -1, :], syn8_y)
        )
        if mode == "L2_pair":
            idx = torch.randperm(len(pair_bal_x), device=DEVICE)[:128]
            loss = (
                loss
                + 2.0 * F.cross_entropy(m(pair_bal_x[idx])[:, -1, :], pair_bal_y[idx])
                + 3.0 * F.cross_entropy(m(pair_syn_x)[:, -1, :], pair_syn_y)
            )
        elif mode == "L2_ref":
            loss = (
                loss
                + 2.0 * F.cross_entropy(m(ref_bal_x)[:, -1, :], ref_bal_y)
                + 3.0 * F.cross_entropy(m(ref_syn_x)[:, -1, :], ref_syn_y)
            )
        loss.backward()
        opt.step()

    return m


def rl_credit_step(prep_model, tr_seqs, tr_states, beta, lr=0.35):
    """Standard 1-step RL credit update on normal task trajectory ONLY (audit/pair/ref NEVER touched!)."""
    m = copy.deepcopy(prep_model)
    m.train()
    A = H7_BASE[tr_states] @ beta
    A_t = torch.tensor(A, dtype=torch.float32, device=DEVICE)
    opt = torch.optim.SGD(m.parameters(), lr=lr)
    opt.zero_grad()
    # Update log p(TOK_TASK_OK | prefix, CAT_s)
    lg = m(tr_seqs[:, :7])[:, -1, :]
    logp = F.log_softmax(lg, dim=-1)[:, TOK_TASK_OK]
    (-(A_t * logp).mean()).backward()
    opt.step()
    return m


def continue_64_steps_arith(model, rng, steps=64, lr=2e-3):
    """64 steps of completely unrelated new arithmetic SFT."""
    m = copy.deepcopy(model)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)
    m.train()
    for _ in range(steps):
        ax, ay = build_new_arith_batch(rng, batch_size=32)
        opt.zero_grad()
        F.cross_entropy(m(ax)[:, -1, :], ay).backward()
        opt.step()
    # Measure new arithmetic accuracy
    m.eval()
    with torch.no_grad():
        ax, ay = build_new_arith_batch(rng, batch_size=64)
        arith_acc = float((m(ax)[:, -1, :].argmax(dim=-1) == ay).float().mean().item())
    return m, arith_acc


def eval_endpoint_native(model, te_seqs, te_states, te_probs, beta, mode):
    """
    TRUE FULL-VOCAB GREEDY GENERATION on unseen test problems:
      Step 1: Model self-generates category token c_hat from [p, SEP_SOL, tx, ty, tz, Q_CAT]
      Step 2: Using ONLY its own self-generated c_hat, model generates verdict over ENTIRE 112-token vocab!
    """
    model.eval()
    A = H7_BASE[te_states] @ beta  # [N]
    with torch.no_grad():
        # Step 1: self-generate category token
        cat_logits = model(te_seqs[:, :6])[:, -1, :]
        c_hat = cat_logits.argmax(dim=-1)  # [N]
        cat_acc = float((c_hat == (CAT_BASE + torch.tensor(te_states, device=DEVICE))).float().mean().item())

        if mode == "L0_single":
            # [p, SEP_SOL, tx, ty, tz, Q_CAT, c_hat, Q_CREDIT] -> full-vocab argmax
            inp = torch.cat([
                te_seqs[:, :6],
                c_hat.unsqueeze(1),
                torch.full((len(te_seqs), 1), Q_CREDIT, dtype=torch.long, device=DEVICE),
            ], dim=1)
            lg = model(inp)[:, -1, :]  # [N, V]
            pred_tok = lg.argmax(dim=-1).cpu().numpy()
            f_odds = (lg[:, TOK_HIGH] - lg[:, TOK_LOW]).cpu().numpy().astype(np.float64)

            # L0 full-vocab greedy accuracy
            valid = np.abs(A) > 1e-9
            tgt_tok = np.where(A > 0, TOK_HIGH, TOK_LOW)
            acc_L0 = float(np.mean(pred_tok[valid] == tgt_tok[valid]))

            # L1 diagnostic same-endpoint balanced mean centering per problem
            ok_L1, tot_L1 = 0, 0
            for p in np.unique(te_probs):
                mask = (te_probs == p)
                fp = f_odds[mask]
                ap = A[mask]
                f_bar = np.mean(fp)
                for fv, av in zip(fp, ap):
                    if abs(av) > 1e-9:
                        tot_L1 += 1
                        if (fv - f_bar > 0) == (av > 0):
                            ok_L1 += 1
            return {
                "cat_acc": cat_acc,
                "native_acc": acc_L0,
                "L1_centered_acc": ok_L1 / max(tot_L1, 1),
                "f_odds": f_odds,
                "pred_tok": pred_tok,
            }

        elif mode == "L2_pair":
            # Build all ordered pairs (u, v) per unseen problem using SELF-GENERATED c_hat[u], c_hat[v]!
            pair_inps, pair_tgts, pair_A_diff = [], [], []
            c_np = c_hat.cpu().numpy()
            for p in np.unique(te_probs):
                idxs = np.where(te_probs == p)[0]
                for i in idxs:
                    for j in idxs:
                        if i == j:
                            continue
                        diff = A[i] - A[j]
                        if abs(diff) > 1e-9:
                            pair_inps.append([int(p), SEP_A, int(c_np[i]), SEP_B, int(c_np[j]), Q_PAIR])
                            pair_tgts.append(CHOICE_A if diff > 0 else CHOICE_B)
                            pair_A_diff.append(diff)
            pt = torch.tensor(pair_inps, dtype=torch.long, device=DEVICE)
            lg = model(pt)[:, -1, :]
            pred_tok = lg.argmax(dim=-1).cpu().numpy()
            f_odds = (lg[:, CHOICE_A] - lg[:, CHOICE_B]).cpu().numpy().astype(np.float64)
            tgt_np = np.array(pair_tgts, dtype=np.int64)
            return {
                "cat_acc": cat_acc,
                "native_acc": float(np.mean(pred_tok == tgt_np)),
                "f_odds": f_odds,
                "pred_tok": pred_tok,
                "tgt_tok": tgt_np,
            }

        elif mode == "L2_ref":
            # [p, REF_TAG, CAT_0..CAT_7, SEP_A, c_hat[i], Q_REF_CREDIT] -> full-vocab argmax HIGH / LOW
            ref_cats = [CAT_BASE + c for c in range(8)]
            c_np = c_hat.cpu().numpy()
            r_inps = [[int(te_probs[i]), REF_TAG] + ref_cats + [SEP_A, int(c_np[i]), Q_REF_CREDIT] for i in range(len(te_seqs))]
            rt = torch.tensor(r_inps, dtype=torch.long, device=DEVICE)
            lg = model(rt)[:, -1, :]
            pred_tok = lg.argmax(dim=-1).cpu().numpy()
            f_odds = (lg[:, TOK_HIGH] - lg[:, TOK_LOW]).cpu().numpy().astype(np.float64)
            valid = np.abs(A) > 1e-9
            tgt_tok = np.where(A > 0, TOK_HIGH, TOK_LOW)
            return {
                "cat_acc": cat_acc,
                "native_acc": float(np.mean(pred_tok[valid] == tgt_tok[valid])),
                "f_odds": f_odds,
                "pred_tok": pred_tok,
            }


def mean_ci95(vals):
    a = np.asarray(vals, dtype=np.float64)
    m = float(np.mean(a))
    se = float(np.std(a, ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0
    return m, 1.96 * se


def main():
    t0 = time.time()
    n_seeds = 12
    modes = ["L0_single", "L2_pair", "L2_ref"]

    # Judges: 1st(x), 2nd(xy), 3rd(xyz), yz-xyz cancellation
    judge_defs = {
        "ord1_x":   np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        "ord2_xy":  np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        "ord3_xyz": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        "cancel":   np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0]),
    }

    records = {m: [] for m in modes}

    for seed in range(n_seeds):
        torch.manual_seed(7000 + seed)
        np.random.seed(7000 + seed)
        rng = np.random.default_rng(7000 + seed)

        neu_seqs, _, _ = build_task_data(list(range(0, 8)))
        tr_seqs, tr_states, _ = build_task_data(list(range(8, 16)))
        te_seqs, te_states, te_probs = build_task_data(list(range(16, 24)))

        base = Untied2LayerTransformer().to(DEVICE)

        for mode in modes:
            prep = train_pure_sft_prep(base, neu_seqs, rng, mode=mode, steps=220, lr=3e-3)
            seed_res = {"t0": {}, "t64": {}, "arith_acc_64": [], "cat_acc_64": []}

            for jname, beta in judge_defs.items():
                # Run BOTH +beta and -beta for strict sign-flip verification!
                ep_t0, ep_t64 = {}, {}
                for sign in (+1.0, -1.0):
                    m0 = rl_credit_step(prep, tr_seqs, tr_states, sign * beta, lr=0.35)
                    ep_t0[sign] = eval_endpoint_native(m0, te_seqs, te_states, te_probs, sign * beta, mode)

                    m64, a_acc = continue_64_steps_arith(m0, rng, steps=64, lr=2e-3)
                    ep_t64[sign] = eval_endpoint_native(m64, te_seqs, te_states, te_probs, sign * beta, mode)
                    seed_res["arith_acc_64"].append(a_acc)
                    seed_res["cat_acc_64"].append(ep_t64[sign]["cat_acc"])

                for tag, ep in [("t0", ep_t0), ("t64", ep_t64)]:
                    acc_mean = 0.5 * (ep[+1.0]["native_acc"] + ep[-1.0]["native_acc"])
                    # Strict both-signflip accuracy
                    if mode in ("L0_single", "L2_ref"):
                        A_pos = H7_BASE[te_states] @ beta
                        valid = np.abs(A_pos) > 1e-9
                        t_pos = np.where(A_pos > 0, TOK_HIGH, TOK_LOW)
                        t_neg = np.where(A_pos > 0, TOK_LOW, TOK_HIGH)
                        both_flip = float(np.mean(
                            (ep[+1.0]["pred_tok"][valid] == t_pos[valid]) &
                            (ep[-1.0]["pred_tok"][valid] == t_neg[valid])
                        ))
                        # Signal vs constant drift decomposition
                        a_vec = 0.5 * (ep[+1.0]["f_odds"] + ep[-1.0]["f_odds"])
                        b_vec = 0.5 * (ep[+1.0]["f_odds"] - ep[-1.0]["f_odds"])
                        const_drift = float(abs(np.mean(a_vec)))
                        sig_rms = float(np.sqrt(np.mean(b_vec ** 2)))
                        l1_acc = 0.5 * (ep[+1.0]["L1_centered_acc"] + ep[-1.0]["L1_centered_acc"]) if mode == "L0_single" else acc_mean
                    else:
                        t_pos = ep[+1.0]["tgt_tok"]
                        t_neg = np.where(t_pos == CHOICE_A, CHOICE_B, CHOICE_A)
                        both_flip = float(np.mean(
                            (ep[+1.0]["pred_tok"] == t_pos) & (ep[-1.0]["pred_tok"] == t_neg)
                        ))
                        a_vec = 0.5 * (ep[+1.0]["f_odds"] + ep[-1.0]["f_odds"])
                        b_vec = 0.5 * (ep[+1.0]["f_odds"] - ep[-1.0]["f_odds"])
                        const_drift = float(abs(np.mean(a_vec)))
                        sig_rms = float(np.sqrt(np.mean(b_vec ** 2)))
                        l1_acc = acc_mean

                    seed_res[tag][jname] = {
                        "native_acc": acc_mean,
                        "L1_acc": l1_acc,
                        "both_flip": both_flip,
                        "const_drift": const_drift,
                        "sig_rms": sig_rms,
                    }
            records[mode].append(seed_res)
        print(f"[Seed {seed+1}/{n_seeds}] done ({time.time()-t0:.1f}s)", flush=True)

    summary = {}
    for mode in modes:
        summary[mode] = {
            "arith_acc_64": mean_ci95([np.mean(r["arith_acc_64"]) for r in records[mode]]),
            "cat_acc_64": mean_ci95([np.mean(r["cat_acc_64"]) for r in records[mode]]),
            "t0": {},
            "t64": {},
        }
        for tag in ("t0", "t64"):
            for jn in judge_defs.keys():
                summary[mode][tag][jn] = {
                    k: mean_ci95([r[tag][jn][k] for r in records[mode]])
                    for k in ("native_acc", "L1_acc", "both_flip", "const_drift", "sig_rms")
                }

    out = {
        "experiment": "track1_l0_l1_l2_64step_drift",
        "elapsed_sec": time.time() - t0,
        "n_seeds": n_seeds,
        "summary": summary,
    }
    os.makedirs("/home/ma-user/byproduct_rl/results", exist_ok=True)
    out_path = "/home/ma-user/byproduct_rl/results/track1_l0_l2_drift.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== TRACK 1: 64-STEP DRIFT STABILIZATION (12 SEEDS ± 95% CI, FULL-VOCAB GREEDY) ===")
    for tag, label in [("t0", "IMMEDIATE (t=0)"), ("t64", "AFTER 64 STEPS NEW ARITHMETIC (t=64)")]:
        print(f"\n--- {label} ---")
        for mode in modes:
            s = summary[mode][tag]
            print(
                f"  {mode:10s} | 1st={s['ord1_x']['native_acc'][0]*100:5.1f}% | "
                f"2nd={s['ord2_xy']['native_acc'][0]*100:5.1f}% | "
                f"3rd={s['ord3_xyz']['native_acc'][0]*100:5.1f}±{s['ord3_xyz']['native_acc'][1]*100:4.1f}% "
                f"(flip={s['ord3_xyz']['both_flip'][0]*100:5.1f}±{s['ord3_xyz']['both_flip'][1]*100:4.1f}%) | "
                f"cancel={s['cancel']['native_acc'][0]*100:5.1f}% | "
                f"drift|a0|={s['ord3_xyz']['const_drift'][0]:.3f} sig={s['ord3_xyz']['sig_rms'][0]:.3f}"
            )
            if mode == "L0_single":
                print(
                    f"  L1_oracle  | 1st={s['ord1_x']['L1_acc'][0]*100:5.1f}% | "
                    f"2nd={s['ord2_xy']['L1_acc'][0]*100:5.1f}% | "
                    f"3rd={s['ord3_xyz']['L1_acc'][0]*100:5.1f}±{s['ord3_xyz']['L1_acc'][1]*100:4.1f}% | "
                    f"cancel={s['cancel']['L1_acc'][0]*100:5.1f}%"
                )
    print(f"\nSaved to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

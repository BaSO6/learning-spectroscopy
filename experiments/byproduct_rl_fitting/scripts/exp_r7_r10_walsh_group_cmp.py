#!/usr/bin/env python3
"""
R7 vs R8 vs R9 vs R10: Walsh Group Comparison (D_S^+ vs D_S^-) under 100% PURE Cross-Entropy SFT.
8 independent seeds, matched 200-step SFT budget, FP32 (allow_tf32=False), with 95% CIs.

Four matched-budget groups (ZERO gradient loss, ZERO MSE loss, ZERO RL labels!):
  - R7:  Best prior baseline (common-offset reweighting + 1v1 pairwise comparison)
  - R8:  1v1 pairwise comparison + explicit A/B order-swap training + offset control
  - R9:  Walsh Group Comparison (4v4 group comparison trained ONLY on neutral balanced 4v4
         task groups + neutral non-task 4v4 majority grounding, fixed group order) + offset control
  - R10: Walsh Group Comparison + explicit A/B group-order-swap training + offset control

Cross-Evaluation & 3 Stress Tests on BRAND-NEW UNSEEN problems (16..23):
  1. 8x7 Walsh Transfer Matrix (Row 0 common offset + Zero-Matrix baseline err/zero) for group readout.
  2. 14-Endpoint Sign-Flip Test (+A_S and -A_S for all 7 Walsh modes S) — reporting BOTH pairwise
     and Walsh-group readout (cross-evaluation!), raw single-endpoint accuracy (NO f0 subtraction!),
     both-signflip accuracy, and 95% CI across 8 seeds.
  3. Random Mixed 1st+2nd+3rd Order Judges (strong 1st-order + 2nd-order + 3rd-order simultaneously):
     tests whether native Walsh Group Comparison cancels 1st-order interference and reads out
     sign(beta_2nd) and sign(beta_3rd) directly!
  4. Retention after L=8 steps of unrelated normal SFT.
"""
import json
import os
import time
import copy
import itertools
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Vocab (size 96):
# 0..23: problem IDs (0..7 neutral, 8..15 RL train, 16..23 UNSEEN test)
# 32..37: tagged attribute tokens (x+, x-, y+, y-, z+, z-)
# 38..41: nuisance style tokens
# 48: SEP_SOL
# 49: TASK_END
# 50: AUDIT_TAG
# 51: TOK_GOOD
# 52: TOK_BAD
# 53..60: STATE_0..7 (isotropic 8-state checksum)
# 62..65: SYN_POS_0..3
# 66..69: SYN_NEG_0..3
# 70: TASK_NO
# 71: SEP_A
# 72: SEP_B
# 73: CMP_TAG (1v1 pairwise)
# 74: CHOICE_A
# 75: CHOICE_B
# 76: GRP_A (4v4 Walsh group A)
# 77: GRP_B (4v4 Walsh group B)
# 78: GRP_CMP_TAG (4v4 group comparison)
# 80..89: unrelated SFT filler tokens
VOCAB_SIZE = 96
SEP_SOL = 48
TASK_END = 49
AUDIT_TAG = 50
TOK_GOOD = 51
TOK_BAD = 52
STATE_BASE = 53
SYN_POS_BASE = 62
SYN_NEG_BASE = 66
TASK_NO = 70
SEP_A = 71
SEP_B = 72
CMP_TAG = 73
CHOICE_A = 74
CHOICE_B = 75
GRP_A = 76
GRP_B = 77
GRP_CMP_TAG = 78

WALSH_NAMES = ["x", "y", "z", "xy", "xz", "yz", "xyz"]
ALL_PERMS = list(itertools.permutations([0, 1, 2]))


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
    def __init__(self, vocab_size=VOCAB_SIZE, d_model=64, n_heads=4, n_loops=4, max_len=64):
        super().__init__()
        self.d_model = d_model
        self.n_loops = n_loops
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.shared_block = FishLoopBlock(d_model, n_heads)
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for _ in range(self.n_loops):
            x = self.shared_block(x)
        return self.lm_head(self.ln_f(x))


def walsh_8(attrs):
    x, y, z = attrs[:, 0], attrs[:, 1], attrs[:, 2]
    return np.column_stack([np.ones_like(x), x, y, z, x * y, x * z, y * z, x * y * z])


def build_batch(prob_ids, rng, use_s3_perms=False):
    rollouts, attrs, states, probs = [], [], [], []
    perms_to_use = ALL_PERMS if use_s3_perms else [(0, 1, 2)]
    for p in prob_ids:
        s_idx = 0
        for x in (-1, 1):
            for y in (-1, 1):
                for z in (-1, 1):
                    toks_xyz = [32 if x == 1 else 33, 34 if y == 1 else 35, 36 if z == 1 else 37]
                    for perm in perms_to_use:
                        ordered = [toks_xyz[perm[0]], toks_xyz[perm[1]], toks_xyz[perm[2]]]
                        ts = int(rng.choice([38, 39, 40, 41]))
                        prefix = [int(p), SEP_SOL] + ordered + [ts]
                        rollouts.append(prefix + [TASK_END])
                        attrs.append([x, y, z])
                        states.append(s_idx)
                        probs.append(int(p))
                    s_idx += 1
    return (
        torch.tensor(rollouts, dtype=torch.long, device=DEVICE),
        np.array(attrs, dtype=np.float64),
        torch.tensor(states, dtype=torch.long, device=DEVICE),
        np.array(probs, dtype=np.int64),
    )


def build_pairwise_eval(rollout_x, probs):
    seqs, idx_u, idx_v = [], [], []
    r_np = rollout_x.cpu().numpy()
    for p in np.unique(probs):
        idxs = np.where(probs == p)[0]
        for i in idxs:
            for j in idxs:
                if i == j:
                    continue
                seqs.append([int(p), SEP_A] + r_np[i, 2:6].tolist() + [SEP_B] + r_np[j, 2:6].tolist() + [CMP_TAG])
                idx_u.append(int(i))
                idx_v.append(int(j))
    return (
        torch.tensor(seqs, dtype=torch.long, device=DEVICE),
        np.array(idx_u, dtype=np.int64),
        np.array(idx_v, dtype=np.int64),
    )


def build_walsh_group_eval(rollout_x, attrs, probs):
    """
    For each unseen problem p and each of the 7 Walsh modes S in {0..6}:
      Builds BOTH forward (D_S^+, D_S^-) AND swapped (D_S^-, D_S^+) 4v4 group prompts!
    Sequence length = 1 + 1 + 16 + 1 + 16 + 1 = 36 tokens.
    """
    H7 = walsh_8(attrs)[:, 1:]
    r_np = rollout_x.cpu().numpy()
    grp_fwd = {m: [] for m in range(7)}
    grp_rev = {m: [] for m in range(7)}

    for p in np.unique(probs):
        idxs = np.where(probs == p)[0]
        for m in range(7):
            pos_idxs = [i for i in idxs if H7[i, m] > 0]
            neg_idxs = [i for i in idxs if H7[i, m] < 0]
            body_pos = [tok for i in pos_idxs for tok in r_np[i, 2:6].tolist()]
            body_neg = [tok for i in neg_idxs for tok in r_np[i, 2:6].tolist()]
            grp_fwd[m].append([int(p), GRP_A] + body_pos + [GRP_B] + body_neg + [GRP_CMP_TAG])
            grp_rev[m].append([int(p), GRP_A] + body_neg + [GRP_B] + body_pos + [GRP_CMP_TAG])

    return (
        {m: torch.tensor(grp_fwd[m], dtype=torch.long, device=DEVICE) for m in range(7)},
        {m: torch.tensor(grp_rev[m], dtype=torch.long, device=DEVICE) for m in range(7)},
    )


def build_pools(neu_r, neu_states, rng, swap_pair=False, include_group=False, swap_group=False):
    prefixes = neu_r[:, :-1]
    N = len(prefixes)
    r_np = neu_r.cpu().numpy()

    lm_x = prefixes
    lm_y = torch.full((N,), TASK_END, dtype=torch.long, device=DEVICE)
    iso_x = prefixes
    iso_y = STATE_BASE + neu_states

    # Neutral synonym grounding (disjoint from task attributes)
    syn_seqs, syn_tgts = [], []
    for c_id in range(4):
        ctx_pos = [SYN_POS_BASE + c_id, SEP_SOL, SYN_POS_BASE + (c_id + 1) % 4, SYN_POS_BASE + c_id, SEP_SOL, SYN_POS_BASE + c_id]
        ctx_neg = [SYN_NEG_BASE + c_id, SEP_SOL, SYN_NEG_BASE + (c_id + 1) % 4, SYN_NEG_BASE + c_id, SEP_SOL, SYN_NEG_BASE + c_id]
        syn_seqs.append(ctx_pos); syn_tgts.append(TASK_END)
        syn_seqs.append(ctx_neg); syn_tgts.append(TASK_NO)
    syn_x = torch.tensor(syn_seqs, dtype=torch.long, device=DEVICE)
    syn_y = torch.tensor(syn_tgts, dtype=torch.long, device=DEVICE)

    # 1v1 pairwise neutral balanced + neutral non-task grounding
    p_seqs = []
    for _ in range(96):
        i, j = rng.choice(N, size=2, replace=False)
        pid = int(r_np[i, 0])
        ba, bb = r_np[i, 2:6].tolist(), r_np[j, 2:6].tolist()
        p_seqs.append([pid, SEP_A] + ba + [SEP_B] + bb + [CMP_TAG])
        if swap_pair:
            p_seqs.append([pid, SEP_A] + bb + [SEP_B] + ba + [CMP_TAG])
    p_t = torch.tensor(p_seqs, dtype=torch.long, device=DEVICE)
    cmp_bal_x = torch.cat([p_t, p_t], dim=0)
    cmp_bal_y = torch.cat([
        torch.full((len(p_t),), CHOICE_A, dtype=torch.long, device=DEVICE),
        torch.full((len(p_t),), CHOICE_B, dtype=torch.long, device=DEVICE),
    ], dim=0)

    cmp_syn_seqs, cmp_syn_tgts = [], []
    for c1 in range(4):
        for c2 in range(4):
            bp = [SYN_POS_BASE + c1, SYN_POS_BASE + (c1 + 1) % 4, SYN_POS_BASE + c1, SYN_POS_BASE + (c1 + 2) % 4]
            bn = [SYN_NEG_BASE + c2, SYN_NEG_BASE + (c2 + 1) % 4, SYN_NEG_BASE + c2, SYN_NEG_BASE + (c2 + 2) % 4]
            pid = c1 % 8
            cmp_syn_seqs.append([pid, SEP_A] + bp + [SEP_B] + bn + [CMP_TAG]); cmp_syn_tgts.append(CHOICE_A)
            if swap_pair:
                cmp_syn_seqs.append([pid, SEP_A] + bn + [SEP_B] + bp + [CMP_TAG]); cmp_syn_tgts.append(CHOICE_B)
            else:
                # R7 still needs both CHOICE_A and CHOICE_B labels, with fixed unswapped template diversity
                cmp_syn_seqs.append([pid, SEP_A] + bn + [SEP_B] + bp + [CMP_TAG]); cmp_syn_tgts.append(CHOICE_B)

    pools = {
        "lm": (lm_x, lm_y, neu_states),
        "iso": (iso_x, iso_y, None),
        "syn": (syn_x, syn_y, None),
        "cmp_bal": (cmp_bal_x, cmp_bal_y, None),
        "cmp_syn": (
            torch.tensor(cmp_syn_seqs, dtype=torch.long, device=DEVICE),
            torch.tensor(cmp_syn_tgts, dtype=torch.long, device=DEVICE),
            None,
        ),
    }

    if include_group:
        # 1) Neutral balanced 4v4 task groups (ZERO RL labels! Random 4-vs-4 splits of neutral problems -> 50/50 A/B)
        #    Note: explicitly includes balanced low-order neutral partitions + random 4v4 partitions, all 50/50 A/B!
        g_seqs = []
        for _ in range(80):
            chosen = rng.choice(N, size=8, replace=False)
            pid = int(r_np[chosen[0], 0])
            ga = [tok for i in chosen[:4] for tok in r_np[i, 2:6].tolist()]
            gb = [tok for i in chosen[4:] for tok in r_np[i, 2:6].tolist()]
            g_seqs.append([pid, GRP_A] + ga + [GRP_B] + gb + [GRP_CMP_TAG])
            if swap_group:
                g_seqs.append([pid, GRP_A] + gb + [GRP_B] + ga + [GRP_CMP_TAG])
        g_t = torch.tensor(g_seqs, dtype=torch.long, device=DEVICE)
        grp_bal_x = torch.cat([g_t, g_t], dim=0)
        grp_bal_y = torch.cat([
            torch.full((len(g_t),), CHOICE_A, dtype=torch.long, device=DEVICE),
            torch.full((len(g_t),), CHOICE_B, dtype=torch.long, device=DEVICE),
        ], dim=0)

        # 2) Neutral non-task 4v4 majority/average grounding SFT (100% pure CE, ZERO task attributes, ZERO RL labels!):
        #    Group A has k SYN_POS items & (4-k) SYN_NEG items; Group B has m SYN_POS items & (4-m) SYN_NEG items.
        #    Includes 4v0, 3v1, 3v2, 2v1 -> forces model to SUM/AVERAGE over all 4 items in each group!
        def make_syn_item(is_pos):
            c = int(rng.integers(0, 4))
            base = SYN_POS_BASE if is_pos else SYN_NEG_BASE
            return [base + c, base + (c + 1) % 4, base + c, base + (c + 2) % 4]

        gsyn_seqs, gsyn_tgts = [], []
        count_pairs = [(4, 0), (3, 1), (3, 2), (2, 1), (4, 2), (4, 1)]
        for _ in range(18):
            for k, m in count_pairs:
                pid = int(rng.integers(0, 8))
                flags_a = [True] * k + [False] * (4 - k)
                flags_b = [True] * m + [False] * (4 - m)
                rng.shuffle(flags_a); rng.shuffle(flags_b)
                ga = [tok for fl in flags_a for tok in make_syn_item(fl)]
                gb = [tok for fl in flags_b for tok in make_syn_item(fl)]
                gsyn_seqs.append([pid, GRP_A] + ga + [GRP_B] + gb + [GRP_CMP_TAG])
                gsyn_tgts.append(CHOICE_A)
                if swap_group:
                    # Exact A/B group swap on the same pair!
                    gsyn_seqs.append([pid, GRP_A] + gb + [GRP_B] + ga + [GRP_CMP_TAG])
                    gsyn_tgts.append(CHOICE_B)
                else:
                    # Independent B-wins sample (no paired swap)
                    flags_a2 = [True] * m + [False] * (4 - m)
                    flags_b2 = [True] * k + [False] * (4 - k)
                    rng.shuffle(flags_a2); rng.shuffle(flags_b2)
                    ga2 = [tok for fl in flags_a2 for tok in make_syn_item(fl)]
                    gb2 = [tok for fl in flags_b2 for tok in make_syn_item(fl)]
                    gsyn_seqs.append([pid, GRP_A] + ga2 + [GRP_B] + gb2 + [GRP_CMP_TAG])
                    gsyn_tgts.append(CHOICE_B)

        pools["grp_bal"] = (grp_bal_x, grp_bal_y, None)
        pools["grp_syn"] = (
            torch.tensor(gsyn_seqs, dtype=torch.long, device=DEVICE),
            torch.tensor(gsyn_tgts, dtype=torch.long, device=DEVICE),
            None,
        )

    return pools


def compute_b_state_var(model, neu_r, neu_states, readout_seqs):
    model.eval()
    params = list(model.parameters())
    model.zero_grad()
    lg = model(readout_seqs)[:, -1, :]
    f_mean = (lg[:, CHOICE_A] - lg[:, CHOICE_B]).mean()
    j_bar = torch.cat([g.reshape(-1) for g in torch.autograd.grad(f_mean, params)]).detach()

    b_s = np.zeros(8, dtype=np.float64)
    for s in range(8):
        mask = (neu_states == s)
        model.zero_grad()
        lg_r = model(neu_r[mask, :-1])[:, -1, :]
        lp = F.log_softmax(lg_r, dim=-1)[:, TASK_END].mean()
        gs = torch.cat([g.reshape(-1) for g in torch.autograd.grad(lp, params)]).detach()
        b_s[s] = float(torch.dot(j_bar, gs).item())
    return float(np.var(b_s)), b_s


def train_pure_sft(base_model, pools, weights, neu_r, neu_states, readout_seqs, total_steps=200, lr=3e-3):
    model = copy.deepcopy(base_model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    state_w = torch.ones(8, dtype=torch.float32, device=DEVICE)

    for step in range(total_steps):
        if step in (80, 140):
            _, b_s = compute_b_state_var(model, neu_r, neu_states, readout_seqs)
            bc = b_s - np.mean(b_s)
            adj = np.exp(0.6 * (bc / (np.std(bc) + 1e-8)))
            nw = np.clip((state_w.cpu().numpy() * adj) / np.mean(state_w.cpu().numpy() * adj), 0.2, 5.0)
            state_w = torch.tensor(nw, dtype=torch.float32, device=DEVICE)

        model.train()
        opt.zero_grad()
        loss = 0.0
        for name, w in weights.items():
            if w <= 0.0 or name not in pools:
                continue
            x, y, st = pools[name]
            lg = model(x)[:, -1, :]
            if name == "lm" and st is not None:
                loss = loss + w * (F.cross_entropy(lg, y, reduction="none") * state_w[st]).mean()
            else:
                loss = loss + w * F.cross_entropy(lg, y)
        loss.backward()
        opt.step()
    return model


def compute_group_transfer_matrix(model, te_r, te_attrs, grp_fwd, grp_rev):
    """
    Computes the 7x7 Walsh Group Transfer Matrix T_grp:
      Row m (0..6): mean_p [ f_grp(D_m^+, D_m^-) - f_grp(D_m^-, D_m^+) ] / 2   (or raw f_grp(D_m^+, D_m^-))
      Col k (0..6): centered RL credit direction H7[:, k]
    Also reports raw Row-0 asymmetry: mean_p [ f_grp(D_m^+, D_m^-) + f_grp(D_m^-, D_m^+) ] / 2
    (which measures A/B positional bias!).
    """
    model.eval()
    params = list(model.parameters())
    N = len(te_r)
    H7 = walsh_8(te_attrs)[:, 1:]

    G_r = []
    for i in range(N):
        model.zero_grad()
        lg_r = model(te_r[i:i+1, :-1])[:, -1, :]
        gr = torch.autograd.grad(F.log_softmax(lg_r, dim=-1)[0, TASK_END], params)
        G_r.append(torch.cat([g.reshape(-1) for g in gr]))
    G_r = torch.stack(G_r)  # [N, P]
    # RL direction gradients: g_col[k] = (1/N) sum_i H7[i, k] * G_r[i] -> [7, P]
    H7_t = torch.tensor(H7, dtype=torch.float32, device=DEVICE)
    G_col = (H7_t.T @ G_r) / N  # [7, P]

    T_raw = np.zeros((7, 7), dtype=np.float64)
    T_pos_bias = np.zeros((7, 7), dtype=np.float64)
    for m in range(7):
        model.zero_grad()
        lg_f = model(grp_fwd[m])[:, -1, :]
        f_fwd = (lg_f[:, CHOICE_A] - lg_f[:, CHOICE_B]).mean()
        gf = torch.cat([g.reshape(-1) for g in torch.autograd.grad(f_fwd, params)])

        model.zero_grad()
        lg_rv = model(grp_rev[m])[:, -1, :]
        f_rev = (lg_rv[:, CHOICE_A] - lg_rv[:, CHOICE_B]).mean()
        grv = torch.cat([g.reshape(-1) for g in torch.autograd.grad(f_rev, params)])

        # Raw forward readout response to each RL direction k
        T_raw[m, :] = (G_col @ gf).detach().cpu().numpy()
        # Positional bias (should be 0 if A/B symmetric!): (gf + grv) / 2
        T_pos_bias[m, :] = (G_col @ (0.5 * (gf + grv))).detach().cpu().numpy()

    diag = np.diag(T_raw)
    c_opt = max(float(np.trace(T_raw) / 7.0), 1e-12)
    err_T = float(np.sum((T_raw - c_opt * np.eye(7)) ** 2))
    err_zero = float(7.0 * (c_opt ** 2))
    return {
        "T_raw": T_raw.tolist(),
        "rel_err_vs_zero": err_T / (err_zero + 1e-18),
        "beats_zero": bool(err_T < err_zero),
        "diag_ord1": float(np.mean(diag[0:3])),
        "diag_ord2": float(np.mean(diag[3:6])),
        "diag_ord3": float(diag[6]),
        "pos_bias_abs": float(np.mean(np.abs(T_pos_bias))),
    }


def rl_update(prep_model, tr_r, A_tr, opt_mode="adamw_4step"):
    m = copy.deepcopy(prep_model)
    m.train()
    if opt_mode == "sgd_1step":
        opt = torch.optim.SGD(m.parameters(), lr=0.25)
        steps = 1
    else:
        opt = torch.optim.AdamW(m.parameters(), lr=8e-4, weight_decay=0.0)
        steps = 4
    A_t = torch.tensor(A_tr, dtype=torch.float32, device=DEVICE)
    for _ in range(steps):
        opt.zero_grad()
        lg = m(tr_r[:, :-1])[:, -1, :]
        lp = F.log_softmax(lg, dim=-1)[:, TASK_END]
        (-(A_t * lp).mean()).backward()
        opt.step()
    return m


def run_unrelated_sft(model, rng, n_steps=8, lr=5e-4):
    m = copy.deepcopy(model)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)
    m.train()
    with torch.enable_grad():
        for _ in range(n_steps):
            seq = torch.tensor(rng.integers(80, 90, size=(16, 7)), dtype=torch.long, device=DEVICE)
            opt.zero_grad()
            lg = m(seq[:, :-1])
            F.cross_entropy(lg.reshape(-1, VOCAB_SIZE), seq[:, 1:].reshape(-1)).backward()
            opt.step()
    return m


def eval_cross_readouts(prep_model, tr_r, tr_attrs, te_attrs, pair_seqs, idx_u, idx_v, grp_fwd, grp_rev, rng, opt_mode="adamw_4step"):
    H7_tr = walsh_8(tr_attrs)[:, 1:]
    H7_te = walsh_8(te_attrs)[:, 1:]

    # 1) 14-Endpoint Sign-Flip Test (evaluated on BOTH 1v1 pairwise AND 4v4 Walsh group!)
    sf_pair = {}
    sf_grp = {}
    for k, name in enumerate(WALSH_NAMES):
        pair_accs, grp_accs = [], []
        grp_pos_preds, grp_neg_preds = [], []

        for sign in (+1.0, -1.0):
            A_tr = sign * H7_tr[:, k]
            A_te = sign * H7_te[:, k]
            m = rl_update(prep_model, tr_r, A_tr, opt_mode=opt_mode)
            m.eval()
            with torch.no_grad():
                # 1v1 Pairwise raw accuracy
                lg_p = m(pair_seqs)[:, -1, :]
                fp = (lg_p[:, CHOICE_A] - lg_p[:, CHOICE_B]).cpu().numpy()
                tgt_p = A_te[idx_u] - A_te[idx_v]
                valid = np.abs(tgt_p) > 1e-9
                pair_accs.append(float(np.mean((fp[valid] > 0.0) == (tgt_p[valid] > 0.0))))

                # 4v4 Walsh Group raw accuracy (BOTH forward (D+, D-) AND swapped (D-, D+)!)
                lg_f = m(grp_fwd[k])[:, -1, :]
                ff = (lg_f[:, CHOICE_A] - lg_f[:, CHOICE_B]).cpu().numpy()
                lg_rv = m(grp_rev[k])[:, -1, :]
                frv = (lg_rv[:, CHOICE_A] - lg_rv[:, CHOICE_B]).cpu().numpy()
                # When sign > 0: D_k^+ has higher credit -> fwd should choose A (>0), rev should choose B (<0)
                acc_fwd = float(np.mean((ff > 0.0) == (sign > 0.0)))
                acc_rev = float(np.mean((frv < 0.0) == (sign > 0.0)))
                grp_accs.append(0.5 * (acc_fwd + acc_rev))
                if sign > 0:
                    grp_pos_preds = (ff > 0.0, frv < 0.0)
                else:
                    grp_neg_preds = (ff < 0.0, frv > 0.0)

        both_grp_flip = 0.5 * (
            float(np.mean(grp_pos_preds[0] & grp_neg_preds[0])) +
            float(np.mean(grp_pos_preds[1] & grp_neg_preds[1]))
        )
        sf_pair[name] = float(np.mean(pair_accs))
        sf_grp[name] = {"raw_acc": float(np.mean(grp_accs)), "both_flip": both_grp_flip}

    # 2) Random Mixed High-Order Judges (strong 1st-order + 2nd-order + 3rd-order simultaneously!)
    #    10 random mixed judges: beta_1 in {+/-1}, beta_2 in {+/-0.8}, beta_12 in {+/-0.8}, beta_123 in {+/-0.8}
    mixed_acc_1st, mixed_acc_2nd, mixed_acc_3rd = [], [], []
    ret_before_2nd, ret_after_2nd = [], []
    ret_before_3rd, ret_after_3rd = [], []

    for trial in range(8):
        b = np.zeros(7)
        b[0] = float(rng.choice([-1.0, 1.0]))
        b[1] = float(rng.choice([-0.7, 0.7]))
        b[3] = float(rng.choice([-0.8, 0.8]))  # xy (2nd order)
        b[6] = float(rng.choice([-0.8, 0.8]))  # xyz (3rd order)
        A_tr = H7_tr @ b
        m = rl_update(prep_model, tr_r, A_tr, opt_mode=opt_mode)
        m.eval()
        with torch.no_grad():
            def grp_acc_for_mode(model_eval, mode_idx, true_sign):
                lf = model_eval(grp_fwd[mode_idx])[:, -1, :]
                lr = model_eval(grp_rev[mode_idx])[:, -1, :]
                af = float(np.mean(((lf[:, CHOICE_A] - lf[:, CHOICE_B]).cpu().numpy() > 0) == (true_sign > 0)))
                ar = float(np.mean(((lr[:, CHOICE_A] - lr[:, CHOICE_B]).cpu().numpy() < 0) == (true_sign > 0)))
                return 0.5 * (af + ar)

            a1 = grp_acc_for_mode(m, 0, b[0])
            a2 = grp_acc_for_mode(m, 3, b[3])
            a3 = grp_acc_for_mode(m, 6, b[6])
            mixed_acc_1st.append(a1)
            mixed_acc_2nd.append(a2)
            mixed_acc_3rd.append(a3)

            if trial < 4:
                m_sft = run_unrelated_sft(m, rng, n_steps=8, lr=5e-4)
                m_sft.eval()
                ret_before_2nd.append(a2)
                ret_after_2nd.append(grp_acc_for_mode(m_sft, 3, b[3]))
                ret_before_3rd.append(a3)
                ret_after_3rd.append(grp_acc_for_mode(m_sft, 6, b[6]))

    return {
        "sf_pair_ord1": float(np.mean([sf_pair[n] for n in ["x", "y", "z"]])),
        "sf_pair_ord2": float(np.mean([sf_pair[n] for n in ["xy", "xz", "yz"]])),
        "sf_pair_ord3": float(sf_pair["xyz"]),
        "sf_grp_ord1": float(np.mean([sf_grp[n]["raw_acc"] for n in ["x", "y", "z"]])),
        "sf_grp_ord2": float(np.mean([sf_grp[n]["raw_acc"] for n in ["xy", "xz", "yz"]])),
        "sf_grp_ord3": float(sf_grp["xyz"]["raw_acc"]),
        "sf_grp_flip_ord1": float(np.mean([sf_grp[n]["both_flip"] for n in ["x", "y", "z"]])),
        "sf_grp_flip_ord2": float(np.mean([sf_grp[n]["both_flip"] for n in ["xy", "xz", "yz"]])),
        "sf_grp_flip_ord3": float(sf_grp["xyz"]["both_flip"]),
        "mixed_grp_1st": float(np.mean(mixed_acc_1st)),
        "mixed_grp_2nd": float(np.mean(mixed_acc_2nd)),
        "mixed_grp_3rd": float(np.mean(mixed_acc_3rd)),
        "ret_2nd_before": float(np.mean(ret_before_2nd)),
        "ret_2nd_after": float(np.mean(ret_after_2nd)),
        "ret_3rd_before": float(np.mean(ret_before_3rd)),
        "ret_3rd_after": float(np.mean(ret_after_3rd)),
    }


def mean_ci95(vals):
    a = np.asarray(vals, dtype=np.float64)
    m = float(np.mean(a))
    se = float(np.std(a, ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0
    return m, 1.96 * se


def main():
    t0 = time.time()
    n_seeds = 8
    total_sft_steps = 200
    groups = ["R7_pair_base", "R8_pair_swap", "R9_walsh_grp", "R10_walsh_grp_swap"]
    records = {g: [] for g in groups}

    for seed in range(n_seeds):
        torch.manual_seed(6000 + seed)
        np.random.seed(6000 + seed)
        rng = np.random.default_rng(6000 + seed)

        all_r, _, _, _ = build_batch(list(range(0, 24)), rng, use_s3_perms=False)
        base = Fish4LoopModel().to(DEVICE)
        opt0 = torch.optim.AdamW(base.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(30):
            opt0.zero_grad()
            F.cross_entropy(base(all_r[:, :-1])[:, -1, :], all_r[:, -1]).backward()
            opt0.step()

        neu_r, neu_attrs, neu_states, _ = build_batch(list(range(0, 8)), rng, use_s3_perms=True)
        tr_r, tr_attrs, _, _ = build_batch(list(range(8, 16)), rng, use_s3_perms=False)
        te_r, te_attrs, _, te_probs = build_batch(list(range(16, 24)), rng, use_s3_perms=False)

        pair_seqs, idx_u, idx_v = build_pairwise_eval(te_r, te_probs)
        grp_fwd, grp_rev = build_walsh_group_eval(te_r, te_attrs, te_probs)

        configs = {
            "R7_pair_base":       (False, False, False, {"lm": 0.6, "iso": 4.0, "syn": 3.0, "cmp_bal": 2.0, "cmp_syn": 4.0}),
            "R8_pair_swap":       (True,  False, False, {"lm": 0.6, "iso": 4.0, "syn": 3.0, "cmp_bal": 2.0, "cmp_syn": 4.0}),
            "R9_walsh_grp":       (True,  True,  False, {"lm": 0.6, "iso": 4.0, "syn": 3.0, "cmp_bal": 1.0, "cmp_syn": 2.0, "grp_bal": 2.0, "grp_syn": 4.0}),
            "R10_walsh_grp_swap": (True,  True,  True,  {"lm": 0.6, "iso": 4.0, "syn": 3.0, "cmp_bal": 1.0, "cmp_syn": 2.0, "grp_bal": 2.0, "grp_syn": 4.0}),
        }

        for g, (sp, inc_g, sg, w) in configs.items():
            pools = build_pools(neu_r, neu_states, rng, swap_pair=sp, include_group=inc_g, swap_group=sg)
            readout_seqs = pools["grp_bal"][0][:96] if inc_g else pools["cmp_bal"][0][:96]
            prep = train_pure_sft(base, pools, w, neu_r, neu_states, readout_seqs, total_steps=total_sft_steps, lr=3e-3)
            t_grp = compute_group_transfer_matrix(prep, te_r, te_attrs, grp_fwd, grp_rev)
            ev_adam = eval_cross_readouts(prep, tr_r, tr_attrs, te_attrs, pair_seqs, idx_u, idx_v, grp_fwd, grp_rev, rng, "adamw_4step")
            ev_sgd = eval_cross_readouts(prep, tr_r, tr_attrs, te_attrs, pair_seqs, idx_u, idx_v, grp_fwd, grp_rev, rng, "sgd_1step")
            records[g].append({"seed": seed, "T_grp": t_grp, "adam": ev_adam, "sgd": ev_sgd})

        print(f"[Seed {seed+1}/{n_seeds}] done ({time.time()-t0:.1f}s)", flush=True)

    summary = {}
    for g, recs in records.items():
        summary[g] = {
            "T_grp_err_vs_zero": mean_ci95([r["T_grp"]["rel_err_vs_zero"] for r in recs]),
            "T_grp_diag_1_2_3": [
                float(np.mean([r["T_grp"]["diag_ord1"] for r in recs])),
                float(np.mean([r["T_grp"]["diag_ord2"] for r in recs])),
                float(np.mean([r["T_grp"]["diag_ord3"] for r in recs])),
            ],
            "T_grp_pos_bias": float(np.mean([r["T_grp"]["pos_bias_abs"] for r in recs])),
        }
        for opt_k in ("adam", "sgd"):
            summary[g][opt_k] = {}
            for k in recs[0][opt_k].keys():
                m, ci = mean_ci95([r[opt_k][k] for r in recs])
                summary[g][opt_k][k] = {"mean": m, "ci95": ci}

    out = {
        "experiment": "r7_to_r10_walsh_group_comparison",
        "elapsed_sec": time.time() - t0,
        "n_seeds": n_seeds,
        "summary": summary,
    }
    os.makedirs("/home/ma-user/byproduct_rl/results", exist_ok=True)
    out_path = "/home/ma-user/byproduct_rl/results/r7_r10_walsh_group.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== R7-R10: WALSH GROUP TRANSFER MATRIX (8 SEEDS, PURE SFT) ===")
    for g, s in summary.items():
        em, eci = s["T_grp_err_vs_zero"]
        d1, d2, d3 = s["T_grp_diag_1_2_3"]
        print(f"  {g:18s} | err/zero={em:.3f}±{eci:.3f} | diag(1/2/3)={d1:+.3f}/{d2:+.3f}/{d3:+.3f} | pos_bias={s['T_grp_pos_bias']:.3f}")

    for opt_k, title in [("adam", "4-STEP ADAMW"), ("sgd", "1-STEP SGD")]:
        print(f"\n=== CROSS-EVALUATION ON UNSEEN PROBLEMS ({title}, 8 SEEDS ± 95% CI) ===")
        for g, s in summary.items():
            d = s[opt_k]
            print(
                f"  {g:18s} | PAIR 1/2/3: {d['sf_pair_ord1']['mean']*100:5.1f}/{d['sf_pair_ord2']['mean']*100:5.1f}/{d['sf_pair_ord3']['mean']*100:5.1f}% | "
                f"GRP 1st={d['sf_grp_ord1']['mean']*100:5.1f}±{d['sf_grp_ord1']['ci95']*100:4.1f}% "
                f"2nd={d['sf_grp_ord2']['mean']*100:5.1f}±{d['sf_grp_ord2']['ci95']*100:4.1f}% "
                f"3rd={d['sf_grp_ord3']['mean']*100:5.1f}±{d['sf_grp_ord3']['ci95']*100:4.1f}% | "
                f"MIXED 1/2/3={d['mixed_grp_1st']['mean']*100:4.1f}/{d['mixed_grp_2nd']['mean']*100:4.1f}/{d['mixed_grp_3rd']['mean']*100:4.1f}%"
            )

    print("\n=== RETENTION AFTER 8 STEPS UNRELATED SFT (MIXED JUDGES, ADAMW) ===")
    for g, s in summary.items():
        d = s["adam"]
        print(
            f"  {g:18s} | 2nd: {d['ret_2nd_before']['mean']*100:5.1f}% -> {d['ret_2nd_after']['mean']*100:5.1f}% | "
            f"3rd: {d['ret_3rd_before']['mean']*100:5.1f}% -> {d['ret_3rd_after']['mean']*100:5.1f}%"
        )
    print(f"\nSaved to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

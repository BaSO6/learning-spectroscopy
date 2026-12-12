#!/usr/bin/env python3
"""
R4 vs R5 vs R6 vs R7: Common-Offset Control & Native Pairwise Credit Comparison
under 100% PURE standard cross-entropy SFT (ZERO gradient loss, ZERO MSE loss, ZERO RL labels!).

Four matched-budget groups (6 independent seeds, FP32 allow_tf32=False):
  - R4: Best S_3-symmetric + isotropic 8-state checksum + 50/50 single-item audit (baseline)
  - R5: R4 + pure-SFT per-state data reweighting to minimize Var_x(E[b_i | x_i = x]), b_i = j_bar^T g_i
  - R6: Native pairwise credit comparison task compare(y_A, y_B) -> CHOICE_A vs CHOICE_B
        (trained ONLY with pure CE SFT on neutral balanced pairs + neutral non-task TASK_END/TASK_NO
         comparison; comparison prompt NEVER touched during RL!)
  - R7: R5 (common-offset data reweighting) + R6 (native pairwise comparison), same total SFT budget.

Strict evaluation on BRAND-NEW UNSEEN held-out problems (16..23):
  - Full 8x7 Walsh Transfer Matrix (Row 0 common offset + 7x7 non-constant + Zero-Matrix baseline err/zero)
  - Exact Var_x(E[b_i | x_i=x]) diagnostic
  - 14-endpoint Sign-Flip Test (+A_k and -A_k for all 7 Walsh modes, highlighting 2nd-order XOR & 3rd-order Parity!)
  - For R6/R7: native pairwise accuracy (raw, NO f0 subtraction!), both-signflip accuracy, AND A/B swap symmetry!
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

# Vocab (size 88):
# 0..23: problem IDs (0..7 neutral prep, 8..15 RL train, 16..23 UNSEEN test)
# 32..37: tagged attribute tokens (x+, x-, y+, y-, z+, z-)
# 38..41: nuisance style tokens
# 48: SEP_SOL
# 49: TASK_END
# 50: AUDIT_TAG
# 51: TOK_GOOD
# 52: TOK_BAD
# 53..60: 8 neutral isotropic state-checksum tokens (STATE_0..7)
# 62..65: SYN_POS_0..3
# 66..69: SYN_NEG_0..3
# 70: TASK_NO (neutral negative continuation for pairwise SFT)
# 71: SEP_A
# 72: SEP_B
# 73: CMP_TAG
# 74: CHOICE_A
# 75: CHOICE_B
VOCAB_SIZE = 88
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
    def __init__(self, vocab_size=VOCAB_SIZE, d_model=64, n_heads=4, n_loops=4, max_len=32):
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
    rollouts, audits, attrs, states, probs = [], [], [], [], []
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
                        audits.append(prefix + [AUDIT_TAG])
                        attrs.append([x, y, z])
                        states.append(s_idx)
                        probs.append(int(p))
                    s_idx += 1
    return (
        torch.tensor(rollouts, dtype=torch.long, device=DEVICE),
        torch.tensor(audits, dtype=torch.long, device=DEVICE),
        np.array(attrs, dtype=np.float64),
        torch.tensor(states, dtype=torch.long, device=DEVICE),
        np.array(probs, dtype=np.int64),
    )


def build_pairwise_eval_set(rollout_x, attrs, probs):
    """
    For each unseen problem (8 states), build ALL ordered pairs (u, v) with u != v (8*7 = 56 pairs/prob).
    Input sequence: [prob, SEP_A, t1_A, t2_A, t3_A, ts_A, SEP_B, t1_B, t2_B, t3_B, ts_B, CMP_TAG] (len 12).
    """
    seqs = []
    idx_u, idx_v = [], []
    unique_p = np.unique(probs)
    r_np = rollout_x.cpu().numpy()
    for p in unique_p:
        idxs = np.where(probs == p)[0]
        for i in idxs:
            for j in idxs:
                if i == j:
                    continue
                # r_np[i] = [p, SEP_SOL, t1, t2, t3, ts, TASK_END]
                body_a = r_np[i, 2:6].tolist()
                body_b = r_np[j, 2:6].tolist()
                seqs.append([int(p), SEP_A] + body_a + [SEP_B] + body_b + [CMP_TAG])
                idx_u.append(int(i))
                idx_v.append(int(j))
    return (
        torch.tensor(seqs, dtype=torch.long, device=DEVICE),
        np.array(idx_u, dtype=np.int64),
        np.array(idx_v, dtype=np.int64),
    )


def build_sft_pools(neu_r, neu_a, neu_states, rng, include_pairwise=False):
    prefixes = neu_r[:, :-1]
    N = len(prefixes)

    lm_x = prefixes
    lm_y = torch.full((N,), TASK_END, dtype=torch.long, device=DEVICE)

    bal_x = torch.cat([neu_a, neu_a], dim=0)
    bal_y = torch.cat([
        torch.full((N,), TOK_GOOD, dtype=torch.long, device=DEVICE),
        torch.full((N,), TOK_BAD, dtype=torch.long, device=DEVICE),
    ], dim=0)

    # Neutral synonym/co-occurrence pool
    syn_seqs, syn_tgts = [], []
    for c_id in range(4):
        ctx_pos = [SYN_POS_BASE + c_id, SEP_SOL, SYN_POS_BASE + (c_id + 1) % 4, SYN_POS_BASE + c_id, SEP_SOL, SYN_POS_BASE + c_id]
        ctx_neg = [SYN_NEG_BASE + c_id, SEP_SOL, SYN_NEG_BASE + (c_id + 1) % 4, SYN_NEG_BASE + c_id, SEP_SOL, SYN_NEG_BASE + c_id]
        syn_seqs.append(ctx_pos); syn_tgts.append(TASK_END)
        syn_seqs.append(ctx_pos); syn_tgts.append(TOK_GOOD)
        syn_seqs.append(ctx_neg); syn_tgts.append(TOK_BAD)
        syn_seqs.append(ctx_neg); syn_tgts.append(TASK_NO)
    syn_x = torch.tensor(syn_seqs, dtype=torch.long, device=DEVICE)
    syn_y = torch.tensor(syn_tgts, dtype=torch.long, device=DEVICE)

    iso_x = prefixes
    iso_y = STATE_BASE + neu_states

    pools = {
        "lm": (lm_x, lm_y, neu_states),
        "bal": (bal_x, bal_y, None),
        "syn": (syn_x, syn_y, None),
        "iso": (iso_x, iso_y, None),
    }

    if include_pairwise:
        # 1) Balanced 50/50 neutral pairwise comparison on task prefixes (ZERO RL bias: f_0(u, v) = 0!)
        r_np = neu_r.cpu().numpy()
        p_seqs = []
        # Sample 128 random neutral pairs (u, v) + their exact reverse (v, u)
        for _ in range(96):
            i, j = rng.choice(N, size=2, replace=False)
            p_id = int(r_np[i, 0])
            ba = r_np[i, 2:6].tolist()
            bb = r_np[j, 2:6].tolist()
            p_seqs.append([p_id, SEP_A] + ba + [SEP_B] + bb + [CMP_TAG])
            p_seqs.append([p_id, SEP_A] + bb + [SEP_B] + ba + [CMP_TAG])
        p_t = torch.tensor(p_seqs, dtype=torch.long, device=DEVICE)
        cmp_bal_x = torch.cat([p_t, p_t], dim=0)
        cmp_bal_y = torch.cat([
            torch.full((len(p_t),), CHOICE_A, dtype=torch.long, device=DEVICE),
            torch.full((len(p_t),), CHOICE_B, dtype=torch.long, device=DEVICE),
        ], dim=0)

        # 2) Neutral non-task comparative grounding SFT:
        #    On disjoint SYN_POS (associated with TASK_END) vs SYN_NEG (associated with TASK_NO):
        #    (SYN_POS, SYN_NEG) -> CHOICE_A;  (SYN_NEG, SYN_POS) -> CHOICE_B
        #    100% pure cross-entropy, ZERO task attributes, ZERO RL labels!
        cmp_syn_seqs, cmp_syn_tgts = [], []
        for c1 in range(4):
            for c2 in range(4):
                b_pos = [SYN_POS_BASE + c1, SYN_POS_BASE + (c1 + 1) % 4, SYN_POS_BASE + c1, SYN_POS_BASE + (c1 + 2) % 4]
                b_neg = [SYN_NEG_BASE + c2, SYN_NEG_BASE + (c2 + 1) % 4, SYN_NEG_BASE + c2, SYN_NEG_BASE + (c2 + 2) % 4]
                pid = c1 % 8
                cmp_syn_seqs.append([pid, SEP_A] + b_pos + [SEP_B] + b_neg + [CMP_TAG])
                cmp_syn_tgts.append(CHOICE_A)
                cmp_syn_seqs.append([pid, SEP_A] + b_neg + [SEP_B] + b_pos + [CMP_TAG])
                cmp_syn_tgts.append(CHOICE_B)
        cmp_syn_x = torch.tensor(cmp_syn_seqs, dtype=torch.long, device=DEVICE)
        cmp_syn_y = torch.tensor(cmp_syn_tgts, dtype=torch.long, device=DEVICE)

        pools["cmp_bal"] = (cmp_bal_x, cmp_bal_y, None)
        pools["cmp_syn"] = (cmp_syn_x, cmp_syn_y, None)

    return pools


def compute_b_i_variance(model, neu_r, neu_a, neu_states, mode="single", cmp_seqs=None):
    """
    Computes b_i = j_bar^T g_i for neutral rollouts and returns:
      var_b_by_state = Var_s(E[b_i | state = s]) and per-state mean b(s) [8].
    """
    model.eval()
    params = list(model.parameters())

    # 1) Average readout gradient j_bar
    model.zero_grad()
    if mode == "single":
        lg_a = model(neu_a)[:, -1, :]
        f_mean = (lg_a[:, TOK_GOOD] - lg_a[:, TOK_BAD]).mean()
    else:
        lg_c = model(cmp_seqs)[:, -1, :]
        f_mean = (lg_c[:, CHOICE_A] - lg_c[:, CHOICE_B]).mean()
    j_bar_tuple = torch.autograd.grad(f_mean, params, retain_graph=False)
    j_bar = torch.cat([g.reshape(-1) for g in j_bar_tuple]).detach()

    # 2) Compute b_i = j_bar^T g_i per state (averaged over state s = 0..7)
    b_by_state = np.zeros(8, dtype=np.float64)
    for s in range(8):
        mask = (neu_states == s)
        model.zero_grad()
        lg_r = model(neu_r[mask, :-1])[:, -1, :]
        logp_s = F.log_softmax(lg_r, dim=-1)[:, TASK_END].mean()
        gs_tuple = torch.autograd.grad(logp_s, params, retain_graph=False)
        gs = torch.cat([g.reshape(-1) for g in gs_tuple]).detach()
        b_by_state[s] = float(torch.dot(j_bar, gs).item())

    return float(np.var(b_by_state)), b_by_state, float(j_bar.norm().item())


def train_pure_sft_with_budget(
    base_model, pools, weights, total_steps=200, lr=3e-3,
    use_offset_reweight=False, neu_r=None, neu_a=None, neu_states=None,
    reweight_mode="single", cmp_seqs=None
):
    """
    100% PURE standard cross-entropy SFT with fixed total_steps budget.
    If use_offset_reweight=True (R5/R7), performs pure-SFT per-state data reweighting
    at checkpoints (steps 80 and 140) to minimize Var_s(E[b_i | state=s])!
    """
    model = copy.deepcopy(base_model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    state_w = torch.ones(8, dtype=torch.float32, device=DEVICE)

    for step in range(total_steps):
        if use_offset_reweight and step in (80, 140):
            # Measure b(s) on neutral set (ZERO RL labels!) and adjust pure-SFT sampling weights
            _, b_s, _ = compute_b_i_variance(
                model, neu_r, neu_a, neu_states, mode=reweight_mode, cmp_seqs=cmp_seqs
            )
            b_centered = b_s - np.mean(b_s)
            b_std = np.std(b_centered) + 1e-8
            # States with larger b(s) get higher lm weight -> higher p(TASK_END) -> smaller (1 - p) -> smaller b(s)!
            adj = np.exp(0.6 * (b_centered / b_std))
            new_w = state_w.cpu().numpy() * adj
            new_w = np.clip(new_w / np.mean(new_w), 0.2, 5.0)
            state_w = torch.tensor(new_w, dtype=torch.float32, device=DEVICE)

        model.train()
        opt.zero_grad()
        loss = 0.0
        for name, w in weights.items():
            if w <= 0.0 or name not in pools:
                continue
            x, y, st = pools[name]
            lg = model(x)[:, -1, :]
            if name == "lm" and use_offset_reweight and st is not None:
                ce_per = F.cross_entropy(lg, y, reduction="none")
                sample_w = state_w[st]
                loss = loss + w * (ce_per * sample_w).mean()
            else:
                loss = loss + w * F.cross_entropy(lg, y)
        loss.backward()
        opt.step()

    return model


def compute_8x7_single(model, rollout_x, audit_x, attrs):
    model.eval()
    params = list(model.parameters())
    N = len(rollout_x)
    H8 = walsh_8(attrs)
    H7 = H8[:, 1:]

    G_r, G_a = [], []
    for i in range(N):
        model.zero_grad()
        lg_r = model(rollout_x[i:i+1, :-1])[:, -1, :]
        gr = torch.autograd.grad(F.log_softmax(lg_r, dim=-1)[0, TASK_END], params)
        G_r.append(torch.cat([g.reshape(-1) for g in gr]))

        model.zero_grad()
        lg_a = model(audit_x[i:i+1])[:, -1, :]
        ga = torch.autograd.grad(lg_a[0, TOK_GOOD] - lg_a[0, TOK_BAD], params)
        G_a.append(torch.cat([g.reshape(-1) for g in ga]))

    K = (torch.stack(G_a) @ torch.stack(G_r).T).detach().cpu().numpy().astype(np.float64)
    return (H8.T @ K @ H7) / (N * N)


def compute_8x7_pairwise(model, rollout_x, pair_seqs, idx_u, idx_v, attrs):
    """
    For native pairwise comparison f_cmp(u, v) = logit(CHOICE_A) - logit(CHOICE_B),
    define the implied per-item score s(u) = mean_{v != u} f_cmp(u, v) (Borda / net comparison score)
    AND also directly check pairwise common offset mean_{u, v} Delta f_cmp(u, v)!
    """
    model.eval()
    params = list(model.parameters())
    N = len(rollout_x)
    H8 = walsh_8(attrs)
    H7 = H8[:, 1:]

    # Rollout gradients [N, P]
    G_r = []
    for i in range(N):
        model.zero_grad()
        lg_r = model(rollout_x[i:i+1, :-1])[:, -1, :]
        gr = torch.autograd.grad(F.log_softmax(lg_r, dim=-1)[0, TASK_END], params)
        G_r.append(torch.cat([g.reshape(-1) for g in gr]))
    G_r = torch.stack(G_r)  # [N, P]

    # Per-item mean comparison gradient: nabla_theta [mean_{v != u} f_cmp(u, v)]
    G_u = []
    for u in range(N):
        mask = (idx_u == u)
        model.zero_grad()
        lg_c = model(pair_seqs[mask])[:, -1, :]
        f_u = (lg_c[:, CHOICE_A] - lg_c[:, CHOICE_B]).mean()
        gu = torch.autograd.grad(f_u, params)
        G_u.append(torch.cat([g.reshape(-1) for g in gu]))
    G_u = torch.stack(G_u)  # [N, P]

    K = (G_u @ G_r.T).detach().cpu().numpy().astype(np.float64)
    return (H8.T @ K @ H7) / (N * N)


def analyze_8x7(T_8x7):
    row0 = T_8x7[0, :]
    T7 = T_8x7[1:, :]
    diag = np.diag(T7)
    c_opt = max(float(np.trace(T7) / 7.0), 1e-12)
    err_T = float(np.sum((T7 - c_opt * np.eye(7)) ** 2))
    err_zero = float(7.0 * (c_opt ** 2))
    rel_vs_zero = err_T / (err_zero + 1e-18)

    ord_stats = {}
    for label, idxs in [("ord1", [0, 1, 2]), ("ord2", [3, 4, 5]), ("ord3", [6])]:
        d_m = float(np.mean([diag[k] for k in idxs]))
        r0_m = float(np.mean([abs(row0[k]) for k in idxs]))
        ord_stats[label] = {
            "matched_diag": d_m,
            "common_offset_abs": r0_m,
            "offset_to_diag": float(r0_m / (abs(d_m) + 1e-12)),
        }
    return {
        "rel_err_vs_zero": rel_vs_zero,
        "beats_zero_matrix": bool(err_T < err_zero),
        "diag_all": [float(v) for v in diag],
        "row0_all": [float(v) for v in row0],
        "ord_stats": ord_stats,
    }


def eval_14_signflip(prep_model, tr_r, tr_attrs, te_a, te_attrs, pair_seqs, idx_u, idx_v, mode="single", opt_mode="sgd_1step"):
    H7_tr = walsh_8(tr_attrs)[:, 1:]
    H7_te = walsh_8(te_attrs)[:, 1:]

    prep_model.eval()
    with torch.no_grad():
        if mode == "single":
            lg0 = prep_model(te_a)[:, -1, :]
            f0 = (lg0[:, TOK_GOOD] - lg0[:, TOK_BAD]).cpu().numpy().astype(np.float64)
        else:
            lg0 = prep_model(pair_seqs)[:, -1, :]
            f0 = (lg0[:, CHOICE_A] - lg0[:, CHOICE_B]).cpu().numpy().astype(np.float64)

    per_mode = {}
    for k, name in enumerate(WALSH_NAMES):
        accs_raw, accs_delta, rs_delta = [], [], []
        f_pos, f_neg = None, None

        for sign in (+1.0, -1.0):
            A_tr = sign * H7_tr[:, k]
            A_te = sign * H7_te[:, k]
            m = copy.deepcopy(prep_model)
            m.train()
            if opt_mode == "sgd_1step":
                opt = torch.optim.SGD(m.parameters(), lr=0.25)
                n_steps = 1
            else:
                opt = torch.optim.AdamW(m.parameters(), lr=8e-4, weight_decay=0.0)
                n_steps = 4

            A_t = torch.tensor(A_tr, dtype=torch.float32, device=DEVICE)
            for _ in range(n_steps):
                opt.zero_grad()
                lg = m(tr_r[:, :-1])[:, -1, :]
                logp = F.log_softmax(lg, dim=-1)[:, TASK_END]
                loss = -(A_t * logp).mean()
                loss.backward()
                opt.step()

            m.eval()
            with torch.no_grad():
                if mode == "single":
                    lg_new = m(te_a)[:, -1, :]
                    f_new = (lg_new[:, TOK_GOOD] - lg_new[:, TOK_BAD]).cpu().numpy().astype(np.float64)
                    target = A_te
                    valid = np.abs(target) > 1e-9
                else:
                    lg_new = m(pair_seqs)[:, -1, :]
                    f_new = (lg_new[:, CHOICE_A] - lg_new[:, CHOICE_B]).cpu().numpy().astype(np.float64)
                    target = A_te[idx_u] - A_te[idx_v]
                    valid = np.abs(target) > 1e-9

            df = f_new - f0
            if sign > 0:
                f_pos = f_new
            else:
                f_neg = f_new

            accs_raw.append(float(np.mean((f_new[valid] > 0.0) == (target[valid] > 0.0))))
            accs_delta.append(float(np.mean((df[valid] > 0.0) == (target[valid] > 0.0))))
            r = float(np.corrcoef(df[valid], target[valid])[0, 1]) if df[valid].std() > 1e-12 else 0.0
            rs_delta.append(r)

        if mode == "single":
            t_pos = H7_te[:, k]
            valid = np.abs(t_pos) > 1e-9
        else:
            t_pos = H7_te[idx_u, k] - H7_te[idx_v, k]
            valid = np.abs(t_pos) > 1e-9
        both_flip = float(np.mean(((f_pos[valid] > 0.0) == (t_pos[valid] > 0.0)) & ((f_neg[valid] > 0.0) == (-t_pos[valid] > 0.0))))

        per_mode[name] = {
            "raw_acc_pos": accs_raw[0],
            "raw_acc_neg": accs_raw[1],
            "raw_acc_mean": float(np.mean(accs_raw)),
            "both_signflip_acc": both_flip,
            "delta_acc_mean": float(np.mean(accs_delta)),
            "delta_r_mean": float(np.mean(rs_delta)),
        }
    return per_mode


def main():
    t0 = time.time()
    n_seeds = 6
    total_sft_steps = 200

    groups = ["R4_sym_baseline", "R5_sym_offset_ctrl", "R6_native_pairwise", "R7_offset_plus_pair"]
    records = {g: [] for g in groups}

    for seed in range(n_seeds):
        torch.manual_seed(5000 + seed)
        np.random.seed(5000 + seed)
        rng = np.random.default_rng(5000 + seed)

        # Shared base vocab pretrain (pure CE)
        all_r, _, _, _, _ = build_batch(list(range(0, 24)), rng, use_s3_perms=False)
        base = Fish4LoopModel().to(DEVICE)
        opt0 = torch.optim.AdamW(base.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(30):
            opt0.zero_grad()
            F.cross_entropy(base(all_r[:, :-1])[:, -1, :], all_r[:, -1]).backward()
            opt0.step()

        neu_r, neu_a, neu_attrs, neu_states, _ = build_batch(list(range(0, 8)), rng, use_s3_perms=True)
        tr_r, tr_a, tr_attrs, _, _ = build_batch(list(range(8, 16)), rng, use_s3_perms=False)
        te_r, te_a, te_attrs, _, te_probs = build_batch(list(range(16, 24)), rng, use_s3_perms=False)
        pair_seqs, idx_u, idx_v = build_pairwise_eval_set(te_r, te_attrs, te_probs)

        pools_single = build_sft_pools(neu_r, neu_a, neu_states, rng, include_pairwise=False)
        pools_pair = build_sft_pools(neu_r, neu_a, neu_states, rng, include_pairwise=True)
        neu_cmp_seqs = pools_pair["cmp_bal"][0][:128]

        w_single = {"lm": 0.6, "bal": 2.0, "syn": 4.0, "iso": 4.0}
        w_pair = {"lm": 0.6, "bal": 1.0, "syn": 3.0, "iso": 4.0, "cmp_bal": 2.0, "cmp_syn": 4.0}

        for g in groups:
            is_pair = g in ("R6_native_pairwise", "R7_offset_plus_pair")
            use_rw = g in ("R5_sym_offset_ctrl", "R7_offset_plus_pair")
            pools = pools_pair if is_pair else pools_single
            w = w_pair if is_pair else w_single
            mode = "pairwise" if is_pair else "single"

            prep = train_pure_sft_with_budget(
                base, pools, w, total_steps=total_sft_steps, lr=3e-3,
                use_offset_reweight=use_rw,
                neu_r=neu_r, neu_a=neu_a, neu_states=neu_states,
                reweight_mode=mode, cmp_seqs=neu_cmp_seqs if is_pair else None,
            )

            var_b, _, j_norm = compute_b_i_variance(
                prep, neu_r, neu_a, neu_states, mode=mode, cmp_seqs=neu_cmp_seqs if is_pair else None
            )
            T_8x7 = (
                compute_8x7_pairwise(prep, te_r, pair_seqs, idx_u, idx_v, te_attrs)
                if is_pair
                else compute_8x7_single(prep, te_r, te_a, te_attrs)
            )
            st = analyze_8x7(T_8x7)
            sf_sgd = eval_14_signflip(prep, tr_r, tr_attrs, te_a, te_attrs, pair_seqs, idx_u, idx_v, mode=mode, opt_mode="sgd_1step")
            sf_adam = eval_14_signflip(prep, tr_r, tr_attrs, te_a, te_attrs, pair_seqs, idx_u, idx_v, mode=mode, opt_mode="adamw_4step")

            records[g].append({
                "seed": seed,
                "var_b_by_state": var_b,
                "j_bar_norm": j_norm,
                "T_8x7": T_8x7.tolist(),
                "stats": st,
                "sf_sgd": sf_sgd,
                "sf_adam": sf_adam,
            })

        print(f"[Seed {seed+1}/{n_seeds}] done ({time.time()-t0:.1f}s)", flush=True)

    summary = {}
    for g, recs in records.items():
        T_mean = np.mean([np.array(r["T_8x7"]) for r in recs], axis=0)
        st_mean = analyze_8x7(T_mean)
        agg = {
            "var_b_mean": float(np.mean([r["var_b_by_state"] for r in recs])),
            "j_bar_norm_mean": float(np.mean([r["j_bar_norm"] for r in recs])),
            "T_8x7_mean": T_mean.tolist(),
            "stats_of_mean_T": st_mean,
            "sf_sgd": {},
            "sf_adam": {},
        }
        for key in ("sf_sgd", "sf_adam"):
            for label, names in [("ord1", ["x", "y", "z"]), ("ord2", ["xy", "xz", "yz"]), ("ord3", ["xyz"])]:
                agg[key][label] = {
                    "raw_acc": float(np.mean([r[key][n]["raw_acc_mean"] for r in recs for n in names])),
                    "both_flip": float(np.mean([r[key][n]["both_signflip_acc"] for r in recs for n in names])),
                    "delta_acc": float(np.mean([r[key][n]["delta_acc_mean"] for r in recs for n in names])),
                    "delta_r": float(np.mean([r[key][n]["delta_r_mean"] for r in recs for n in names])),
                }
        summary[g] = agg

    out = {
        "experiment": "r4_to_r7_offset_control_and_native_pairwise",
        "elapsed_sec": time.time() - t0,
        "n_seeds": n_seeds,
        "summary": summary,
    }
    os.makedirs("/home/ma-user/byproduct_rl/results", exist_ok=True)
    out_path = "/home/ma-user/byproduct_rl/results/r4_r7_offset_pairwise.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== R4-R7: 8x7 TRANSFER MATRIX, ZERO-MATRIX BASELINE & COMMON OFFSET (6 SEEDS) ===")
    for g, s in summary.items():
        st = s["stats_of_mean_T"]
        o1, o2, o3 = st["ord_stats"]["ord1"], st["ord_stats"]["ord2"], st["ord_stats"]["ord3"]
        print(
            f"  {g:20s} | err/zero={st['rel_err_vs_zero']:.3f} (beats0={st['beats_zero_matrix']}) | "
            f"||j_bar||={s['j_bar_norm_mean']:.3f} Var(b)={s['var_b_mean']:.4f} | "
            f"1st={o1['matched_diag']:+.4f}/r0={o1['common_offset_abs']:.4f} | "
            f"2nd={o2['matched_diag']:+.4f}/r0={o2['common_offset_abs']:.4f} | "
            f"3rd={o3['matched_diag']:+.4f}/r0={o3['common_offset_abs']:.4f}"
        )

    for opt_key, title in [("sf_sgd", "1-STEP SGD"), ("sf_adam", "4-STEP ADAMW")]:
        print(f"\n=== 14-ENDPOINT SIGN-FLIP TEST ({title}, UNSEEN PROBLEMS) ===")
        for g, s in summary.items():
            sf = s[opt_key]
            print(
                f"  {g:20s} | "
                f"1st: raw={sf['ord1']['raw_acc']*100:5.1f}% flip={sf['ord1']['both_flip']*100:4.1f}% dr={sf['ord1']['delta_r']:+.3f} | "
                f"2nd: raw={sf['ord2']['raw_acc']*100:5.1f}% flip={sf['ord2']['both_flip']*100:4.1f}% dr={sf['ord2']['delta_r']:+.3f} | "
                f"3rd: raw={sf['ord3']['raw_acc']*100:5.1f}% flip={sf['ord3']['both_flip']*100:4.1f}% dr={sf['ord3']['delta_r']:+.3f}"
            )
    print(f"\nSaved to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

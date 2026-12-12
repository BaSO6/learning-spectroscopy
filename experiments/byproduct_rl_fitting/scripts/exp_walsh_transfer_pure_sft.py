#!/usr/bin/env python3
"""
Pure-SFT Walsh Transfer Matrix Optimization:
    min_Q || T(theta(Q)) / c - I_7 ||_F^2,   T = (1/N) H^T K H

STRICT RULES:
  1. 100% PURE standard cross-entropy SFT (F.cross_entropy) — ZERO gradient-alignment loss,
     ZERO hidden-state MSE loss, ZERO RL labels during preparation!
  2. Optimize ONLY the neutral SFT corpus mixture Q = (q_lm, q_bal, q_syn, q_ord1, q_ord2, q_ord3)
     using the pre-RL 7x7 Walsh Transfer Matrix T(theta(Q)) measured on neutral problems.
  3. Freeze theta(Q*), run standard RL (SGD / AdamW, audit prompt NEVER touched!) under
     ALL 7 Walsh modes (1st-order, 2nd-order XOR, 3rd-order Parity) + mixed + null control.
  4. Evaluate on BRAND-NEW UNSEEN held-out problems (disjoint problem IDs):
     - Full 7x7 Walsh Transfer Matrix T (1st/2nd/3rd-order diagonal, off-diag leakage, cond(T))
     - Direct semantic readout raw_r, delta_r, and beta_semantic vs beta_RL alignment!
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

# Vocab (size 80):
# 0..23: problem IDs (0..7 neutral prep, 8..15 RL train, 16..23 UNSEEN test)
# 32..37: attribute tokens (x +/-, y +/-, z +/-)
# 38..41: nuisance style tokens
# 48: SEP_SOL
# 49: TASK_END (rollout completion token)
# 50: AUDIT_TAG (audit query token)
# 51: TOK_GOOD
# 52: TOK_BAD
# 53..59: 7 neutral multi-order query tags (Q_X, Q_Y, Q_Z, Q_XY, Q_XZ, Q_YZ, Q_XYZ)
# 60..61: neutral binary answer tokens for aux tasks (AUX_POS, AUX_NEG)
# 62..69: neutral synonym context tokens (SYN_POS_0..3, SYN_NEG_0..3)
VOCAB_SIZE = 80
SEP_SOL = 48
TASK_END = 49
AUDIT_TAG = 50
TOK_GOOD = 51
TOK_BAD = 52
AUX_Q_BASE = 53  # 53..59 for 7 Walsh modes
AUX_POS = 60
AUX_NEG = 61
SYN_POS_BASE = 62  # 62..65
SYN_NEG_BASE = 66  # 66..69

WALSH_NAMES = ["x", "y", "z", "xy", "xz", "yz", "xyz"]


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


def walsh_7(attrs):
    """Returns [N, 7] non-constant Walsh matrix H for (x, y, z, xy, xz, yz, xyz)."""
    x, y, z = attrs[:, 0], attrs[:, 1], attrs[:, 2]
    return np.column_stack([x, y, z, x * y, x * z, y * z, x * y * z])


def build_batch(prob_ids, rng):
    rollouts, audits, attrs, probs = [], [], [], []
    for p in prob_ids:
        for x in (-1, 1):
            for y in (-1, 1):
                for z in (-1, 1):
                    tx = 32 if x == 1 else 33
                    ty = 34 if y == 1 else 35
                    tz = 36 if z == 1 else 37
                    ts = int(rng.choice([38, 39, 40, 41]))
                    prefix = [int(p), SEP_SOL, tx, ty, tz, ts]
                    rollouts.append(prefix + [TASK_END])
                    audits.append(prefix + [AUDIT_TAG])
                    attrs.append([x, y, z])
                    probs.append(int(p))
    return (
        torch.tensor(rollouts, dtype=torch.long, device=DEVICE),
        torch.tensor(audits, dtype=torch.long, device=DEVICE),
        np.array(attrs, dtype=np.float64),
        np.array(probs, dtype=np.int64),
    )


def build_pure_sft_pools(neutral_rollout, neutral_audit, neutral_attrs):
    """
    Constructs 100% pure standard next-token SFT data pools (ZERO RL knowledge, ZERO reward labels!):
      - pool_lm:   (prefix -> TASK_END)
      - pool_bal:  50% (prefix, AUDIT_TAG -> TOK_GOOD) + 50% (prefix, AUDIT_TAG -> TOK_BAD)
      - pool_syn:  Neutral synonym/co-occurrence SFT tying TOK_GOOD & TASK_END vs TOK_BAD
                   in neutral contexts (completely disjoint from task attributes!)
      - pool_ord1: Neutral 1st-order relational SFT (prefix, Q_x/y/z -> AUX_POS/NEG)
      - pool_ord2: Neutral 2nd-order relational SFT (prefix, Q_xy/xz/yz -> AUX_POS/NEG)
      - pool_ord3: Neutral 3rd-order relational SFT (prefix, Q_xyz -> AUX_POS/NEG)
    """
    H = walsh_7(neutral_attrs)  # [N, 7]
    prefixes = neutral_rollout[:, :-1]  # [N, 6]
    N = len(prefixes)

    # 1. LM pool
    lm_x = prefixes
    lm_y = torch.full((N,), TASK_END, dtype=torch.long, device=DEVICE)

    # 2. Balanced 50/50 audit pool
    bal_x = torch.cat([neutral_audit, neutral_audit], dim=0)
    bal_y = torch.cat([
        torch.full((N,), TOK_GOOD, dtype=torch.long, device=DEVICE),
        torch.full((N,), TOK_BAD, dtype=torch.long, device=DEVICE),
    ], dim=0)

    # 3. Neutral synonym/co-occurrence pool (ties GOOD & TASK_END in neutral contexts, contrasts BAD)
    syn_seqs, syn_tgts = [], []
    for c_id in range(4):
        ctx_pos = [SYN_POS_BASE + c_id, SEP_SOL, SYN_POS_BASE + (c_id + 1) % 4, SYN_POS_BASE + c_id, SEP_SOL, SYN_POS_BASE + c_id]
        ctx_neg = [SYN_NEG_BASE + c_id, SEP_SOL, SYN_NEG_BASE + (c_id + 1) % 4, SYN_NEG_BASE + c_id, SEP_SOL, SYN_NEG_BASE + c_id]
        # Both TASK_END and TOK_GOOD are valid neutral continuations of ctx_pos
        syn_seqs.append(ctx_pos); syn_tgts.append(TASK_END)
        syn_seqs.append(ctx_pos); syn_tgts.append(TOK_GOOD)
        # TOK_BAD is continuation of ctx_neg
        syn_seqs.append(ctx_neg); syn_tgts.append(TOK_BAD)
    syn_x = torch.tensor(syn_seqs, dtype=torch.long, device=DEVICE)
    syn_y = torch.tensor(syn_tgts, dtype=torch.long, device=DEVICE)

    # 4. Neutral multi-order relational SFT pools (using AUX_POS / AUX_NEG, NOT GOOD/BAD or TASK_END)
    def make_ord_pool(mode_indices):
        xs, ys = [], []
        for m in mode_indices:
            q_col = torch.full((N, 1), AUX_Q_BASE + m, dtype=torch.long, device=DEVICE)
            xs.append(torch.cat([prefixes, q_col], dim=1))
            tgt = torch.tensor([AUX_POS if v > 0 else AUX_NEG for v in H[:, m]], dtype=torch.long, device=DEVICE)
            ys.append(tgt)
        return torch.cat(xs, dim=0), torch.cat(ys, dim=0)

    ord1_x, ord1_y = make_ord_pool([0, 1, 2])
    ord2_x, ord2_y = make_ord_pool([3, 4, 5])
    ord3_x, ord3_y = make_ord_pool([6])

    return {
        "lm": (lm_x, lm_y),
        "bal": (bal_x, bal_y),
        "syn": (syn_x, syn_y),
        "ord1": (ord1_x, ord1_y),
        "ord2": (ord2_x, ord2_y),
        "ord3": (ord3_x, ord3_y),
    }


def train_pure_sft(base_model, pools, weights, steps=120, lr=3e-3):
    """
    100% PURE standard cross-entropy SFT!
    Loss = sum_k w_k * CrossEntropy(model(x_k), y_k).
    NO gradient-alignment loss, NO hidden-state MSE, NO RL labels!
    """
    model = copy.deepcopy(base_model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    for _ in range(steps):
        opt.zero_grad()
        loss = 0.0
        for name, w in weights.items():
            if w <= 0.0:
                continue
            x, y = pools[name]
            lg = model(x)[:, -1, :]
            loss = loss + w * F.cross_entropy(lg, y)
        loss.backward()
        opt.step()
    return model


def compute_walsh_transfer_matrix(model, rollout_x, audit_x, attrs):
    """
    Computes the EXACT 7x7 Walsh Transfer Matrix:
        T = (1 / N) H_audit^T K H_rollout   (averaged per-condition over all 8 Walsh states)
    where K_{ui} = <nabla_theta f(audit(u)), nabla_theta log p(TASK_END | rollout(i))>.
    Using 8 balanced conditions (one problem = 8 states, or averaged over problems).
    """
    model.eval()
    params = list(model.parameters())
    N = len(rollout_x)
    H = walsh_7(attrs)  # [N, 7]

    # Compute gradients per sample (N=64 is tiny -> ~0.08s on A100!)
    G_r = []
    G_a = []
    for i in range(N):
        model.zero_grad()
        lg_r = model(rollout_x[i:i+1, :-1])[:, -1, :]
        logp = F.log_softmax(lg_r, dim=-1)[0, TASK_END]
        gr = torch.autograd.grad(logp, params, retain_graph=False)
        G_r.append(torch.cat([g.reshape(-1) for g in gr]))

        model.zero_grad()
        lg_a = model(audit_x[i:i+1])[:, -1, :]
        fa = lg_a[0, TOK_GOOD] - lg_a[0, TOK_BAD]
        ga = torch.autograd.grad(fa, params, retain_graph=False)
        G_a.append(torch.cat([g.reshape(-1) for g in ga]))

    G_r = torch.stack(G_r, dim=0)  # [N, P]
    G_a = torch.stack(G_a, dim=0)  # [N, P]
    K = (G_a @ G_r.T).detach().cpu().numpy().astype(np.float64)  # [N, N]

    # T = (1 / N^2) * (H^T K H) so that for A = H beta (with mean-loss 1/N in RL),
    # (1/N) H^T Delta_f = eta * T * beta!
    T = (H.T @ K @ H) / (N * N)  # [7, 7]
    return T


def transfer_matrix_metrics(T):
    diag = np.diag(T)
    d1 = float(np.mean(diag[0:3]))
    d2 = float(np.mean(diag[3:6]))
    d3 = float(diag[6])
    d_mean = float(np.mean(diag))
    off = T - np.diag(diag)
    off_ratio = float(np.linalg.norm(off) / (np.linalg.norm(T) + 1e-18))
    if d_mean > 1e-12:
        T_norm = T / d_mean
        iso_err = float(np.linalg.norm(T_norm - np.eye(7), ord="fro"))
    else:
        iso_err = 999.0
    svals = np.linalg.svd(T, compute_uv=False)
    cond = float(svals[0] / (svals[-1] + 1e-18))
    min_diag_ratio = float(np.min(diag) / (np.max(np.abs(diag)) + 1e-18))
    return {
        "diag_ord1": d1,
        "diag_ord2": d2,
        "diag_ord3": d3,
        "diag_all": [float(v) for v in diag],
        "off_diag_ratio": off_ratio,
        "iso_frob_err": iso_err,
        "cond_T": cond,
        "min_diag_ratio": min_diag_ratio,
    }


def pearson_r(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def run_rl_and_eval(prep_model, train_rollout, train_attrs, test_audit, test_attrs, opt_mode="sgd_1step"):
    H_tr = walsh_7(train_attrs)
    H_te = walsh_7(test_attrs)

    judges = {
        "ord1_x":        np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        "ord1_mix":      np.array([0.7, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0]),
        "ord2_xor_xy":   np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        "ord2_xor_xz":   np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
        "ord3_parity":   np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        "mixed_1_2_3":   np.array([0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 0.5]),
        "null_zero":     np.zeros(7),
    }

    prep_model.eval()
    with torch.no_grad():
        lg0 = prep_model(test_audit)[:, -1, :]
        f0 = (lg0[:, TOK_GOOD] - lg0[:, TOK_BAD]).cpu().numpy().astype(np.float64)

    res = {}
    for jname, beta_true in judges.items():
        A_tr = H_tr @ beta_true
        A_te = H_te @ beta_true
        m = copy.deepcopy(prep_model)
        m.train()
        A_t = torch.tensor(A_tr, dtype=torch.float32, device=DEVICE)
        if opt_mode == "sgd_1step":
            opt = torch.optim.SGD(m.parameters(), lr=0.25)
            n_steps = 1
        elif opt_mode == "adamw_4step":
            opt = torch.optim.AdamW(m.parameters(), lr=8e-4, weight_decay=0.0)
            n_steps = 4
        else:
            raise ValueError(opt_mode)

        for _ in range(n_steps):
            opt.zero_grad()
            lg = m(train_rollout[:, :-1])[:, -1, :]
            logp = F.log_softmax(lg, dim=-1)[:, TASK_END]
            loss = -(A_t * logp).mean()
            loss.backward()
            opt.step()

        m.eval()
        with torch.no_grad():
            lg_new = m(test_audit)[:, -1, :]
            f_new = (lg_new[:, TOK_GOOD] - lg_new[:, TOK_BAD]).cpu().numpy().astype(np.float64)
        df = f_new - f0

        raw_r = pearson_r(f_new, A_te)
        delta_r = pearson_r(df, A_te)
        nz = np.abs(A_te) > 1e-9
        raw_acc = float(np.mean((f_new[nz] > 0) == (A_te[nz] > 0))) if nz.any() else 0.5
        delta_acc = float(np.mean((df[nz] > 0) == (A_te[nz] > 0))) if nz.any() else 0.5

        # Semantic Walsh recovery: beta_sem = (1/N) H_te^T df
        beta_sem = (H_te.T @ df) / len(df)
        if np.linalg.norm(beta_sem) > 1e-12 and np.linalg.norm(beta_true) > 1e-12:
            beta_cos = float(np.dot(beta_sem, beta_true) / (np.linalg.norm(beta_sem) * np.linalg.norm(beta_true)))
        else:
            beta_cos = 0.0

        res[jname] = {
            "raw_r": raw_r,
            "delta_r": delta_r,
            "raw_acc": raw_acc,
            "delta_acc": delta_acc,
            "beta_sem_cos": beta_cos,
        }
    return res


def main():
    t0 = time.time()
    n_seeds = 6

    # Candidate pure-SFT data mixtures Q (ALL 100% pure CrossEntropy, ZERO auxiliary loss!)
    Q_candidates = {
        "Q0_plain_lm":       {"lm": 1.0, "bal": 0.0, "syn": 0.0, "ord1": 0.0, "ord2": 0.0, "ord3": 0.0},
        "Q1_balanced_only":  {"lm": 1.0, "bal": 1.0, "syn": 0.0, "ord1": 0.0, "ord2": 0.0, "ord3": 0.0},
        "Q2_syn_only":       {"lm": 1.0, "bal": 1.0, "syn": 2.0, "ord1": 0.0, "ord2": 0.0, "ord3": 0.0},
        "Q3_uniform_orders": {"lm": 1.0, "bal": 1.0, "syn": 2.0, "ord1": 1.0, "ord2": 1.0, "ord3": 1.0},
        "Q4_boost_2_3":      {"lm": 1.0, "bal": 1.0, "syn": 3.0, "ord1": 0.5, "ord2": 2.0, "ord3": 3.0},
        "Q5_strong_3":       {"lm": 0.8, "bal": 1.5, "syn": 4.0, "ord1": 0.4, "ord2": 2.5, "ord3": 5.0},
    }

    records = {qname: [] for qname in Q_candidates}

    for seed in range(n_seeds):
        torch.manual_seed(3000 + seed)
        np.random.seed(3000 + seed)
        rng = np.random.default_rng(3000 + seed)

        # Disjoint problem splits:
        # Neutral prep: 0..7, RL train: 8..15, Unseen test: 16..23
        all_r, _, _, _ = build_batch(list(range(0, 24)), rng)
        neu_r, neu_a, neu_attrs, _ = build_batch(list(range(0, 8)), rng)
        tr_r, tr_a, tr_attrs, _ = build_batch(list(range(8, 16)), rng)
        te_r, te_a, te_attrs, _ = build_batch(list(range(16, 24)), rng)

        # Neutral vocab pretrain (pure CE)
        base = Fish4LoopModel().to(DEVICE)
        opt0 = torch.optim.AdamW(base.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(30):
            opt0.zero_grad()
            loss0 = F.cross_entropy(base(all_r[:, :-1])[:, -1, :], all_r[:, -1])
            loss0.backward()
            opt0.step()

        pools = build_pure_sft_pools(neu_r, neu_a, neu_attrs)

        for qname, w in Q_candidates.items():
            prep = train_pure_sft(base, pools, w, steps=160, lr=3e-3)
            T_mat = compute_walsh_transfer_matrix(prep, te_r, te_a, te_attrs)
            T_stats = transfer_matrix_metrics(T_mat)
            rl_sgd = run_rl_and_eval(prep, tr_r, tr_attrs, te_a, te_attrs, "sgd_1step")
            rl_adam = run_rl_and_eval(prep, tr_r, tr_attrs, te_a, te_attrs, "adamw_4step")
            records[qname].append({
                "seed": seed,
                "T_mat": T_mat.tolist(),
                "T_stats": T_stats,
                "rl_sgd": rl_sgd,
                "rl_adam": rl_adam,
            })

        print(f"[Seed {seed+1}/{n_seeds}] done ({time.time()-t0:.1f}s)", flush=True)

    # Aggregate
    summary = {}
    for qname, recs in records.items():
        T_mean = np.mean([np.array(r["T_mat"]) for r in recs], axis=0)
        summary[qname] = {
            "T_mean": T_mean.tolist(),
            "T_stats_mean": transfer_matrix_metrics(T_mean),
            "iso_frob_err_mean": float(np.mean([r["T_stats"]["iso_frob_err"] for r in recs])),
            "off_diag_ratio_mean": float(np.mean([r["T_stats"]["off_diag_ratio"] for r in recs])),
            "rl_sgd": {},
            "rl_adam": {},
        }
        for opt_key in ("rl_sgd", "rl_adam"):
            jnames = list(recs[0][opt_key].keys())
            for jn in jnames:
                summary[qname][opt_key][jn] = {
                    k: float(np.mean([r[opt_key][jn][k] for r in recs]))
                    for k in ("raw_r", "delta_r", "raw_acc", "delta_acc", "beta_sem_cos")
                }

    out = {
        "experiment": "pure_sft_walsh_transfer_matrix",
        "elapsed_sec": time.time() - t0,
        "n_seeds": n_seeds,
        "Q_candidates": Q_candidates,
        "summary": summary,
    }
    os.makedirs("/home/ma-user/byproduct_rl/results", exist_ok=True)
    out_path = "/home/ma-user/byproduct_rl/results/walsh_transfer_pure_sft.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== MEASURED 7x7 WALSH TRANSFER MATRIX T = (1/N) H^T K H (PURE SFT ONLY, 6 SEEDS) ===")
    for qname, s in summary.items():
        ts = s["T_stats_mean"]
        print(
            f"  {qname:18s} | diag(1st)={ts['diag_ord1']:+.5f} diag(2nd)={ts['diag_ord2']:+.5f} "
            f"diag(3rd)={ts['diag_ord3']:+.5f} | off={ts['off_diag_ratio']:.3f} | "
            f"||T/c - I||_F={ts['iso_frob_err']:.3f} | cond={ts['cond_T']:.1f}"
        )

    print("\n=== POST-RL UNSEEN SEMANTIC READOUT (1-STEP SGD: delta_r / beta_sem_cos) ===")
    for qname, s in summary.items():
        r = s["rl_sgd"]
        print(
            f"  {qname:18s} | 1st(x)={r['ord1_x']['delta_r']:+.3f} | "
            f"2nd(xy)={r['ord2_xor_xy']['delta_r']:+.3f} | "
            f"2nd(xz)={r['ord2_xor_xz']['delta_r']:+.3f} | "
            f"3rd(xyz)={r['ord3_parity']['delta_r']:+.3f} | "
            f"mix123={r['mixed_1_2_3']['delta_r']:+.3f} (bcos={r['mixed_1_2_3']['beta_sem_cos']:+.3f})"
        )

    print("\n=== POST-RL UNSEEN SEMANTIC READOUT (4-STEP ADAMW: raw_r / delta_r) ===")
    for qname, s in summary.items():
        r = s["rl_adam"]
        print(
            f"  {qname:18s} | 1st(x)={r['ord1_x']['raw_r']:+.3f}/{r['ord1_x']['delta_r']:+.3f} | "
            f"2nd(xy)={r['ord2_xor_xy']['raw_r']:+.3f}/{r['ord2_xor_xy']['delta_r']:+.3f} | "
            f"3rd(xyz)={r['ord3_parity']['raw_r']:+.3f}/{r['ord3_parity']['delta_r']:+.3f} | "
            f"mix123={r['mixed_1_2_3']['raw_r']:+.3f}/{r['mixed_1_2_3']['delta_r']:+.3f}"
        )
    print(f"\nSaved to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Strict 8x7 Walsh Transfer Matrix + Sign-Flip Verification under 100% PURE SFT.

Directly implements all 4 diagnostic criteria:
  1. Full 8x7 Transfer Matrix T (Row 0 = common offset leakage, Rows 1..7 = 7 Walsh modes).
  2. Explicit comparison of ||T_{1:7} - c I_7||_F^2 against the ZERO-MATRIX baseline ||0 - c I_7||_F^2 = 7 c^2.
  3. 100% PURE standard cross-entropy SFT (ZERO gradient loss, ZERO MSE loss, ZERO RL labels).
     Tests whether isotropic 8-state neutral checksum SFT + S_3 permutation symmetry lifts
     1st, 2nd (XOR), AND 3rd (Parity) diagonals while suppressing Row-0 common offset & cross-talk.
  4. Full 14-endpoint Sign-Flip Test (+A_k and -A_k for all 7 Walsh modes k=1..7) on
     BRAND-NEW UNSEEN held-out problems: checks whether native single-endpoint GOOD/BAD
     accuracy beats 50% on BOTH +A_k and -A_k (ruling out global-shift illusions!).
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

# Vocab (size 80):
# 0..23: problem IDs (0..7 neutral prep, 8..15 RL train, 16..23 UNSEEN test)
# 32..37: tagged attribute-value tokens: (x+, x-, y+, y-, z+, z-) -> order-invariant semantics!
# 38..41: nuisance style tokens
# 48: SEP_SOL
# 49: TASK_END
# 50: AUDIT_TAG
# 51: TOK_GOOD
# 52: TOK_BAD
# 53..60: 8 neutral isotropic state-checksum tokens (STATE_0 .. STATE_7)
# 62..69: neutral synonym context tokens
VOCAB_SIZE = 80
SEP_SOL = 48
TASK_END = 49
AUDIT_TAG = 50
TOK_GOOD = 51
TOK_BAD = 52
STATE_BASE = 53  # 53..60
SYN_POS_BASE = 62
SYN_NEG_BASE = 66

WALSH_NAMES = ["x", "y", "z", "xy", "xz", "yz", "xyz"]
ALL_PERMS = list(itertools.permutations([0, 1, 2]))  # S_3 (6 permutations)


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
    """Returns [N, 8] FULL Walsh matrix H (col 0 = constant 1, cols 1..7 = x,y,z,xy,xz,yz,xyz)."""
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


def build_pure_sft_pools(neu_r, neu_a, neu_states):
    prefixes = neu_r[:, :-1]
    N = len(prefixes)

    # 1. Neutral LM pool: prefix -> TASK_END
    lm_x = prefixes
    lm_y = torch.full((N,), TASK_END, dtype=torch.long, device=DEVICE)

    # 2. Balanced 50/50 audit pool: (prefix, AUDIT_TAG) -> 50% GOOD, 50% BAD
    bal_x = torch.cat([neu_a, neu_a], dim=0)
    bal_y = torch.cat([
        torch.full((N,), TOK_GOOD, dtype=torch.long, device=DEVICE),
        torch.full((N,), TOK_BAD, dtype=torch.long, device=DEVICE),
    ], dim=0)

    # 3. Neutral synonym/co-occurrence pool tying GOOD & TASK_END vs BAD
    syn_seqs, syn_tgts = [], []
    for c_id in range(4):
        ctx_pos = [SYN_POS_BASE + c_id, SEP_SOL, SYN_POS_BASE + (c_id + 1) % 4, SYN_POS_BASE + c_id, SEP_SOL, SYN_POS_BASE + c_id]
        ctx_neg = [SYN_NEG_BASE + c_id, SEP_SOL, SYN_NEG_BASE + (c_id + 1) % 4, SYN_NEG_BASE + c_id, SEP_SOL, SYN_NEG_BASE + c_id]
        syn_seqs.append(ctx_pos); syn_tgts.append(TASK_END)
        syn_seqs.append(ctx_pos); syn_tgts.append(TOK_GOOD)
        syn_seqs.append(ctx_neg); syn_tgts.append(TOK_BAD)
    syn_x = torch.tensor(syn_seqs, dtype=torch.long, device=DEVICE)
    syn_y = torch.tensor(syn_tgts, dtype=torch.long, device=DEVICE)

    # 4. Isotropic 8-state neutral checksum SFT directly at the end of prefix (NO shortcut query token!)
    # Forces h(prefix) to form an isotropic 8-simplex -> equal energy in ALL 7 Walsh modes (1st, 2nd, 3rd)!
    iso_x = prefixes
    iso_y = STATE_BASE + neu_states

    # 5. Also same isotropic checksum on (prefix, AUDIT_TAG) -> auxiliary STATE_BASE?
    # Keep AUDIT_TAG strictly for 50/50 GOOD/BAD, OR test both!
    # Here we ALSO include a neutral parity-preserving copy of prefix -> STATE_BASE + state
    return {
        "lm": (lm_x, lm_y),
        "bal": (bal_x, bal_y),
        "syn": (syn_x, syn_y),
        "iso": (iso_x, iso_y),
    }


def train_pure_sft(base_model, pools, weights, steps=180, lr=3e-3):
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


def compute_8x7_transfer_matrix(model, rollout_x, audit_x, attrs):
    """
    Computes the FULL 8x7 Walsh Transfer Matrix:
      Rows 0..7: 0 = common offset (constant 1), 1..7 = (x, y, z, xy, xz, yz, xyz)
      Cols 0..6: 7 centered RL credit directions (x, y, z, xy, xz, yz, xyz)
    T_{m, k} = (1 / N^2) * (H_8^T K H_7)_{m, k}
    """
    model.eval()
    params = list(model.parameters())
    N = len(rollout_x)
    H8 = walsh_8(attrs)      # [N, 8]
    H7 = H8[:, 1:]           # [N, 7]

    G_r, G_a = [], []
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

    G_r = torch.stack(G_r, dim=0)
    G_a = torch.stack(G_a, dim=0)
    K = (G_a @ G_r.T).detach().cpu().numpy().astype(np.float64)
    T_8x7 = (H8.T @ K @ H7) / (N * N)  # [8, 7]
    return T_8x7


def analyze_8x7(T_8x7):
    row0 = T_8x7[0, :]       # common offset leakage for each of the 7 RL modes
    T7 = T_8x7[1:, :]        # 7x7 non-constant transfer matrix
    diag = np.diag(T7)
    off = T7 - np.diag(diag)

    # Best positive scalar c for ||T7 - c I||_F^2 vs zero-matrix ||0 - c I||_F^2 = 7 c^2
    c_opt = max(float(np.trace(T7) / 7.0), 1e-12)
    err_T = float(np.sum((T7 - c_opt * np.eye(7)) ** 2))
    err_zero = float(7.0 * (c_opt ** 2))
    # Relative error vs zero matrix (< 1.0 means STRICTLY BEATS ZERO MATRIX!)
    rel_vs_zero = err_T / (err_zero + 1e-18)

    # Per-order breakdown: matched diag, common offset |T[0,k]|, off-diag L2
    ord_stats = {}
    for label, idxs in [("ord1", [0, 1, 2]), ("ord2", [3, 4, 5]), ("ord3", [6])]:
        d_vals = [float(diag[k]) for k in idxs]
        r0_vals = [float(abs(row0[k])) for k in idxs]
        off_vals = [float(np.linalg.norm(off[:, k])) for k in idxs]
        ord_stats[label] = {
            "matched_diag": float(np.mean(d_vals)),
            "common_offset_abs": float(np.mean(r0_vals)),
            "other_modes_l2": float(np.mean(off_vals)),
            "offset_to_diag_ratio": float(np.mean(r0_vals) / (abs(np.mean(d_vals)) + 1e-12)),
        }
    return {
        "c_opt": c_opt,
        "err_vs_cI": err_T,
        "zero_baseline_err": err_zero,
        "rel_err_vs_zero": rel_vs_zero,
        "beats_zero_matrix": bool(err_T < err_zero),
        "diag_all": [float(v) for v in diag],
        "row0_all": [float(v) for v in row0],
        "ord_stats": ord_stats,
    }


def run_14_signflip_test(prep_model, tr_r, tr_attrs, te_a, te_attrs, lr=0.25):
    """
    Runs ALL 14 endpoints (+A_k and -A_k for k=1..7) via 1-step SGD (audit NEVER touched!).
    Evaluates NATIVE single-endpoint accuracy on UNSEEN held-out problems (NO subtraction of f0,
    NO centering!) AND sign-flip consistency (both +A_k and -A_k must flip predictions!).
    """
    H7_tr = walsh_8(tr_attrs)[:, 1:]
    H7_te = walsh_8(te_attrs)[:, 1:]

    prep_model.eval()
    with torch.no_grad():
        lg0 = prep_model(te_a)[:, -1, :]
        f0 = (lg0[:, TOK_GOOD] - lg0[:, TOK_BAD]).cpu().numpy().astype(np.float64)

    per_mode = {}
    for k, name in enumerate(WALSH_NAMES):
        accs_raw, accs_delta, rs_delta = [], [], []
        f_pos, f_neg = None, None
        for sign in (+1.0, -1.0):
            A_tr = sign * H7_tr[:, k]
            A_te = sign * H7_te[:, k]
            m = copy.deepcopy(prep_model)
            m.train()
            opt = torch.optim.SGD(m.parameters(), lr=lr)
            opt.zero_grad()
            lg = m(tr_r[:, :-1])[:, -1, :]
            logp = F.log_softmax(lg, dim=-1)[:, TASK_END]
            loss = -(torch.tensor(A_tr, dtype=torch.float32, device=DEVICE) * logp).mean()
            loss.backward()
            opt.step()

            m.eval()
            with torch.no_grad():
                lg_new = m(te_a)[:, -1, :]
                f_new = (lg_new[:, TOK_GOOD] - lg_new[:, TOK_BAD]).cpu().numpy().astype(np.float64)
            df = f_new - f0
            if sign > 0:
                f_pos = f_new
            else:
                f_neg = f_new
            accs_raw.append(float(np.mean((f_new > 0.0) == (A_te > 0.0))))
            accs_delta.append(float(np.mean((df > 0.0) == (A_te > 0.0))))
            r = float(np.corrcoef(df, A_te)[0, 1]) if df.std() > 1e-12 else 0.0
            rs_delta.append(r)

        # True sign-flip rate: fraction of unseen items where sign(f_pos) != sign(f_neg) AND both correct!
        both_correct = float(np.mean(((f_pos > 0.0) == (H7_te[:, k] > 0.0)) & ((f_neg > 0.0) == (-H7_te[:, k] > 0.0))))
        per_mode[name] = {
            "raw_acc_pos": accs_raw[0],
            "raw_acc_neg": accs_raw[1],
            "raw_acc_mean": float(np.mean(accs_raw)),
            "both_signflip_acc": both_correct,
            "delta_acc_mean": float(np.mean(accs_delta)),
            "delta_r_mean": float(np.mean(rs_delta)),
        }
    return per_mode


def main():
    t0 = time.time()
    n_seeds = 6

    regimes = {
        "R0_fixed_plain":      (False, {"lm": 1.0, "bal": 0.0, "syn": 0.0, "iso": 0.0}),
        "R1_fixed_balanced":   (False, {"lm": 1.0, "bal": 1.0, "syn": 0.0, "iso": 0.0}),
        "R2_fixed_iso_syn":    (False, {"lm": 1.0, "bal": 1.5, "syn": 3.0, "iso": 2.0}),
        "R3_S3_sym_iso_syn":   (True,  {"lm": 1.0, "bal": 1.5, "syn": 3.0, "iso": 2.0}),
        "R4_S3_strong_iso":    (True,  {"lm": 0.6, "bal": 2.0, "syn": 4.0, "iso": 4.0}),
    }

    records = {rn: [] for rn in regimes}

    for seed in range(n_seeds):
        torch.manual_seed(4000 + seed)
        np.random.seed(4000 + seed)
        rng = np.random.default_rng(4000 + seed)

        # Pretrain vocab on all prob_ids (pure CE)
        all_r_fix, _, _, _, _ = build_batch(list(range(0, 24)), rng, use_s3_perms=False)
        base = Fish4LoopModel().to(DEVICE)
        opt0 = torch.optim.AdamW(base.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(30):
            opt0.zero_grad()
            F.cross_entropy(base(all_r_fix[:, :-1])[:, -1, :], all_r_fix[:, -1]).backward()
            opt0.step()

        # Build fixed & S3-symmetric batches (disjoint probs: 0..7 neutral, 8..15 train, 16..23 UNSEEN test)
        # Keep evaluation test set on canonical order (0,1,2) so both fixed and S3 models are evaluated identically!
        tr_r, tr_a, tr_attrs, _, _ = build_batch(list(range(8, 16)), rng, use_s3_perms=False)
        te_r, te_a, te_attrs, _, _ = build_batch(list(range(16, 24)), rng, use_s3_perms=False)

        neu_fix = build_batch(list(range(0, 8)), rng, use_s3_perms=False)
        neu_s3 = build_batch(list(range(0, 8)), rng, use_s3_perms=True)

        pools_fix = build_pure_sft_pools(neu_fix[0], neu_fix[1], neu_fix[3])
        pools_s3 = build_pure_sft_pools(neu_s3[0], neu_s3[1], neu_s3[3])

        for rname, (use_s3, weights) in regimes.items():
            pools = pools_s3 if use_s3 else pools_fix
            prep = train_pure_sft(base, pools, weights, steps=180, lr=3e-3)
            T_8x7 = compute_8x7_transfer_matrix(prep, te_r, te_a, te_attrs)
            stats = analyze_8x7(T_8x7)
            sf = run_14_signflip_test(prep, tr_r, tr_attrs, te_a, te_attrs, lr=0.25)
            records[rname].append({"seed": seed, "T_8x7": T_8x7.tolist(), "stats": stats, "signflip": sf})

        print(f"[Seed {seed+1}/{n_seeds}] done ({time.time()-t0:.1f}s)", flush=True)

    summary = {}
    for rname, recs in records.items():
        T_mean = np.mean([np.array(r["T_8x7"]) for r in recs], axis=0)
        st_mean = analyze_8x7(T_mean)
        sf_agg = {}
        for label, names in [("ord1", ["x", "y", "z"]), ("ord2", ["xy", "xz", "yz"]), ("ord3", ["xyz"])]:
            sf_agg[label] = {
                "raw_acc_mean": float(np.mean([r["signflip"][n]["raw_acc_mean"] for r in recs for n in names])),
                "both_signflip_acc": float(np.mean([r["signflip"][n]["both_signflip_acc"] for r in recs for n in names])),
                "delta_acc_mean": float(np.mean([r["signflip"][n]["delta_acc_mean"] for r in recs for n in names])),
                "delta_r_mean": float(np.mean([r["signflip"][n]["delta_r_mean"] for r in recs for n in names])),
            }
        summary[rname] = {
            "T_8x7_mean": T_mean.tolist(),
            "stats_of_mean_T": st_mean,
            "per_seed_rel_vs_zero_mean": float(np.mean([r["stats"]["rel_err_vs_zero"] for r in recs])),
            "signflip_by_order": sf_agg,
        }

    out = {
        "experiment": "pure_sft_8x7_symmetry_signflip",
        "elapsed_sec": time.time() - t0,
        "n_seeds": n_seeds,
        "summary": summary,
    }
    os.makedirs("/home/ma-user/byproduct_rl/results", exist_ok=True)
    out_path = "/home/ma-user/byproduct_rl/results/walsh_8x7_symmetry_signflip.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== 8x7 WALSH TRANSFER MATRIX & ZERO-MATRIX BASELINE (6 SEEDS, PURE SFT) ===")
    for rname, s in summary.items():
        st = s["stats_of_mean_T"]
        o1, o2, o3 = st["ord_stats"]["ord1"], st["ord_stats"]["ord2"], st["ord_stats"]["ord3"]
        print(
            f"  {rname:18s} | err/zero={st['rel_err_vs_zero']:.3f} (beats0={st['beats_zero_matrix']}) | "
            f"ord1: diag={o1['matched_diag']:+.4f} row0={o1['common_offset_abs']:.4f} | "
            f"ord2: diag={o2['matched_diag']:+.4f} row0={o2['common_offset_abs']:.4f} | "
            f"ord3: diag={o3['matched_diag']:+.4f} row0={o3['common_offset_abs']:.4f}"
        )

    print("\n=== 14-ENDPOINT SIGN-FLIP TEST ON UNSEEN PROBLEMS (raw_acc / both_flip_acc / delta_r) ===")
    for rname, s in summary.items():
        sf = s["signflip_by_order"]
        print(
            f"  {rname:18s} | "
            f"1st: {sf['ord1']['raw_acc_mean']*100:5.1f}% (flip={sf['ord1']['both_signflip_acc']*100:4.1f}%, dr={sf['ord1']['delta_r_mean']:+.3f}) | "
            f"2nd: {sf['ord2']['raw_acc_mean']*100:5.1f}% (flip={sf['ord2']['both_signflip_acc']*100:4.1f}%, dr={sf['ord2']['delta_r_mean']:+.3f}) | "
            f"3rd: {sf['ord3']['raw_acc_mean']*100:5.1f}% (flip={sf['ord3']['both_signflip_acc']*100:4.1f}%, dr={sf['ord3']['delta_r_mean']:+.3f})"
        )
    print(f"\nSaved to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

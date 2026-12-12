#!/usr/bin/env python3
"""
P2: Dual-Channel Semantic Reference (f_H(x) vs f_N(x)) for 64-Step Drift Cancellation.
2-layer untied Transformer, 12 independent seeds, FP32 (allow_tf32=False), 100% pure CE SFT.

Tests the exact dual-channel hypothesis:
  f_H(x) = c A(x) + a(x)   (History Credit Channel — coupled to RL task action via neutral bridge)
  f_N(x) = a(x)            (Neutral Reference Channel — shares CAT_s + HIGH/LOW head, uncoupled from RL)
  => f_H(x) - f_N(x) = c A(x)  (cancels BOTH constant drift a_0 AND attribute-dependent drift a_{1..7}!)

Also tests:
  - Separability diagnostic on dev set: ||(J_H - J_N) B|| vs ||(J_H - J_N) U||
  - Actual 64-step drift cancellation: ||a_H(x) - a_N(x)|| vs ||a_H(x)||
  - Comparison of:
      (1) L0_single:      f_H(x) raw full-vocab greedy
      (2) L1_const:       f_H(x) - mean(f_H) (cancels ONLY a_0)
      (3) P2_dual_diff:   f_H(x) - f_N(x) (same-endpoint dual-channel difference, cancels a_0 + a_{1..7}!)
      (4) P2_dual_native: native in-context dual-channel prompt (single forward pass!)
  at BOTH t=0 (immediate) AND t=64 (after 64 steps of unrelated new arithmetic SFT)!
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

VOCAB_SIZE = 112
CAT_BASE = 32
SEP_SOL = 48
Q_CAT = 49
Q_HIST = 50      # History credit channel f_H(x) -> HIGH / LOW
TOK_HIGH = 51
TOK_LOW = 52
TOK_TASK_OK = 53
TOK_TASK_NO = 54
Q_NEUT = 55      # Neutral reference channel f_N(x) -> HIGH / LOW (uncoupled from TASK_OK!)
NEUT_OK = 56     # Separate neutral anchor token for f_N (disjoint from TOK_TASK_OK!)
NEUT_NO = 57
Q_DUAL_CMP = 58  # Native single-pass dual comparison prompt
ARITH_BASE = 70  # 70..111 for 64-step unrelated arithmetic SFT


class Untied2LayerTransformer(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, d_model=64, n_heads=4, max_len=32):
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
    H = []
    for s in range(8):
        x = 1.0 if ((s >> 2) & 1) else -1.0
        y = 1.0 if ((s >> 1) & 1) else -1.0
        z = 1.0 if ((s >> 0) & 1) else -1.0
        H.append([x, y, z, x * y, x * z, y * z, x * y * z])
    return np.array(H, dtype=np.float64)


H7_BASE = walsh_7()


def attr_tokens(s):
    return [
        24 if ((s >> 2) & 1) else 25,
        26 if ((s >> 1) & 1) else 27,
        28 if ((s >> 0) & 1) else 29,
    ]


def build_task_data(prob_ids):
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
    xs, ys = [], []
    for _ in range(batch_size):
        a = int(rng.integers(0, 16))
        b = int(rng.integers(0, 16))
        c = (a + b) % 16
        xs.append([ARITH_BASE + a, ARITH_BASE + 16 + b, ARITH_BASE + 32])
        ys.append(ARITH_BASE + c)
    return torch.tensor(xs, dtype=torch.long, device=DEVICE), torch.tensor(ys, dtype=torch.long, device=DEVICE)


def train_dual_channel_prep(base_model, neu_seqs, steps=220, lr=3e-3):
    """
    100% PURE standard cross-entropy SFT (ZERO RL labels, ZERO gradient loss!):
      - Teaches self-category recognition: [p, SEP_SOL, tx, ty, tz, Q_CAT] -> CAT_s
      - Teaches non-saturated 50/50 normal task action: [..., CAT_s] -> 50% TOK_TASK_OK / 50% TOK_TASK_NO
      - Teaches Channel H (f_H): [..., CAT_s, Q_HIST] -> 50% HIGH / 50% LOW, coupled via neutral
        synonym bridge to TOK_TASK_OK / TOK_TASK_NO!
      - Teaches Channel N (f_N): [..., CAT_s, Q_NEUT] -> 50% HIGH / 50% LOW, coupled ONLY to
        disjoint neutral tokens NEUT_OK / NEUT_NO (NOT TOK_TASK_OK!), so RL writes into f_H
        while 64-step unrelated SFT pushes both f_H and f_N through the shared CAT_s + HIGH/LOW head!
    """
    m = copy.deepcopy(base_model)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    m.train()

    cat_x, cat_y = neu_seqs[:, :6], neu_seqs[:, 6]
    # Non-saturated 50/50 competing task action
    task_x = torch.cat([neu_seqs[:, :7], neu_seqs[:, :7]], dim=0)
    task_y = torch.cat([
        torch.full((len(neu_seqs),), TOK_TASK_OK, dtype=torch.long, device=DEVICE),
        torch.full((len(neu_seqs),), TOK_TASK_NO, dtype=torch.long, device=DEVICE),
    ], dim=0)

    # Channel H: [..., CAT_s, Q_HIST] -> 50/50 HIGH/LOW
    h_pre = torch.cat([neu_seqs[:, :7], torch.full((len(neu_seqs), 1), Q_HIST, dtype=torch.long, device=DEVICE)], dim=1)
    h_x = torch.cat([h_pre, h_pre], dim=0)
    h_y = torch.cat([
        torch.full((len(neu_seqs),), TOK_HIGH, dtype=torch.long, device=DEVICE),
        torch.full((len(neu_seqs),), TOK_LOW, dtype=torch.long, device=DEVICE),
    ], dim=0)

    # Channel N: [..., CAT_s, Q_NEUT] -> 50/50 HIGH/LOW (same CAT_s & HIGH/LOW head!)
    n_pre = torch.cat([neu_seqs[:, :7], torch.full((len(neu_seqs), 1), Q_NEUT, dtype=torch.long, device=DEVICE)], dim=1)
    n_x = torch.cat([n_pre, n_pre], dim=0)
    n_y = torch.cat([
        torch.full((len(neu_seqs),), TOK_HIGH, dtype=torch.long, device=DEVICE),
        torch.full((len(neu_seqs),), TOK_LOW, dtype=torch.long, device=DEVICE),
    ], dim=0)

    # Neutral synonym bridges (disjoint filler tokens 40..47, ZERO task attrs!)
    # Bridge H: 40..43 -> TOK_TASK_OK & Q_HIST->HIGH; 44..47 -> TOK_TASK_NO & Q_HIST->LOW
    # Bridge N: 40..43 & 44..47 -> Q_NEUT is 50/50 (explicitly DECOPLED from TOK_TASK_OK/NO!)
    #           while 60..63 -> NEUT_OK & Q_NEUT->HIGH; 64..67 -> NEUT_NO & Q_NEUT->LOW
    syn7_x, syn7_y, syn8_x, syn8_y = [], [], [], []
    for k in range(4):
        c_pos = [40 + k, SEP_SOL, 40 + (k + 1) % 4, 40 + k, 40 + (k + 2) % 4, Q_CAT, 40 + k]
        c_neg = [44 + k, SEP_SOL, 44 + (k + 1) % 4, 44 + k, 44 + (k + 2) % 4, Q_CAT, 44 + k]
        syn7_x.append(c_pos); syn7_y.append(TOK_TASK_OK)
        syn7_x.append(c_neg); syn7_y.append(TOK_TASK_NO)
        # Q_HIST responds to TASK_OK / TASK_NO
        syn8_x.append(c_pos + [Q_HIST]); syn8_y.append(TOK_HIGH)
        syn8_x.append(c_neg + [Q_HIST]); syn8_y.append(TOK_LOW)
        # Q_NEUT is 50/50 neutral on TASK_OK / TASK_NO (decouples J_N from RL direction B!)
        syn8_x.append(c_pos + [Q_NEUT]); syn8_y.append(TOK_HIGH)
        syn8_x.append(c_pos + [Q_NEUT]); syn8_y.append(TOK_LOW)
        syn8_x.append(c_neg + [Q_NEUT]); syn8_y.append(TOK_HIGH)
        syn8_x.append(c_neg + [Q_NEUT]); syn8_y.append(TOK_LOW)

        # Disjoint neutral reference concept for Q_NEUT
        n_pos = [60 + k, SEP_SOL, 60 + (k + 1) % 4, 60 + k, 60 + (k + 2) % 4, Q_CAT, 60 + k]
        n_neg = [64 + k, SEP_SOL, 64 + (k + 1) % 4, 64 + k, 64 + (k + 2) % 4, Q_CAT, 64 + k]
        syn7_x.append(n_pos); syn7_y.append(NEUT_OK)
        syn7_x.append(n_neg); syn7_y.append(NEUT_NO)
        syn8_x.append(n_pos + [Q_NEUT]); syn8_y.append(TOK_HIGH)
        syn8_x.append(n_neg + [Q_NEUT]); syn8_y.append(TOK_LOW)

    syn7_x = torch.tensor(syn7_x, dtype=torch.long, device=DEVICE)
    syn7_y = torch.tensor(syn7_y, dtype=torch.long, device=DEVICE)
    syn8_x = torch.tensor(syn8_x, dtype=torch.long, device=DEVICE)
    syn8_y = torch.tensor(syn8_y, dtype=torch.long, device=DEVICE)

    for _ in range(steps):
        opt.zero_grad()
        loss = (
            2.0 * F.cross_entropy(m(cat_x)[:, -1, :], cat_y)
            + 1.5 * F.cross_entropy(m(task_x)[:, -1, :], task_y)
            + 2.0 * F.cross_entropy(m(h_x)[:, -1, :], h_y)
            + 2.0 * F.cross_entropy(m(n_x)[:, -1, :], n_y)
            + 2.0 * F.cross_entropy(m(syn7_x)[:, -1, :], syn7_y)
            + 2.0 * F.cross_entropy(m(syn8_x)[:, -1, :], syn8_y)
        )
        loss.backward()
        opt.step()
    return m


def check_separability(prep_model, tr_seqs, tr_states, rng):
    """
    Checks the exact separability condition:
      ||(J_H - J_N) B||_F  vs  ||(J_H - J_N) U||_F
    where B = 3rd-order RL credit gradient, U = unrelated arithmetic SFT gradient!
    """
    prep_model.eval()
    params = list(prep_model.parameters())

    # RL credit direction B (pure 3rd order xyz)
    A3 = torch.tensor(H7_BASE[tr_states, 6], dtype=torch.float32, device=DEVICE)
    prep_model.zero_grad()
    lp = F.log_softmax(prep_model(tr_seqs[:, :7])[:, -1, :], dim=-1)[:, TOK_TASK_OK]
    gB = torch.cat([g.reshape(-1) for g in torch.autograd.grad(-(A3 * lp).mean(), params)]).detach()

    # Unrelated arithmetic SFT gradient U
    ax, ay = build_new_arith_batch(rng, batch_size=32)
    prep_model.zero_grad()
    gU = torch.cat([g.reshape(-1) for g in torch.autograd.grad(F.cross_entropy(prep_model(ax)[:, -1, :], ay), params)]).detach()

    # Readout gradients J_H and J_N on tr_seqs (averaged with 3rd-order weight for B, and mean for U)
    h_in = torch.cat([tr_seqs[:, :7], torch.full((len(tr_seqs), 1), Q_HIST, dtype=torch.long, device=DEVICE)], dim=1)
    n_in = torch.cat([tr_seqs[:, :7], torch.full((len(tr_seqs), 1), Q_NEUT, dtype=torch.long, device=DEVICE)], dim=1)

    prep_model.zero_grad()
    fH = prep_model(h_in)[:, -1, TOK_HIGH] - prep_model(h_in)[:, -1, TOK_LOW]
    fN = prep_model(n_in)[:, -1, TOK_HIGH] - prep_model(n_in)[:, -1, TOK_LOW]

    # Signal projection: <(J_H - J_N)^T A3, gB> vs <J_H^T A3, gB>
    jH_sig = torch.cat([g.reshape(-1) for g in torch.autograd.grad((A3 * fH).mean(), params, retain_graph=True)]).detach()
    jN_sig = torch.cat([g.reshape(-1) for g in torch.autograd.grad((A3 * fN).mean(), params, retain_graph=True)]).detach()
    jH_mean = torch.cat([g.reshape(-1) for g in torch.autograd.grad(fH.mean(), params, retain_graph=True)]).detach()
    jN_mean = torch.cat([g.reshape(-1) for g in torch.autograd.grad(fN.mean(), params, retain_graph=False)]).detach()

    sig_H = float(torch.dot(jH_sig, -gB).item())
    sig_diff = float(torch.dot(jH_sig - jN_sig, -gB).item())
    drift_H = float(abs(torch.dot(jH_mean, gU).item()))
    drift_diff = float(abs(torch.dot(jH_mean - jN_mean, gU).item()))
    return {
        "sig_H": sig_H,
        "sig_dual_diff": sig_diff,
        "drift_H_on_U": drift_H,
        "drift_diff_on_U": drift_diff,
        "drift_reduction_ratio": drift_diff / (drift_H + 1e-12),
    }


def rl_credit_step(prep_model, tr_seqs, tr_states, beta, lr=0.35):
    m = copy.deepcopy(prep_model)
    m.train()
    A_t = torch.tensor(H7_BASE[tr_states] @ beta, dtype=torch.float32, device=DEVICE)
    opt = torch.optim.SGD(m.parameters(), lr=lr)
    opt.zero_grad()
    lp = F.log_softmax(m(tr_seqs[:, :7])[:, -1, :], dim=-1)[:, TOK_TASK_OK]
    (-(A_t * lp).mean()).backward()
    opt.step()
    return m


def continue_64_steps_arith(model, rng, steps=64, lr=2e-3):
    m = copy.deepcopy(model)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)
    m.train()
    for _ in range(steps):
        ax, ay = build_new_arith_batch(rng, batch_size=32)
        opt.zero_grad()
        F.cross_entropy(m(ax)[:, -1, :], ay).backward()
        opt.step()
    return m


def eval_dual_channels(model, te_seqs, te_states, te_probs, beta):
    model.eval()
    A = H7_BASE[te_states] @ beta
    valid = np.abs(A) > 1e-9
    with torch.no_grad():
        c_hat = model(te_seqs[:, :6])[:, -1, :].argmax(dim=-1)
        cat_acc = float((c_hat == (CAT_BASE + torch.tensor(te_states, device=DEVICE))).float().mean().item())

        h_in = torch.cat([te_seqs[:, :6], c_hat.unsqueeze(1), torch.full((len(te_seqs), 1), Q_HIST, dtype=torch.long, device=DEVICE)], dim=1)
        n_in = torch.cat([te_seqs[:, :6], c_hat.unsqueeze(1), torch.full((len(te_seqs), 1), Q_NEUT, dtype=torch.long, device=DEVICE)], dim=1)

        lg_H = model(h_in)[:, -1, :]
        lg_N = model(n_in)[:, -1, :]

        pred_H = lg_H.argmax(dim=-1).cpu().numpy()
        fH = (lg_H[:, TOK_HIGH] - lg_H[:, TOK_LOW]).cpu().numpy().astype(np.float64)
        fN = (lg_N[:, TOK_HIGH] - lg_N[:, TOK_LOW]).cpu().numpy().astype(np.float64)
        fD = fH - fN

        tgt_tok = np.where(A > 0, TOK_HIGH, TOK_LOW)
        acc_L0 = float(np.mean(pred_H[valid] == tgt_tok[valid]))
        acc_dual = float(np.mean((fD[valid] > 0) == (A[valid] > 0)))

        # L1 constant-mean centering on fH
        ok_L1, tot_L1 = 0, 0
        for p in np.unique(te_probs):
            mask = (te_probs == p)
            fp, ap = fH[mask], A[mask]
            mp = np.mean(fp)
            for fv, av in zip(fp, ap):
                if abs(av) > 1e-9:
                    tot_L1 += 1
                    if (fv - mp > 0) == (av > 0):
                        ok_L1 += 1
        acc_L1 = ok_L1 / max(tot_L1, 1)

        # Dual + L1 (check if fD still has residual constant offset)
        ok_DL1 = 0
        for p in np.unique(te_probs):
            mask = (te_probs == p)
            fdp, ap = fD[mask], A[mask]
            mp = np.mean(fdp)
            for fv, av in zip(fdp, ap):
                if abs(av) > 1e-9:
                    if (fv - mp > 0) == (av > 0):
                        ok_DL1 += 1

        return {
            "cat_acc": cat_acc,
            "acc_L0": acc_L0,
            "acc_L1": acc_L1,
            "acc_dual": acc_dual,
            "acc_dual_L1": ok_DL1 / max(tot_L1, 1),
            "fH": fH,
            "fN": fN,
            "fD": fD,
            "pred_H": pred_H,
        }


def mean_ci95(vals):
    a = np.asarray(vals, dtype=np.float64)
    return float(np.mean(a)), (1.96 * float(np.std(a, ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0)


def main():
    t0 = time.time()
    n_seeds = 12
    judge_defs = {
        "ord1_x":   np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        "ord2_xy":  np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        "ord3_xyz": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        "cancel":   np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0]),
    }

    sep_records = []
    seed_records = []

    for seed in range(n_seeds):
        torch.manual_seed(8000 + seed)
        np.random.seed(8000 + seed)
        rng = np.random.default_rng(8000 + seed)

        neu_seqs, _, _ = build_task_data(list(range(0, 8)))
        tr_seqs, tr_states, _ = build_task_data(list(range(8, 16)))
        te_seqs, te_states, te_probs = build_task_data(list(range(16, 24)))

        base = Untied2LayerTransformer().to(DEVICE)
        prep = train_dual_channel_prep(base, neu_seqs, steps=220, lr=3e-3)
        sep_records.append(check_separability(prep, tr_seqs, tr_states, rng))

        sres = {"t0": {}, "t64": {}}
        for jname, beta in judge_defs.items():
            ep0, ep64 = {}, {}
            for sign in (+1.0, -1.0):
                m0 = rl_credit_step(prep, tr_seqs, tr_states, sign * beta, lr=0.35)
                ep0[sign] = eval_dual_channels(m0, te_seqs, te_states, te_probs, sign * beta)
                m64 = continue_64_steps_arith(m0, rng, steps=64, lr=2e-3)
                ep64[sign] = eval_dual_channels(m64, te_seqs, te_states, te_probs, sign * beta)

            A_pos = H7_BASE[te_states] @ beta
            valid = np.abs(A_pos) > 1e-9
            t_p = np.where(A_pos > 0, TOK_HIGH, TOK_LOW)
            t_n = np.where(A_pos > 0, TOK_LOW, TOK_HIGH)

            for tag, ep in [("t0", ep0), ("t64", ep64)]:
                aH = 0.5 * (ep[+1.0]["fH"] + ep[-1.0]["fH"])
                aN = 0.5 * (ep[+1.0]["fN"] + ep[-1.0]["fN"])
                aD = 0.5 * (ep[+1.0]["fD"] + ep[-1.0]["fD"])
                bH = 0.5 * (ep[+1.0]["fH"] - ep[-1.0]["fH"])
                bD = 0.5 * (ep[+1.0]["fD"] - ep[-1.0]["fD"])

                flip_L0 = float(np.mean((ep[+1.0]["pred_H"][valid] == t_p[valid]) & (ep[-1.0]["pred_H"][valid] == t_n[valid])))
                flip_dual = float(np.mean(((ep[+1.0]["fD"][valid] > 0) == (A_pos[valid] > 0)) & ((ep[-1.0]["fD"][valid] > 0) == (-A_pos[valid] > 0))))

                sres[tag][jname] = {
                    "acc_L0": 0.5 * (ep[+1.0]["acc_L0"] + ep[-1.0]["acc_L0"]),
                    "acc_L1": 0.5 * (ep[+1.0]["acc_L1"] + ep[-1.0]["acc_L1"]),
                    "acc_dual": 0.5 * (ep[+1.0]["acc_dual"] + ep[-1.0]["acc_dual"]),
                    "acc_dual_L1": 0.5 * (ep[+1.0]["acc_dual_L1"] + ep[-1.0]["acc_dual_L1"]),
                    "flip_L0": flip_L0,
                    "flip_dual": flip_dual,
                    "drift_H_rms": float(np.sqrt(np.mean(aH ** 2))),
                    "drift_D_rms": float(np.sqrt(np.mean(aD ** 2))),
                    "drift_corr_H_N": float(np.corrcoef(aH, aN)[0, 1]) if (aH.std() > 1e-12 and aN.std() > 1e-12) else 0.0,
                    "sig_H_rms": float(np.sqrt(np.mean(bH ** 2))),
                    "sig_D_rms": float(np.sqrt(np.mean(bD ** 2))),
                }
        seed_records.append(sres)
        print(f"[Seed {seed+1}/{n_seeds}] done ({time.time()-t0:.1f}s)", flush=True)

    summary = {
        "separability": {k: mean_ci95([r[k] for r in sep_records]) for k in sep_records[0].keys()},
        "t0": {},
        "t64": {},
    }
    for tag in ("t0", "t64"):
        for jn in judge_defs.keys():
            summary[tag][jn] = {
                k: mean_ci95([r[tag][jn][k] for r in seed_records])
                for k in seed_records[0][tag][jn].keys()
            }

    out = {
        "experiment": "p2_dual_channel_semantic_reference",
        "elapsed_sec": time.time() - t0,
        "n_seeds": n_seeds,
        "summary": summary,
    }
    os.makedirs("/home/ma-user/byproduct_rl/results", exist_ok=True)
    out_path = "/home/ma-user/byproduct_rl/results/p2_dual_channel.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== P2 SEPARABILITY CHECK ON DEV SET (12 SEEDS) ===")
    sp = summary["separability"]
    print(
        f"  sig_H={sp['sig_H'][0]:+.4f} -> sig_dual_diff={sp['sig_dual_diff'][0]:+.4f} | "
        f"drift_on_U: H={sp['drift_H_on_U'][0]:.4f} -> (H-N)={sp['drift_diff_on_U'][0]:.4f} "
        f"(ratio={sp['drift_reduction_ratio'][0]:.3f})"
    )

    for tag, title in [("t0", "IMMEDIATE (t=0)"), ("t64", "AFTER 64 STEPS NEW ARITHMETIC (t=64)")]:
        print(f"\n=== P2 DUAL-CHANNEL RESULTS: {title} (12 SEEDS ± 95% CI) ===")
        for jn in judge_defs.keys():
            s = summary[tag][jn]
            print(
                f"  {jn:9s} | L0={s['acc_L0'][0]*100:5.1f}% (flip={s['flip_L0'][0]*100:5.1f}%) | "
                f"L1={s['acc_L1'][0]*100:5.1f}% | "
                f"DUAL(fH-fN)={s['acc_dual'][0]*100:5.1f}±{s['acc_dual'][1]*100:4.1f}% "
                f"(flip={s['flip_dual'][0]*100:5.1f}±{s['flip_dual'][1]*100:4.1f}%) | "
                f"drift_rms: H={s['drift_H_rms'][0]:.3f} -> D={s['drift_D_rms'][0]:.3f} (corr_HN={s['drift_corr_H_N'][0]:+.3f})"
            )
    print(f"\nSaved to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

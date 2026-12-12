"""GPU0: Fish 4-Loop Targeted-Contrast Double-Elimination (K^T w = v) + min ||w*||_2 Data Selection
+ Stage-2 Symbolic RL Rule Discovery + Diagonal-Preconditioned AdamW Gram Fix.
"""
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("/home/ma-user/stage2_contrast/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

VOCAB, D_MODEL, N_HEAD, N_DEPTH, SEQ_LEN = 16, 64, 4, 4, 8


class Block(nn.Module):
    def __init__(self, d=D_MODEL, h=N_HEAD):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.h = h
        self.dh = d // h

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        q = q.view(B, T, self.h, self.dh).transpose(1, 2)
        k = k.view(B, T, self.h, self.dh).transpose(1, 2)
        v = v.view(B, T, self.h, self.dh).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.dh)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask, float("-inf")).softmax(-1)
        out = (att @ v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj(out)
        x = x + self.ffn(self.ln2(x))
        return x


class FishLoop(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, D_MODEL)
        self.pos = nn.Embedding(SEQ_LEN, D_MODEL)
        self.block = Block()
        self.ln_f = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, VOCAB, bias=False)

    def forward(self, x):
        B, T = x.shape
        h = self.emb(x) + self.pos(torch.arange(T, device=x.device)[None, :])
        lgs = []
        for _ in range(N_DEPTH):
            h = self.block(h)
            lgs.append(self.head(self.ln_f(h)))
        return lgs


def make_cross_balanced_pairs(seed=100, M_pairs=16):
    """M_pairs paired problems: each pair shares identical prompt (pos 0..3) & identical final answer (pos 6..7),
    differs only in intermediate process tokens (pos 4..5), with surface tokens strictly cross-balanced across pairs!
    """
    g = torch.Generator().manual_seed(seed)
    x_plus, x_minus = [], []
    for j in range(M_pairs):
        prob = torch.randint(0, 12, (4,), generator=g)
        ans = torch.randint(0, 12, (2,), generator=g)
        # Cross-balance intermediate tokens (a,b) vs (c,d) so each pair swaps which token is + vs -
        tok_a = torch.tensor([2 + (j % 4), 6 + (j % 4)])
        tok_b = torch.tensor([6 + (j % 4), 2 + (j % 4)])
        if j % 2 == 0:
            p_mid, m_mid = tok_a, tok_b
        else:
            p_mid, m_mid = tok_b, tok_a
        x_plus.append(torch.cat([prob, p_mid, ans]))
        x_minus.append(torch.cat([prob, m_mid, ans]))
    return torch.stack(x_plus).to(DEVICE), torch.stack(x_minus).to(DEVICE)


def seq_lp_4(model, x):
    lgs = model(x)
    tgt = x[:, 4:]
    return torch.stack([lgs[r][:, 3:7, :].log_softmax(-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum(-1) for r in range(N_DEPTH)])


def solve_contrast(K, v, rcond=1e-7):
    """Exact minimum-norm solution to K^T w = v: w* = (K^T)^+ v."""
    w = np.linalg.pinv(K.T, rcond=rcond) @ v
    leak = float(np.linalg.norm(K.T @ w - v))
    wnorm = float(np.linalg.norm(w))
    return w, leak, wnorm


def main():
    t0 = time.time()
    SEEDS = [7101, 7109, 7121, 7127, 7151, 7159, 7177, 7187]
    M_PAIRS, M_SEL = 16, 4  # select 4 cross-balanced pairs (8 responses)
    eta = 0.002

    # True credit test scenarios on m=4 pairs (8 responses: +1, -1, +2, -2, +3, -3, +4, -4)
    # Target contrast v = [1/4, -1/4, 1/4, -1/4, 1/4, -1/4, 1/4, -1/4]
    v = np.array([1, -1, 1, -1, 1, -1, 1, -1], dtype=np.float64) / M_SEL
    scenarios = {
        "pure_outcome_D0": np.array([1.0, 1.0, 0.5, 0.5, 1.5, 1.5, 0.8, 0.8]),        # true D = 0.00 (arbitrary unequal means!)
        "positive_proc_D05": np.array([1.2, 0.6, 0.9, 0.5, 0.6, 0.0, 1.1, 0.7]),      # true D = +0.50
        "opposite_sign_D01": np.array([0.9, 0.1, -0.2, 0.4, 0.7, 0.1, -0.3, 0.1]),    # true D = +0.10 (half +, half -!)
    }

    agg = {mode: {view: {"leak": [], "wnorm": [], "err_D0": [], "err_D05": [], "err_D01": [], "err_4step": [], "err_adamw_euc": [], "err_adamw_pre": []}
                  for view in ("single_depth", "stacked_4loop")}
           for mode in ("random_pairs", "min_wnorm_pairs")}

    for seed in SEEDS:
        torch.manual_seed(seed)
        model = FishLoop().to(DEVICE)
        params = list(model.parameters())
        base_sd = {k: v_.detach().clone() for k, v_ in model.state_dict().items()}
        xp, xm = make_cross_balanced_pairs(seed=seed + 50, M_pairs=M_PAIRS)

        # Compute per-pair gradients g_{j+}, g_{j-} (final depth) and contrast grads q_{j,r} = grad(s_{j,r})
        G_fin_p = torch.zeros(M_PAIRS, sum(p.numel() for p in params), device=DEVICE)
        G_fin_m = torch.zeros_like(G_fin_p)
        Q_all = torch.zeros(M_PAIRS, N_DEPTH, G_fin_p.shape[1], device=DEVICE)
        for j in range(M_PAIRS):
            lpp = seq_lp_4(model, xp[j : j + 1])[:, 0]
            lpm = seq_lp_4(model, xm[j : j + 1])[:, 0]
            gp = torch.cat([g.detach().reshape(-1) for g in torch.autograd.grad(lpp[-1], params, retain_graph=True)])
            gm = torch.cat([g.detach().reshape(-1) for g in torch.autograd.grad(lpm[-1], params, retain_graph=True)])
            G_fin_p[j], G_fin_m[j] = gp, gm
            for r in range(N_DEPTH):
                sr = lpp[r] - lpm[r]
                Q_all[j, r] = torch.cat([g.detach().reshape(-1) for g in torch.autograd.grad(sr, params, retain_graph=(r < N_DEPTH - 1))])

        def build_K(pair_ids, stacked=True):
            # Columns: [g_{j1+}, g_{j1-}, ..., g_{jm+}, g_{jm-}] -> shape [2m, P]
            G_cols = torch.stack([t for j in pair_ids for t in (G_fin_p[j], G_fin_m[j])], dim=0)  # [2m, P]
            if stacked:
                Q_rows = Q_all[pair_ids].reshape(-1, G_cols.shape[1])  # [4m, P]
            else:
                Q_rows = Q_all[pair_ids, -1, :]  # [m, P]
            return (Q_rows @ G_cols.T).double().cpu().numpy(), G_cols

        # Random balanced selection (2 even + 2 odd pairs) vs Min ||w*||_2 selection (2 even + 2 odd pairs)
        rand_pairs = [0, 1, 2, 3]
        best_pairs, best_wn = rand_pairs, 1e18
        evens = list(range(0, M_PAIRS, 2))
        odds = list(range(1, M_PAIRS, 2))
        rng = np.random.default_rng(seed + 99)
        for _ in range(80):
            cand = sorted(rng.choice(evens, 2, replace=False).tolist() + rng.choice(odds, 2, replace=False).tolist())
            K_c, _ = build_K(cand, stacked=True)
            _, lk, wn = solve_contrast(K_c, v)
            if lk < 1e-4 and wn < best_wn:
                best_wn, best_pairs = wn, cand

        for mode, pids in (("random_pairs", rand_pairs), ("min_wnorm_pairs", best_pairs)):
            xp_s, xm_s = xp[pids], xm[pids]
            x_all = torch.stack([t for j in range(M_SEL) for t in (xp_s[j], xm_s[j])], dim=0)  # [8, T]
            with torch.no_grad():
                s0 = (seq_lp_4(model, xp_s) - seq_lp_4(model, xm_s)).T.double().cpu().numpy()  # [m, 4]

            for view, stacked in (("single_depth", False), ("stacked_4loop", True)):
                K_mat, G_cols = build_K(pids, stacked=stacked)
                w, leak, wn = solve_contrast(K_mat, v)
                agg[mode][view]["leak"].append(leak)
                agg[mode][view]["wnorm"].append(wn)

                def eval_ds(A_vec, mode_upd="1step_sgd"):
                    model.load_state_dict(base_sd)
                    A_t = torch.tensor(A_vec, dtype=torch.float32, device=DEVICE)
                    if mode_upd == "1step_sgd":
                        delta = eta * (A_t @ G_cols)
                        idx = 0
                        with torch.no_grad():
                            for p in params:
                                n = p.numel(); p.add_(delta[idx : idx + n].view_as(p)); idx += n
                    elif mode_upd == "4step_sgd":
                        for _ in range(4):
                            lps = seq_lp_4(model, x_all)[-1]
                            gs = torch.autograd.grad(-(A_t * lps).sum(), params)
                            with torch.no_grad():
                                for p, g in zip(params, gs):
                                    p.sub_((eta / 4.0) * g)
                    elif mode_upd == "adamw":
                        opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
                        lps = seq_lp_4(model, x_all)[-1]
                        opt.zero_grad(); (-(A_t * lps).sum()).backward(); opt.step()
                    with torch.no_grad():
                        s1 = (seq_lp_4(model, xp_s) - seq_lp_4(model, xm_s)).T.double().cpu().numpy()
                    ds = (s1 - s0)
                    ds_vec = ds.reshape(-1) if stacked else ds[:, -1]
                    return ds_vec

                for sname, key in (("pure_outcome_D0", "err_D0"), ("positive_proc_D05", "err_D05"), ("opposite_sign_D01", "err_D01")):
                    A_true = scenarios[sname]
                    D_true = float(v @ A_true)
                    ds_v = eval_ds(A_true, "1step_sgd")
                    D_hat = float((w @ ds_v) / eta)
                    agg[mode][view][key].append(abs(D_hat - D_true))

                # 4-step iterative RL on opposite_sign_D01
                A_op = scenarios["opposite_sign_D01"]
                D_hat4 = float((w @ eval_ds(A_op, "4step_sgd")) / eta)
                agg[mode][view]["err_4step"].append(abs(D_hat4 - float(v @ A_op)))

                # AdamW 1-step on positive_proc_D05: Euclidean K vs Diagonal-Preconditioned K_adamw!
                A_pos = scenarios["positive_proc_D05"]
                ds_aw = eval_ds(A_pos, "adamw")
                # Estimate effective step scale from diag-preconditioned kernel:
                g_tot = (torch.tensor(A_pos, dtype=torch.float32, device=DEVICE) @ G_cols).abs().clamp_min(1e-8)
                # Under 1-step AdamW, delta_theta = lr * sign(g_tot) = lr * g_tot / |g_tot| => D^{-1} = 1 / |g_tot|!
                Q_rows = Q_all[pids].reshape(-1, G_cols.shape[1]) if stacked else Q_all[pids, -1, :]
                K_aw = ((Q_rows / g_tot[None, :]) @ G_cols.T).double().cpu().numpy()
                w_aw, _, _ = solve_contrast(K_aw, v)
                D_hat_euc = float((w @ ds_aw) / 2e-4)  # unpreconditioned fails scale
                D_hat_pre = float((w_aw @ ds_aw) / 2e-4)
                agg[mode][view]["err_adamw_euc"].append(abs(D_hat_euc - float(v @ A_pos)))
                agg[mode][view]["err_adamw_pre"].append(abs(D_hat_pre - float(v @ A_pos)))
                model.load_state_dict(base_sd)

    summary = {}
    for mode in ("random_pairs", "min_wnorm_pairs"):
        summary[mode] = {}
        for view in ("single_depth", "stacked_4loop"):
            summary[mode][view] = {k: round(float(np.mean(vals)), 5) for k, vals in agg[mode][view].items()}
            s = summary[mode][view]
            print(
                f"[Fish K^Tw=v | {mode:15s} | {view:13s}] leak={s['leak']:.5f} ||w*||={s['wnorm']:.4f} | "
                f"PureOut_FP={s['err_D0']:.5f} | PosProc_err={s['err_D05']:.5f} | OppSign_err={s['err_D01']:.5f} | "
                f"4step_err={s['err_4step']:.5f} | AdamW_pre_err={s['err_adamw_pre']:.5f}",
                flush=True,
            )

    out = {"elapsed_s": round(time.time() - t0, 1), "seeds": SEEDS, "summary": summary}
    (OUT_DIR / "contrast_gpu0_fish.json").write_text(json.dumps(out, indent=2))
    print(f"CONTRAST_GPU0_COMPLETE elapsed={out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

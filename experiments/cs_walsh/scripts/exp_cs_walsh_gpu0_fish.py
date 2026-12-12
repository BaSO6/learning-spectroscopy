"""GPU0: Compressed-Sensing High-Order Walsh Credit Discovery (n=6, 2^6=64 candidates, ONLY M=16<<64 samples!)
Full-Parameter Fish 4-Loop across 12 independent seeds:
  - Compares Random M=16 vs D-Optimal Gram-Orthogonal M=16
  - Compares Single-Depth (K_4 H_M) vs 4-Loop Stacked (K_{1..4} H_M)
  - Compares Unweighted L1 vs Column-Normalized L1 vs Column-Normalized OMP-BIC (zero knowledge of k!)
  - Tests 3 hidden sparse high-order RL credit rules (including 3rd-order & 4th-order interactions!)
"""
import json
import math
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch import nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
OUT_DIR = Path("/home/ma-user/cs_walsh/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

VOCAB, D_MODEL, N_HEAD, N_DEPTH, SEQ_LEN = 24, 64, 4, 4, 10
N_ATTR = 6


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


# Build full 64-element Walsh basis for n=6
BITS = np.array([[1 if ((i >> b) & 1) else -1 for b in range(N_ATTR)] for i in range(64)], dtype=np.float64)
SUBSETS = [s for k in range(N_ATTR + 1) for s in combinations(range(N_ATTR), k)]
SUBSET_TO_IDX = {s: i for i, s in enumerate(SUBSETS)}
H_FULL = np.ones((64, 64), dtype=np.float64)  # H_FULL[x_idx, s_idx] = chi_S(x)
for si, s in enumerate(SUBSETS):
    for k in s:
        H_FULL[:, si] *= BITS[:, k]


def make_64_seqs():
    seqs = []
    for i in range(64):
        toks = [0] + [2 + 2 * b + (1 if BITS[i, b] > 0 else 0) for b in range(N_ATTR)] + [16, 17, 18]
        seqs.append(toks)
    return torch.tensor(seqs, dtype=torch.long, device=DEVICE)


def seq_lp_4(model, x):
    lgs = model(x)
    tgt = x[:, 7:]  # 3 completion tokens
    return torch.stack([lgs[r][:, 6:9, :].log_softmax(-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum(-1) for r in range(N_DEPTH)])


def solve_l1_ista(Phi, y, col_norm=True, lam_frac=0.05, n_iters=600):
    """L1 Basis Pursuit / LASSO via FISTA, with optional column normalization + debiasing on active support."""
    if col_norm:
        cn = np.linalg.norm(Phi, axis=0)
        cn = np.where(cn < 1e-12, 1.0, cn)
        Pn = Phi / cn[None, :]
    else:
        cn = np.ones(Phi.shape[1])
        Pn = Phi.copy()
    L = float(np.linalg.norm(Pn.T @ Pn, 2)) + 1e-8
    lam = lam_frac * float(np.max(np.abs(Pn.T @ y)))
    w = np.zeros(Pn.shape[1], dtype=np.float64)
    z = w.copy()
    t = 1.0
    for _ in range(n_iters):
        grad = Pn.T @ (Pn @ z - y)
        u = z - grad / L
        w_new = np.sign(u) * np.maximum(np.abs(u) - lam / L, 0.0)
        t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        z = w_new + ((t - 1.0) / t_new) * (w_new - w)
        w, t = w_new, t_new
    # Debias on support > 10% of max recovered coeff
    beta = w / cn
    thr = 0.15 * float(np.max(np.abs(beta))) if np.max(np.abs(beta)) > 0 else 1e9
    supp = [i for i in range(len(beta)) if abs(beta[i]) >= thr]
    if 0 < len(supp) <= Phi.shape[0]:
        b_refit = np.zeros_like(beta)
        b_refit[supp], _, _, _ = np.linalg.lstsq(Phi[:, supp], y, rcond=None)
        beta = b_refit
    return beta, set(supp)


def solve_omp_bic(Phi, y, max_k=6):
    """Column-normalized Orthogonal Matching Pursuit with BIC stopping (zero knowledge of k!)."""
    n_obs = Phi.shape[0]
    cn = np.linalg.norm(Phi, axis=0)
    cn = np.where(cn < 1e-12, 1.0, cn)
    Pn = Phi / cn[None, :]
    res = y.copy()
    supp = []
    best_bic = 1e18
    best_supp = []
    best_beta = np.zeros(Phi.shape[1], dtype=np.float64)
    for _ in range(max_k):
        corrs = np.abs(Pn.T @ res)
        for s in supp:
            corrs[s] = -1.0
        j = int(np.argmax(corrs))
        supp.append(j)
        w, _, _, _ = np.linalg.lstsq(Phi[:, supp], y, rcond=None)
        res = y - Phi[:, supp] @ w
        rss = float(np.sum(res ** 2)) + 1e-14
        bic = n_obs * np.log(rss / n_obs) + len(supp) * np.log(n_obs) * 2.0
        if bic < best_bic - 2.0:
            best_bic = bic
            best_supp = list(supp)
            best_beta = np.zeros(Phi.shape[1], dtype=np.float64)
            best_beta[supp] = w
        else:
            break
    return best_beta, set(best_supp)


def eval_recovery(beta_true, beta_hat, supp_hat):
    supp_true = set(int(i) for i in range(len(beta_true)) if abs(beta_true[i]) > 1e-8)
    exact = int(supp_hat == supp_true)
    tp = len(supp_hat & supp_true)
    f1 = 2.0 * tp / max(1, len(supp_hat) + len(supp_true))
    r2 = float(1.0 - np.sum((beta_hat - beta_true) ** 2) / (np.sum(beta_true ** 2) + 1e-12))
    return exact, f1, r2


def main():
    t0 = time.time()
    SEEDS = [9101, 9109, 9127, 9133, 9137, 9151, 9157, 9161, 9173, 9181, 9187, 9199]
    M_SEL = 16  # ONLY 16 out of 64 (4x compression!)
    x64 = make_64_seqs()
    eta = 0.001

    # Fixed high-order test cases + random-3-sparse per seed
    cases_fixed = {
        "mixed_1_2_3": {(1,): 0.8, (0, 3): -0.7, (2, 4, 5): 0.9},
        "high_2_3_4": {(0, 1): 0.8, (1, 3, 5): -0.8, (0, 2, 4, 5): 0.9},
    }

    solvers = ("unweighted_L1", "col_norm_L1", "col_norm_OMP_BIC")
    agg = {
        mode: {
            view: {
                cname: {sol: {"exact": [], "f1": [], "r2": []} for sol in solvers}
                for cname in ("mixed_1_2_3", "high_2_3_4", "random_3sparse")
            }
            for view in ("single_depth", "stacked_4loop")
        }
        for mode in ("random_16", "gram_orth_16")
    }

    for seed in SEEDS:
        torch.manual_seed(seed)
        model = FishLoop().to(DEVICE)
        params = list(model.parameters())
        base_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        P = sum(p.numel() for p in params)

        G_all = torch.zeros(N_DEPTH, 64, P, device=DEVICE)
        for i in range(64):
            lps = seq_lp_4(model, x64[i : i + 1])[:, 0]
            for r in range(N_DEPTH):
                gs = torch.autograd.grad(lps[r], params, retain_graph=(r < N_DEPTH - 1))
                G_all[r, i] = torch.cat([g.detach().reshape(-1) for g in gs])

        G_fin = G_all[-1]
        Gn = G_fin / G_fin.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        K_norm = (Gn @ Gn.T).double().cpu().numpy()

        rng = np.random.default_rng(seed + 100)
        rand_idx = sorted(rng.choice(64, size=M_SEL, replace=False).tolist())
        # Greedy D-optimal selection combining H_M RIP + gradient orthogonality!
        orth_idx = [int(rng.integers(0, 64))]
        while len(orth_idx) < M_SEL:
            best_i, best_v = -1, -1e18
            for i in range(64):
                if i in orth_idx:
                    continue
                c = orth_idx + [i]
                _, ld = np.linalg.slogdet(K_norm[np.ix_(c, c)] + 1e-4 * np.eye(len(c)))
                if ld > best_v:
                    best_v, best_i = ld, i
            orth_idx.append(best_i)
        orth_idx = sorted(orth_idx)

        # Random 3-sparse rule (orders 1..4) for this seed
        cand_s = [i for i, s in enumerate(SUBSETS) if 1 <= len(s) <= 4]
        chosen = rng.choice(cand_s, size=3, replace=False)
        case_rand = {SUBSETS[int(idx)]: float(rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 1.0)) for idx in chosen}
        all_cases = dict(cases_fixed, random_3sparse=case_rand)

        for mode, idx in (("random_16", rand_idx), ("gram_orth_16", orth_idx)):
            x_m = x64[idx]
            H_M = H_FULL[idx, :]  # [16, 64]
            G_m = G_all[:, idx, :]  # [4, 16, P]
            K_fin = (G_m[-1] @ G_m[-1].T).double().cpu().numpy()  # [16, 16]
            K_st = np.concatenate([(G_m[r] @ G_m[-1].T).double().cpu().numpy() for r in range(N_DEPTH)], axis=0)  # [64, 16]
            Phi_fin = K_fin @ H_M      # [16, 64]
            Phi_st = K_st @ H_M        # [64, 64]

            with torch.no_grad():
                lp0 = seq_lp_4(model, x_m).double().cpu().numpy()  # [4, 16]

            for cname, rule_dict in all_cases.items():
                beta_true = np.zeros(64, dtype=np.float64)
                for s, val in rule_dict.items():
                    beta_true[SUBSET_TO_IDX[s]] = val
                A_M = H_M @ beta_true  # [16]

                # Apply real RL gradient update
                model.load_state_dict(base_sd)
                delta = eta * (torch.tensor(A_M, dtype=torch.float32, device=DEVICE) @ G_m[-1])
                pos = 0
                with torch.no_grad():
                    for p in params:
                        n = p.numel(); p.add_(delta[pos : pos + n].view_as(p)); pos += n
                    lp1 = seq_lp_4(model, x_m).double().cpu().numpy()
                dL = (lp1 - lp0) / eta  # [4, 16]

                for view, Phi, y in (("single_depth", Phi_fin, dL[-1]), ("stacked_4loop", Phi_st, dL.reshape(-1))):
                    for sol in solvers:
                        if sol == "unweighted_L1":
                            bh, sh = solve_l1_ista(Phi, y, col_norm=False)
                        elif sol == "col_norm_L1":
                            bh, sh = solve_l1_ista(Phi, y, col_norm=True)
                        else:
                            bh, sh = solve_omp_bic(Phi, y, max_k=6)
                        ex, f1, r2 = eval_recovery(beta_true, bh, sh)
                        agg[mode][view][cname][sol]["exact"].append(ex)
                        agg[mode][view][cname][sol]["f1"].append(f1)
                        agg[mode][view][cname][sol]["r2"].append(r2)
            model.load_state_dict(base_sd)

    summary = {}
    for mode in ("random_16", "gram_orth_16"):
        summary[mode] = {}
        for view in ("single_depth", "stacked_4loop"):
            summary[mode][view] = {}
            for cname in ("mixed_1_2_3", "high_2_3_4", "random_3sparse"):
                summary[mode][view][cname] = {
                    sol: {k: round(float(np.mean(v)), 4) for k, v in agg[mode][view][cname][sol].items()}
                    for sol in solvers
                }
            s1 = summary[mode][view]["mixed_1_2_3"]
            s2 = summary[mode][view]["high_2_3_4"]
            s3 = summary[mode][view]["random_3sparse"]
            print(
                f"[Fish CS-Walsh n=6 M=16 | {mode:12s} | {view:13s}] "
                f"unwL1 exact(123/234/rnd)={s1['unweighted_L1']['exact']:.2f}/{s2['unweighted_L1']['exact']:.2f}/{s3['unweighted_L1']['exact']:.2f} | "
                f"colL1={s1['col_norm_L1']['exact']:.2f}/{s2['col_norm_L1']['exact']:.2f}/{s3['col_norm_L1']['exact']:.2f} | "
                f"OMP_BIC={s1['col_norm_OMP_BIC']['exact']:.2f}/{s2['col_norm_OMP_BIC']['exact']:.2f}/{s3['col_norm_OMP_BIC']['exact']:.2f} "
                f"(R2={s1['col_norm_OMP_BIC']['r2']:.4f}/{s2['col_norm_OMP_BIC']['r2']:.4f}/{s3['col_norm_OMP_BIC']['r2']:.4f})",
                flush=True,
            )

    out = {"elapsed_s": round(time.time() - t0, 1), "n_attr": N_ATTR, "n_walsh": 64, "M_samples": M_SEL, "n_seeds": len(SEEDS), "summary": summary}
    (OUT_DIR / "cs_walsh_gpu0_fish.json").write_text(json.dumps(out, indent=2))
    print(f"CS_WALSH_GPU0_COMPLETE elapsed={out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

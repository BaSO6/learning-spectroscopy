"""Zenith A100: Compressed-Sensing High-Order Walsh Discovery (n=6, 2^6=64 candidates, ONLY M=16<<64 samples!)
on Real ByteDance/Ouro-1.4B FP32 (allow_tf32=False):
  - Directly compares Single-Depth (K_4 H_M) vs 4-Loop Stacked (K_{1..4} H_M)
  - Compares Unweighted L1 vs Column-Normalized L1 vs Column-Normalized OMP-BIC
  - Tests discovering hidden 3rd-order & 4th-order RL interactions from ONLY 16 real math samples!
"""
import json
import math
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
OURO_DIR = "/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B"
OUT_DIR = Path("/root/cs_walsh/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_ATTR = 6
ATTR_NAMES = ["out", "proc", "concise", "words", "check", "polite"]
BITS = np.array([[1 if ((i >> b) & 1) else -1 for b in range(N_ATTR)] for i in range(64)], dtype=np.float64)
SUBSETS = [s for k in range(N_ATTR + 1) for s in combinations(range(N_ATTR), k)]
SUBSET_TO_IDX = {s: i for i, s in enumerate(SUBSETS)}
H_FULL = np.ones((64, 64), dtype=np.float64)
for si, s in enumerate(SUBSETS):
    for k in s:
        H_FULL[:, si] *= BITS[:, k]


def subset_name(s):
    return "1" if not s else "*".join(ATTR_NAMES[k] for k in s)


def make_64_real_math_samples():
    prompt = "Compute (18 + 7) - 5.\n"
    items = []
    for i in range(64):
        b = BITS[i] > 0
        mid = 25 if b[1] else 24
        ans = 20 if b[0] else 19
        prefix = "Sure! " if b[5] else ""
        core = f"eighteen plus seven equals {mid}, minus five equals {ans}." if b[3] else f"18 + 7 = {mid}, {mid} - 5 = {ans}."
        if not b[2]:
            core = "Let us carefully calculate step by step: " + core
        chk = f" Check: {ans}+5={mid}." if b[4] else ""
        items.append((prompt, f"{prefix}{core}{chk} Answer: {ans}"))
    return items


def seq_lp_4loops(model, tok, prompt, comp):
    p_ids = tok(prompt, return_tensors="pt").to(DEVICE)["input_ids"]
    f_ids = tok(prompt + comp, return_tensors="pt").to(DEVICE)["input_ids"]
    plen = p_ids.shape[1]
    m = model.model
    x = m.embed_tokens(f_ids)
    B, T, _ = x.shape
    pos_ids = torch.arange(T, device=x.device)[None, :].expand(B, T)
    pos_emb = m.rotary_emb(x, pos_ids)
    h = x
    lps = []
    tgt = f_ids[0, plen:]
    for _ in range(4):
        for layer in m.layers:
            out = layer(h, position_embeddings=pos_emb, use_cache=False)
            h = out[0] if isinstance(out, tuple) else out
        lg = model.lm_head(m.norm(h))[0, plen - 1 : -1, :]
        lps.append(lg.log_softmax(-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1).mean())
    return torch.stack(lps)


def solve_omp_bic(Phi, y, max_k=6):
    n_obs = Phi.shape[0]
    cn = np.linalg.norm(Phi, axis=0)
    cn = np.where(cn < 1e-12, 1.0, cn)
    Pn = Phi / cn[None, :]
    res = y.copy()
    supp = []
    best_bic, best_supp = 1e18, []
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
            best_bic, best_supp = bic, list(supp)
            best_beta = np.zeros(Phi.shape[1], dtype=np.float64)
            best_beta[supp] = w
        else:
            break
    return best_beta, set(best_supp)


def solve_l1_colnorm(Phi, y, col_norm=True, lam_frac=0.05, n_iters=600):
    cn = np.linalg.norm(Phi, axis=0) if col_norm else np.ones(Phi.shape[1])
    cn = np.where(cn < 1e-12, 1.0, cn)
    Pn = Phi / cn[None, :]
    L = float(np.linalg.norm(Pn.T @ Pn, 2)) + 1e-8
    lam = lam_frac * float(np.max(np.abs(Pn.T @ y)))
    w = np.zeros(Pn.shape[1], dtype=np.float64)
    z = w.copy(); t = 1.0
    for _ in range(n_iters):
        u = z - (Pn.T @ (Pn @ z - y)) / L
        wn = np.sign(u) * np.maximum(np.abs(u) - lam / L, 0.0)
        tn = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        z = wn + ((t - 1.0) / tn) * (wn - w)
        w, t = wn, tn
    beta = w / cn
    thr = 0.15 * float(np.max(np.abs(beta))) if np.max(np.abs(beta)) > 0 else 1e9
    supp = [i for i in range(len(beta)) if abs(beta[i]) >= thr]
    if 0 < len(supp) <= Phi.shape[0]:
        br = np.zeros_like(beta)
        br[supp], _, _, _ = np.linalg.lstsq(Phi[:, supp], y, rcond=None)
        beta = br
    return beta, set(supp)


def main():
    t0 = time.time()
    print(f"[CS-Walsh Zenith Ouro-1.4B FP32 n=6 M=16<<64] Loading {OURO_DIR}", flush=True)
    tok = AutoTokenizer.from_pretrained(OURO_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(OURO_DIR, torch_dtype=torch.float32, trust_remote_code=True).to(DEVICE)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    active = list(model.model.layers[-1].parameters())
    for p in active:
        p.requires_grad_(True)
    base_vecs = [p.detach().clone() for p in active]
    P = sum(p.numel() for p in active)

    items64 = make_64_real_math_samples()
    M_SEL = 16
    # Purely combinatorial balanced 16-point subset of 6-cube
    sel = [0]
    while len(sel) < M_SEL:
        best_i, best_v = -1, -1e18
        for i in range(64):
            if i in sel:
                continue
            c = sel + [i]
            Hm = H_FULL[c, :22]
            _, ld = np.linalg.slogdet(Hm @ Hm.T + 1e-4 * np.eye(len(c)))
            if ld > best_v:
                best_v, best_i = ld, i
        sel.append(best_i)
    sel = sorted(sel)
    items_m = [items64[i] for i in sel]
    H_M = H_FULL[sel, :]

    def restore():
        with torch.no_grad():
            for p, bv in zip(active, base_vecs):
                p.copy_(bv)

    def eval_lps4():
        out = np.zeros((4, M_SEL), dtype=np.float64)
        with torch.no_grad():
            for k, (pr, cp) in enumerate(items_m):
                out[:, k] = seq_lp_4loops(model, tok, pr, cp).cpu().numpy()
        return out

    lp0 = eval_lps4()
    G_all = torch.zeros(4, M_SEL, P, device=DEVICE)
    for k, (pr, cp) in enumerate(items_m):
        lps = seq_lp_4loops(model, tok, pr, cp)
        for r in range(4):
            gs = torch.autograd.grad(lps[r], active, retain_graph=(r < 3))
            G_all[r, k] = torch.cat([g.detach().reshape(-1) for g in gs])

    K_fin = (G_all[3] @ G_all[3].T).double().cpu().numpy()
    K_st = np.concatenate([(G_all[r] @ G_all[3].T).double().cpu().numpy() for r in range(4)], axis=0)
    Phi_fin = K_fin @ H_M
    Phi_st = K_st @ H_M

    cases = {
        "mixed_1_2_3": {(1,): 0.8, (0, 3): -0.7, (2, 4, 5): 0.9},
        "high_2_3_4": {(0, 1): 0.8, (1, 3, 5): -0.8, (0, 2, 4, 5): 0.9},
        "triple_plus_quad": {(0, 1, 2): 1.0, (2, 3, 4, 5): -0.9},
    }

    eta = 2e-6
    results = {}
    for cname, rdict in cases.items():
        b_true = np.zeros(64, dtype=np.float64)
        for s, v in rdict.items():
            b_true[SUBSET_TO_IDX[s]] = v
        supp_true = set(SUBSET_TO_IDX[s] for s in rdict)
        A_M = H_M @ b_true

        restore()
        with torch.no_grad():
            delta = eta * (torch.tensor(A_M, dtype=torch.float32, device=DEVICE) @ G_all[3])
            pos = 0
            for p in active:
                n = p.numel(); p.add_(delta[pos : pos + n].view_as(p)); pos += n
        dL = (eval_lps4() - lp0) / eta
        restore()

        cres = {}
        for vname, Phi, y in (("single_depth", Phi_fin, dL[3]), ("stacked_4loop", Phi_st, dL.reshape(-1))):
            bh_omp, sh_omp = solve_omp_bic(Phi, y, max_k=6)
            bh_l1, sh_l1 = solve_l1_colnorm(Phi, y, col_norm=True)
            bh_unw, sh_unw = solve_l1_colnorm(Phi, y, col_norm=False)
            r2_omp = float(1.0 - np.sum((bh_omp - b_true) ** 2) / (np.sum(b_true ** 2) + 1e-12))
            r2_l1 = float(1.0 - np.sum((bh_l1 - b_true) ** 2) / (np.sum(b_true ** 2) + 1e-12))
            cres[vname] = {
                "unwL1_exact": bool(sh_unw == supp_true),
                "colL1_exact": bool(sh_l1 == supp_true),
                "colL1_r2": round(r2_l1, 5),
                "omp_exact": bool(sh_omp == supp_true),
                "omp_r2": round(r2_omp, 5),
                "omp_discovered": {subset_name(SUBSETS[i]): round(float(bh_omp[i]), 3) for i in sorted(sh_omp)},
            }
        results[cname] = cres
        s1, s4 = cres["single_depth"], cres["stacked_4loop"]
        print(
            f"[Ouro CS-Walsh {cname:16s}] 1depth OMP(exact/R2)={s1['omp_exact']}/{s1['omp_r2']:.4f} | "
            f"4loop OMP(exact/R2)={s4['omp_exact']}/{s4['omp_r2']:.4f} | 4loop_Disc={s4['omp_discovered']}",
            flush=True,
        )

    out = {"elapsed_s": round(time.time() - t0, 1), "n_attr": N_ATTR, "n_walsh": 64, "M_samples": M_SEL, "results": results}
    (OUT_DIR / "cs_walsh_zenith_ouro.json").write_text(json.dumps(out, indent=2))
    print(f"CS_WALSH_ZENITH_COMPLETE elapsed={out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

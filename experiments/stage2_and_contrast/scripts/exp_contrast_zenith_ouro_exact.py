"""Zenith A100: Real ByteDance/Ouro-1.4B FP32 Targeted-Contrast Double-Elimination (K^T w = v)!
Directly implements the user's cross-balanced paired problem design on real Ouro-1.4B (4 shared loops):
  - M_pairs = 10 cross-balanced math pairs (20 responses): identical final answer, swapped intermediate
    numbers (e.g., 24/25, 31/32, 43/44) so no surface number is confounded with process correctness!
  - Compares Single-Depth (m equations for 2m unknowns) vs 4-Loop Stacked (4m equations for 2m unknowns)
  - Compares Random pair subset (m=4 pairs = 8 responses) vs Min ||w*||_2 targeted selection
  - Tests 4 hard regimes:
      1. Pure Outcome RL (A_{j+} = A_{j-} > 0, unequal means, true D = 0.0) -> Zero False-Positive Test!
      2. Positive Process RL (true D = +0.50, unequal means)
      3. Opposite-Sign Mixed Preference RL (half +, half -, true D = +0.10)
      4. 4-Step Iterative RL & AdamW (Euclidean K vs Diagonal-Preconditioned K_AdamW)
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
OURO_DIR = "/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B"
OUT_DIR = Path("/root/stage2_contrast/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_cross_balanced_math_pairs():
    """10 strictly cross-balanced math pairs (5 swapped twin-pairs):
    Every twin-pair swaps the exact same two intermediate numbers (e.g., 25 vs 24) as correct/wrong!
    """
    specs = [
        # (a, b, c, true_mid, fake_mid)
        (18, 7, 5, 25, 24), (16, 8, 5, 24, 25),
        (19, 13, 6, 32, 31), (17, 14, 6, 31, 32),
        (23, 18, 7, 41, 40), (22, 18, 7, 40, 41),
        (27, 16, 8, 43, 42), (25, 17, 8, 42, 43),
        (31, 15, 9, 46, 45), (29, 16, 9, 45, 46),
    ]
    pairs = []
    for a, b, c, tm, fm in specs:
        ans = tm - c
        prompt = f"Compute ({a} + {b}) - {c}.\n"
        c_pos = f"Step 1: {a} + {b} = {tm}. Step 2: {tm} - {c} = {ans}. Answer: {ans}"
        c_neg = f"Step 1: {a} + {b} = {fm}. Step 2: {fm} - {c} = {ans}. Answer: {ans}"
        pairs.append(dict(prompt=prompt, c_pos=c_pos, c_neg=c_neg, ans=ans, tm=tm, fm=fm))
    return pairs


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
    return torch.stack(lps)  # [4]


def solve_contrast(K, v, rcond=1e-7):
    w = np.linalg.pinv(K.T, rcond=rcond) @ v
    leak = float(np.linalg.norm(K.T @ w - v))
    wnorm = float(np.linalg.norm(w))
    return w, leak, wnorm


def main():
    t0 = time.time()
    print(f"[Contrast K^Tw=v | Real Ouro-1.4B FP32] Loading {OURO_DIR}", flush=True)
    tok = AutoTokenizer.from_pretrained(OURO_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(OURO_DIR, torch_dtype=torch.float32, trust_remote_code=True).to(DEVICE)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    active = [p for li in range(20, len(model.model.layers)) for p in model.model.layers[li].parameters()]
    for p in active:
        p.requires_grad_(True)
    base_vecs = [p.detach().clone() for p in active]

    pairs = make_cross_balanced_math_pairs()  # 10 pairs (5 swapped twin-pairs)
    M_PAIRS = len(pairs)

    # Precompute final-depth grads g_{j+}, g_{j-} and per-depth contrast grads q_{j,r} = grad(s_{j,r})
    G_pos, G_neg = [], []
    Q_all = [[] for _ in range(M_PAIRS)]
    s0_all = np.zeros((M_PAIRS, 4), dtype=np.float64)
    for j, pr in enumerate(pairs):
        lpp = seq_lp_4loops(model, tok, pr["prompt"], pr["c_pos"])
        lpm = seq_lp_4loops(model, tok, pr["prompt"], pr["c_neg"])
        s0_all[j] = (lpp - lpm).detach().cpu().numpy()
        G_pos.append(torch.cat([g.detach().reshape(-1) for g in torch.autograd.grad(lpp[3], active, retain_graph=True)]).cpu())
        G_neg.append(torch.cat([g.detach().reshape(-1) for g in torch.autograd.grad(lpm[3], active, retain_graph=True)]).cpu())
        for r in range(4):
            sr = lpp[r] - lpm[r]
            Q_all[j].append(torch.cat([g.detach().reshape(-1) for g in torch.autograd.grad(sr, active, retain_graph=(r < 3))]).cpu())

    # Precompute all inner products on GPU in one fast sweep!
    G_2m_gpu = torch.stack([t for j in range(M_PAIRS) for t in (G_pos[j], G_neg[j])]).to(DEVICE)  # [20, P]
    K_full = np.zeros((M_PAIRS, 4, 2 * M_PAIRS), dtype=np.float64)
    for j in range(M_PAIRS):
        for r in range(4):
            qr = Q_all[j][r].to(DEVICE)
            K_full[j, r, :] = (G_2m_gpu @ qr).double().cpu().numpy()
    del G_2m_gpu
    torch.cuda.empty_cache()

    def get_K(pids, stacked=True):
        cols = [c for j in pids for c in (2 * j, 2 * j + 1)]
        sub = K_full[np.ix_(pids, [0, 1, 2, 3] if stacked else [3], cols)]
        return sub.reshape(-1, len(cols))

    # Select 2 twin-pairs (= 4 cross-balanced problems = 8 responses)
    M_SEL = 4
    v = np.array([1, -1, 1, -1, 1, -1, 1, -1], dtype=np.float64) / M_SEL
    twin_groups = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
    rand_pids = [0, 1, 2, 3]
    best_pids, best_wn = rand_pids, 1e18
    for a in range(len(twin_groups)):
        for b in range(a + 1, len(twin_groups)):
            cand = list(twin_groups[a]) + list(twin_groups[b])
            Kc = get_K(cand, stacked=True)
            _, lk, wn = solve_contrast(Kc, v)
            if lk < 1e-4 and wn < best_wn:
                best_wn, best_pids = wn, cand

    scenarios = {
        "pure_outcome_D0": np.array([1.0, 1.0, 0.5, 0.5, 1.5, 1.5, 0.8, 0.8]),        # true D = 0.00
        "positive_proc_D05": np.array([1.2, 0.6, 0.9, 0.5, 0.6, 0.0, 1.1, 0.7]),      # true D = +0.50
        "opposite_sign_D01": np.array([0.9, 0.1, -0.2, 0.4, 0.7, 0.1, -0.3, 0.1]),    # true D = +0.10
    }
    eta = 2e-8  # exact IEEE-754 FP32 (TF32 disabled!) clean linear regime for 4-loop shared Ouro!

    def restore():
        with torch.no_grad():
            for p, bv in zip(active, base_vecs):
                p.copy_(bv)

    def eval_s4(pids):
        out = np.zeros((len(pids), 4), dtype=np.float64)
        with torch.no_grad():
            for k, j in enumerate(pids):
                out[k] = (seq_lp_4loops(model, tok, pairs[j]["prompt"], pairs[j]["c_pos"]) -
                          seq_lp_4loops(model, tok, pairs[j]["prompt"], pairs[j]["c_neg"])).cpu().numpy()
        return out

    # Re-measure exact s0_all under identical no_grad() path to guarantee 0.00e+00 baseline jitter!
    s0_all = eval_s4(list(range(M_PAIRS)))

    results = {}
    for mode, pids in (("random_pairs", rand_pids), ("min_wnorm_pairs", best_pids)):
        G_sel = [t for j in pids for t in (G_pos[j], G_neg[j])]
        results[mode] = {"selected_pairs": pids}
        for view, stacked in (("single_depth", False), ("stacked_4loop", True)):
            Km = get_K(pids, stacked=stacked)
            w, leak, wn = solve_contrast(Km, v)
            vres = {"leak": round(leak, 6), "wnorm": round(wn, 4)}

            for sname, A_true in scenarios.items():
                D_true = float(v @ A_true)
                restore()
                with torch.no_grad():
                    delta = torch.zeros_like(G_sel[0], device=DEVICE)
                    for k in range(len(A_true)):
                        delta.add_(float(A_true[k]) * eta * G_sel[k].to(DEVICE))
                    pos = 0
                    for prm in active:
                        n = prm.numel(); prm.add_(delta[pos : pos + n].view_as(prm)); pos += n
                ds = eval_s4(pids) - s0_all[pids]
                ds_v = ds.reshape(-1) if stacked else ds[:, 3]
                D_hat = float((w @ ds_v) / eta)
                vres[sname] = {"D_true": round(D_true, 4), "D_hat": round(D_hat, 5), "abs_err": round(abs(D_hat - D_true), 5)}

            # 4-step iterative RL on opposite_sign_D01
            A_op = scenarios["opposite_sign_D01"]
            restore()
            for _ in range(4):
                loss = 0.0
                for k, j in enumerate(pids):
                    loss = loss - float(A_op[2 * k]) * seq_lp_4loops(model, tok, pairs[j]["prompt"], pairs[j]["c_pos"])[3]
                    loss = loss - float(A_op[2 * k + 1]) * seq_lp_4loops(model, tok, pairs[j]["prompt"], pairs[j]["c_neg"])[3]
                gs = torch.autograd.grad(loss, active)
                with torch.no_grad():
                    for p, g in zip(active, gs):
                        p.sub_((eta / 4.0) * g)
            ds = eval_s4(pids) - s0_all[pids]
            D_hat4 = float((w @ (ds.reshape(-1) if stacked else ds[:, 3])) / eta)
            vres["multistep_4_opp_sign"] = {"D_true": 0.1, "D_hat": round(D_hat4, 5), "abs_err": round(abs(D_hat4 - 0.1), 5)}

            # AdamW 1-step on positive_proc_D05 with Diagonal-Preconditioned K_adamw!
            A_pos = scenarios["positive_proc_D05"]
            restore()
            opt = torch.optim.AdamW(active, lr=1e-6, weight_decay=0.0)
            loss = 0.0
            for k, j in enumerate(pids):
                loss = loss - float(A_pos[2 * k]) * seq_lp_4loops(model, tok, pairs[j]["prompt"], pairs[j]["c_pos"])[3]
                loss = loss - float(A_pos[2 * k + 1]) * seq_lp_4loops(model, tok, pairs[j]["prompt"], pairs[j]["c_neg"])[3]
            opt.zero_grad(); loss.backward(); opt.step(); del opt
            ds = eval_s4(pids) - s0_all[pids]
            ds_v = ds.reshape(-1) if stacked else ds[:, 3]
            # Diagonal-preconditioned kernel K_aw = (Q / |g_tot|) G^T
            g_tot = torch.zeros_like(G_sel[0], device=DEVICE)
            for k in range(len(A_pos)):
                g_tot.add_(float(A_pos[k]) * G_sel[k].to(DEVICE))
            inv_d = 1.0 / g_tot.abs().clamp_min(1e-8)
            G_sel_gpu = torch.stack(G_sel).to(DEVICE)  # [8, P]
            rows_q = [Q_all[j][r] for j in pids for r in ([0, 1, 2, 3] if stacked else [3])]
            K_aw = np.zeros((len(rows_q), len(G_sel)), dtype=np.float64)
            for ri, qr in enumerate(rows_q):
                K_aw[ri, :] = (G_sel_gpu @ (qr.to(DEVICE) * inv_d)).double().cpu().numpy()
            del G_sel_gpu
            w_aw, _, _ = solve_contrast(K_aw, v)
            D_hat_aw = float((w_aw @ ds_v) / 1e-6)
            vres["adamw_precond_pos_proc"] = {"D_true": 0.5, "D_hat": round(D_hat_aw, 5), "abs_err": round(abs(D_hat_aw - 0.5), 5)}
            restore()

            results[mode][view] = vres
            print(
                f"[Ouro-1.4B K^Tw=v | {mode:15s} | {view:13s}] leak={vres['leak']:.5f} ||w*||={vres['wnorm']:.4f} | "
                f"PureOut(0)={vres['pure_outcome_D0']['D_hat']:+.4f} | Pos(0.5)={vres['positive_proc_D05']['D_hat']:+.4f} | "
                f"Opp(0.1)={vres['opposite_sign_D01']['D_hat']:+.4f} | 4step(0.1)={vres['multistep_4_opp_sign']['D_hat']:+.4f} | "
                f"AdamW_pre(0.5)={vres['adamw_precond_pos_proc']['D_hat']:+.4f}",
                flush=True,
            )

    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    out = {"elapsed_s": round(time.time() - t0, 1), "peak_vram_gb": round(peak_gb, 2), "results": results}
    (OUT_DIR / "contrast_zenith_ouro_exact.json").write_text(json.dumps(out, indent=2))
    print(f"CONTRAST_ZENITH_COMPLETE peak_vram={peak_gb:.2f}GB elapsed={out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

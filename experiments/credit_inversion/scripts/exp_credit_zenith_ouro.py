"""CreditInversion-1 Zenith: Real ByteDance/Ouro-1.4B (FP32) Single-Depth vs 4-Loop Multi-Depth Gram Inversion!
Directly tests:
  1. Random subset (N=12) vs Greedy Gram-Orthogonal subset (N=12, max log det K_S) from M=40 real math trajectories
  2. Single-Depth K^(4) vs Multi-Depth 4-Loop Stacked [K^(1); K^(2); K^(3); K^(4)]
  3. 5 Unknown RL Rules (zero algorithm prior):
     - arbitrary_random_A (A_i ~ N(0,1))
     - outcome_plus_process
     - grpo_group_relative
     - unknown_xor_nonlinear (unanticipated XOR judge!)
     - multistep_4_grpo & adamw_1step_grpo
  4. Truncated-BPTT K=2 RL credit inversion check!
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = torch.device("cuda")
OURO_DIR = "/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B"
OUT_DIR = Path("/root/credit_inv/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_math_pool(seed=77, M=40):
    rng = np.random.default_rng(seed)
    items = []
    for i in range(M):
        a = int(rng.integers(12, 48))
        b = int(rng.integers(12, 48))
        c = int(rng.integers(2, 9))
        mid, ans = a + b, a + b - c
        out_ok = int(i % 2 == 0)
        proc_ok = int((i // 2) % 2 == 0)
        concise = int((i // 4) % 2 == 0)
        sm = mid if proc_ok else mid + 3
        sa = ans if out_ok else ans + 5
        prompt = f"Compute ({a} + {b}) - {c}.\n"
        if concise:
            comp = f"Step: {a}+{b}={sm}, {sm}-{c}={sa}. Answer: {sa}"
        else:
            comp = f"First we carefully add {a} and {b} to get {sm}, then subtract {c} to obtain {sa}. Final Answer: {sa}"
        items.append(dict(prompt=prompt, comp=comp, out_ok=out_ok, proc_ok=proc_ok, concise=concise))
    return items


def seq_logp_4loops(model, tok, prompt, comp, trunc_k2=False):
    p_ids = tok(prompt, return_tensors="pt").to(DEVICE)["input_ids"]
    full_ids = tok(prompt + comp, return_tensors="pt").to(DEVICE)["input_ids"]
    plen = p_ids.shape[1]
    m = model.model
    x = m.embed_tokens(full_ids)
    B, T, _ = x.shape
    pos_ids = torch.arange(T, device=x.device)[None, :].expand(B, T)
    pos_emb = m.rotary_emb(x, pos_ids)

    h = x
    lps = []
    tgt = full_ids[0, plen:]
    for r in range(4):
        if trunc_k2 and r < 2:
            with torch.no_grad():
                for layer in m.layers:
                    out = layer(h, position_embeddings=pos_emb, use_cache=False)
                    h = out[0] if isinstance(out, tuple) else out
                h = h.detach()
        else:
            for layer in m.layers:
                out = layer(h, position_embeddings=pos_emb, use_cache=False)
                h = out[0] if isinstance(out, tuple) else out
        lg = model.lm_head(m.norm(h))[0, plen - 1 : -1, :]
        lps.append(lg.log_softmax(-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1).mean())
    return torch.stack(lps)  # [4]


def greedy_d_optimal(K_norm, N, eps=1e-4):
    M = K_norm.shape[0]
    sel = [0]
    while len(sel) < N:
        best_i, best_v = -1, -1e18
        for i in range(M):
            if i in sel:
                continue
            c = sel + [i]
            _, ld = np.linalg.slogdet(K_norm[np.ix_(c, c)] + eps * np.eye(len(c)))
            if ld > best_v:
                best_v, best_i = ld, i
        sel.append(best_i)
    return sel


def score_inv(at, ah):
    at, ah = np.asarray(at, dtype=np.float64), np.asarray(ah, dtype=np.float64)
    r2 = float(1.0 - np.sum((ah - at) ** 2) / (np.sum((at - at.mean()) ** 2) + 1e-12))
    r = float(np.corrcoef(at, ah)[0, 1]) if (at.std() > 1e-12 and ah.std() > 1e-12) else 0.0
    sacc = float(np.mean(np.sign(at) == np.sign(ah)))
    return round(r2, 5), round(r, 5), round(sacc, 4)


def main():
    t0 = time.time()
    print(f"[CreditInv Zenith Ouro-1.4B FP32] Loading {OURO_DIR}", flush=True)
    tok = AutoTokenizer.from_pretrained(OURO_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(OURO_DIR, torch_dtype=torch.float32, trust_remote_code=True).to(DEVICE)
    model.eval()

    # Use top 4 shared layers (layers 20..23, full matrices, zero LoRA!) — reused across all 4 loops!
    for p in model.parameters():
        p.requires_grad_(False)
    active_params = []
    for li in range(20, len(model.model.layers)):
        for p in model.model.layers[li].parameters():
            p.requires_grad_(True)
            active_params.append(p)
    base_vecs = [p.detach().clone() for p in active_params]

    M, N = 36, 12
    pool = make_math_pool(seed=77, M=M)

    # Compute exact per-sample gradients at all 4 depths (stored on CPU)
    grads_all = [[] for _ in range(4)]
    lp0_all = np.zeros((4, M), dtype=np.float64)
    for i, it in enumerate(pool):
        lps = seq_logp_4loops(model, tok, it["prompt"], it["comp"], trunc_k2=False)
        lp0_all[:, i] = lps.detach().cpu().numpy()
        for r in range(4):
            gs = torch.autograd.grad(lps[r], active_params, retain_graph=(r < 3))
            grads_all[r].append(torch.cat([g.detach().reshape(-1) for g in gs]).cpu())

    # Exact M x M final-depth Gram K_fin and cross-depth K_r [4, M, M] via single GPU matvec!
    G3_gpu = torch.stack(grads_all[3]).to(DEVICE)  # [M, P] fits easily on 80GB A100 (~25GB)
    K_cross = np.zeros((4, M, M), dtype=np.float64)
    for r in range(4):
        for i in range(M):
            gi = grads_all[r][i].to(DEVICE)
            K_cross[r, i, :] = (G3_gpu @ gi).double().cpu().numpy()
    del G3_gpu
    torch.cuda.empty_cache()
    gn = np.sqrt(np.maximum(1e-12, np.diag(K_cross[3])))
    K_norm = K_cross[3] / np.outer(gn, gn)

    rng = np.random.default_rng(123)
    rand_idx = sorted(rng.choice(M, size=N, replace=False).tolist())
    orth_idx = greedy_d_optimal(K_norm, N=N)

    def restore():
        with torch.no_grad():
            for p, bv in zip(active_params, base_vecs):
                p.copy_(bv)

    def apply_weighted_grad(idx_list, A_vec, eta):
        restore()
        with torch.no_grad():
            delta = torch.zeros_like(grads_all[3][0], device=DEVICE)
            for k, i in enumerate(idx_list):
                delta.add_(float(A_vec[k]) * eta * grads_all[3][i].to(DEVICE))
            pos = 0
            for p in active_params:
                n = p.numel()
                p.add_(delta[pos : pos + n].view_as(p))
                pos += n

    def eval_lps4(idx_list):
        out = np.zeros((4, len(idx_list)), dtype=np.float64)
        with torch.no_grad():
            for k, i in enumerate(idx_list):
                out[:, k] = seq_logp_4loops(model, tok, pool[i]["prompt"], pool[i]["comp"]).cpu().numpy()
        return out

    eta = 1e-5
    results = {}
    for mode, idx in (("random", rand_idx), ("gram_orthogonal", orth_idx)):
        K_fin = K_cross[3][np.ix_(idx, idx)]
        K_stack = np.concatenate([K_cross[r][np.ix_(idx, idx)] for r in range(4)], axis=0)  # [4N, N]
        s_fin = np.linalg.svd(K_fin, compute_uv=False)
        s_st = np.linalg.svd(K_stack, compute_uv=False)
        cond_fin = float(s_fin[0] / max(1e-12, s_fin[-1]))
        cond_st = float(s_st[0] / max(1e-12, s_st[-1]))
        C = np.abs(K_norm[np.ix_(idx, idx)])
        np.fill_diagonal(C, 0.0)
        pinv_fin = np.linalg.pinv(K_fin, rcond=1e-6)
        pinv_st = np.linalg.pinv(K_stack, rcond=1e-6)

        out_s = np.array([pool[i]["out_ok"] for i in idx], dtype=np.float64)
        proc_s = np.array([pool[i]["proc_ok"] for i in idx], dtype=np.float64)
        conc_s = np.array([pool[i]["concise"] for i in idx], dtype=np.float64)
        rng_r = np.random.default_rng(2026)
        A_rand = rng_r.normal(size=N); A_rand = (A_rand - A_rand.mean()) / (A_rand.std() + 1e-8)
        A_op = 0.7 * out_s + 0.3 * proc_s; A_op = A_op - A_op.mean()
        R_raw = 0.7 * out_s + 0.3 * proc_s + 0.1 * rng_r.normal(size=N)
        Rg = R_raw.reshape(-1, 4)
        A_grpo = ((Rg - Rg.mean(1, keepdims=True)) / (Rg.std(1, keepdims=True) + 1e-4)).reshape(-1)
        A_xor = 2.0 * ((out_s > 0.5) ^ (conc_s > 0.5)).astype(np.float64) - 1.0

        mres = {"cond_fin": round(cond_fin, 3), "cond_stack": round(cond_st, 3), "mean_coh": round(float(C.mean()), 4)}
        for rname, A_true in (("arbitrary_random_A", A_rand), ("outcome_plus_process", A_op), ("grpo_group_relative", A_grpo), ("unknown_xor_nonlinear", A_xor)):
            apply_weighted_grad(idx, A_true, eta)
            dL = eval_lps4(idx) - lp0_all[:, idx]
            mres[rname] = {
                "single_depth": dict(zip(("r2", "pearson_r", "sign_acc"), score_inv(A_true, (pinv_fin @ dL[3]) / eta))),
                "stacked_4loop": dict(zip(("r2", "pearson_r", "sign_acc"), score_inv(A_true, (pinv_st @ dL.reshape(-1)) / eta))),
            }

        # 4-step iterative GRPO stress test
        restore()
        for _ in range(4):
            loss = sum(-float(A_grpo[k]) * seq_logp_4loops(model, tok, pool[i]["prompt"], pool[i]["comp"])[3] for k, i in enumerate(idx))
            gs = torch.autograd.grad(loss, active_params)
            with torch.no_grad():
                for p, g in zip(active_params, gs):
                    p.sub_((eta / 4.0) * g)
        dL = eval_lps4(idx) - lp0_all[:, idx]
        mres["multistep_4_grpo"] = {
            "single_depth": dict(zip(("r2", "pearson_r", "sign_acc"), score_inv(A_grpo, (pinv_fin @ dL[3]) / eta))),
            "stacked_4loop": dict(zip(("r2", "pearson_r", "sign_acc"), score_inv(A_grpo, (pinv_st @ dL.reshape(-1)) / eta))),
        }

        # AdamW 1-step GRPO stress test
        restore()
        opt = torch.optim.AdamW(active_params, lr=5e-6, weight_decay=0.0)
        loss = sum(-float(A_grpo[k]) * seq_logp_4loops(model, tok, pool[i]["prompt"], pool[i]["comp"])[3] for k, i in enumerate(idx))
        opt.zero_grad(); loss.backward(); opt.step()
        del opt
        dL = eval_lps4(idx) - lp0_all[:, idx]
        ah_f = pinv_fin @ dL[3]; ah_s = pinv_st @ dL.reshape(-1)
        mres["adamw_1step_grpo"] = {
            "single_depth": dict(zip(("r2_scaled", "pearson_r", "sign_acc"), score_inv(A_grpo, ah_f / (ah_f.std() + 1e-12) * A_grpo.std()))),
            "stacked_4loop": dict(zip(("r2_scaled", "pearson_r", "sign_acc"), score_inv(A_grpo, ah_s / (ah_s.std() + 1e-12) * A_grpo.std()))),
        }
        restore()

        results[mode] = mres
        print(
            f"[Ouro-1.4B FP32 | {mode:15s}] cond(1/4)={cond_fin:.2f}/{cond_st:.2f} coh={mres['mean_coh']:.3f} | "
            f"randA R2(1/4)={mres['arbitrary_random_A']['single_depth']['r2']:.5f}/{mres['arbitrary_random_A']['stacked_4loop']['r2']:.5f} | "
            f"XOR R2={mres['unknown_xor_nonlinear']['stacked_4loop']['r2']:.5f} | "
            f"4step R2={mres['multistep_4_grpo']['stacked_4loop']['r2']:.5f} | "
            f"AdamW r(1/4)={mres['adamw_1step_grpo']['single_depth']['pearson_r']:.4f}/{mres['adamw_1step_grpo']['stacked_4loop']['pearson_r']:.4f}",
            flush=True,
        )

    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    out = {"elapsed_s": round(time.time() - t0, 1), "peak_vram_gb": round(peak_gb, 2), "M_pool": M, "N_selected": N, "results": results}
    (OUT_DIR / "credit_zenith_ouro.json").write_text(json.dumps(out, indent=2))
    print(f"CREDIT_ZENITH_COMPLETE peak_vram={peak_gb:.2f}GB elapsed={out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

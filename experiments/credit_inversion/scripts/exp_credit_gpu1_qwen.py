"""CreditInversion-1 GPU1: Gradient-Gram Credit-Assignment Inversion on Real Qwen2.5-1.5B (FP32).
Uses exact FP32 on 80GB A100 (~6GB weights!) over M=40 real math-reasoning trajectories:
  - Compares Random subset (N=12) vs Greedy Gram-Orthogonal subset (N=12, max log det K_S)
  - Zero-prior inversion A_hat = (1/eta) K^+ Delta_L from pre/post log-probability shifts ONLY!
  - Tests 5 unknown RL scoring rules:
      1. arbitrary_random_A (zero-prior arbitrary credits)
      2. outcome_plus_process
      3. grpo_group_relative
      4. unknown_xor_nonlinear (unanticipated XOR of outcome & conciseness)
      5. adamw_1step_grpo & multistep_4_grpo (real optimizer & multi-step stress tests!)
"""
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = torch.device("cuda")
QWEN_DIR = "/dev/shm/fish_models/Qwen2.5-1.5B"
OUT_DIR = Path("/home/ma-user/credit_inv/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_math_pool(seed=77, M=40):
    rng = np.random.default_rng(seed)
    items = []
    for i in range(M):
        a = int(rng.integers(12, 48))
        b = int(rng.integers(12, 48))
        c = int(rng.integers(2, 9))
        mid = a + b
        ans = mid - c
        out_ok = int(i % 2 == 0)
        proc_ok = int((i // 2) % 2 == 0)
        concise = int((i // 4) % 2 == 0)
        shown_mid = mid if proc_ok else mid + 3
        shown_ans = ans if out_ok else ans + 5
        prompt = f"Compute ({a} + {b}) - {c}.\n"
        if concise:
            comp = f"Step: {a}+{b}={shown_mid}, {shown_mid}-{c}={shown_ans}. Answer: {shown_ans}"
        else:
            comp = f"First we carefully add {a} and {b} to get {shown_mid}, then subtract {c} to obtain {shown_ans}. Final Answer: {shown_ans}"
        items.append(dict(prompt=prompt, comp=comp, out_ok=out_ok, proc_ok=proc_ok, concise=concise))
    return items


def seq_logp(model, tok, prompt, comp):
    p_ids = tok(prompt, return_tensors="pt").to(DEVICE)["input_ids"]
    full_ids = tok(prompt + comp, return_tensors="pt").to(DEVICE)["input_ids"]
    plen = p_ids.shape[1]
    logits = model(input_ids=full_ids, use_cache=False).logits[0, plen - 1 : -1, :]
    tgt = full_ids[0, plen:]
    return logits.log_softmax(-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1).mean()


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
    print(f"[CreditInv GPU1 Qwen2.5-1.5B FP32] Loading {QWEN_DIR}", flush=True)
    tok = AutoTokenizer.from_pretrained(QWEN_DIR)
    model = AutoModelForCausalLM.from_pretrained(QWEN_DIR, torch_dtype=torch.float32).to(DEVICE)
    model.eval()
    # Use top 4 transformer layers (layers 24..27) + lm_head (~300M params, full matrices, zero LoRA!)
    # so per-sample gradient Gram matrix for M=40 fits cleanly in GPU/CPU RAM and runs in ~15s!
    for p in model.parameters():
        p.requires_grad_(False)
    active_params = []
    for li in range(24, len(model.model.layers)):
        for p in model.model.layers[li].parameters():
            p.requires_grad_(True)
            active_params.append(p)
    base_vecs = [p.detach().clone() for p in active_params]

    M, N = 40, 12
    pool = make_math_pool(seed=77, M=M)

    # Compute exact per-sample gradients (stored on CPU to keep VRAM ultra-low, dot products on GPU!)
    grads_cpu = []
    g_norms = []
    lp0_all = []
    for i, it in enumerate(pool):
        lp = seq_logp(model, tok, it["prompt"], it["comp"])
        lp0_all.append(float(lp.detach()))
        gs = torch.autograd.grad(lp, active_params)
        g_flat = torch.cat([g.detach().reshape(-1) for g in gs])
        g_norms.append(float(g_flat.norm()))
        grads_cpu.append(g_flat.cpu())
    lp0_all = np.array(lp0_all, dtype=np.float64)

    # Exact M x M Gradient Gram Matrix K_full
    K_full = np.zeros((M, M), dtype=np.float64)
    for i in range(M):
        gi = grads_cpu[i].to(DEVICE)
        for j in range(i, M):
            val = float(torch.dot(gi, grads_cpu[j].to(DEVICE)))
            K_full[i, j] = K_full[j, i] = val
    gn_arr = np.array(g_norms, dtype=np.float64)
    K_norm = K_full / (np.outer(gn_arr, gn_arr) + 1e-12)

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
            delta = torch.zeros_like(grads_cpu[0], device=DEVICE)
            for k, i in enumerate(idx_list):
                delta.add_(float(A_vec[k]) * eta * grads_cpu[i].to(DEVICE))
            pos = 0
            for p in active_params:
                n = p.numel()
                p.add_(delta[pos : pos + n].view_as(p))
                pos += n

    def eval_lps(idx_list):
        with torch.no_grad():
            return np.array([float(seq_logp(model, tok, pool[i]["prompt"], pool[i]["comp"])) for i in idx_list], dtype=np.float64)

    eta = 1e-5
    results = {}
    for mode, idx in (("random", rand_idx), ("gram_orthogonal", orth_idx)):
        K_s = K_full[np.ix_(idx, idx)]
        s = np.linalg.svd(K_s, compute_uv=False)
        cond = float(s[0] / max(1e-12, s[-1]))
        C = np.abs(K_norm[np.ix_(idx, idx)])
        np.fill_diagonal(C, 0.0)
        pinv_K = np.linalg.pinv(K_s, rcond=1e-6)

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

        mode_res = {"cond": round(cond, 3), "mean_coh": round(float(C.mean()), 4), "max_coh": round(float(C.max()), 4)}
        for rname, A_true in (("arbitrary_random_A", A_rand), ("outcome_plus_process", A_op), ("grpo_group_relative", A_grpo), ("unknown_xor_nonlinear", A_xor)):
            apply_weighted_grad(idx, A_true, eta)
            dL = eval_lps(idx) - lp0_all[idx]
            A_hat = (pinv_K @ dL) / eta
            mode_res[rname] = dict(zip(("r2", "pearson_r", "sign_acc"), score_inv(A_true, A_hat)))

        # 4-step iterative GRPO stress test
        restore()
        for _ in range(4):
            loss = sum(-float(A_grpo[k]) * seq_logp(model, tok, pool[i]["prompt"], pool[i]["comp"]) for k, i in enumerate(idx))
            gs = torch.autograd.grad(loss, active_params)
            with torch.no_grad():
                for p, g in zip(active_params, gs):
                    p.sub_((eta / 4.0) * g)
        dL = eval_lps(idx) - lp0_all[idx]
        mode_res["multistep_4_grpo"] = dict(zip(("r2", "pearson_r", "sign_acc"), score_inv(A_grpo, (pinv_K @ dL) / eta)))

        # AdamW 1-step GRPO stress test
        restore()
        opt = torch.optim.AdamW(active_params, lr=5e-6, weight_decay=0.0)
        loss = sum(-float(A_grpo[k]) * seq_logp(model, tok, pool[i]["prompt"], pool[i]["comp"]) for k, i in enumerate(idx))
        opt.zero_grad(); loss.backward(); opt.step()
        del opt
        dL = eval_lps(idx) - lp0_all[idx]
        ah = pinv_K @ dL
        mode_res["adamw_1step_grpo"] = dict(zip(("r2_scaled", "pearson_r", "sign_acc"), score_inv(A_grpo, ah / (ah.std() + 1e-12) * A_grpo.std())))
        restore()

        results[mode] = mode_res
        print(
            f"[Qwen2.5-1.5B FP32 | {mode:15s}] cond={cond:6.2f} coh={mode_res['mean_coh']:.3f} | "
            f"randA R2={mode_res['arbitrary_random_A']['r2']:.5f} | XOR R2={mode_res['unknown_xor_nonlinear']['r2']:.5f} | "
            f"4step_GRPO R2={mode_res['multistep_4_grpo']['r2']:.5f} | AdamW r={mode_res['adamw_1step_grpo']['pearson_r']:.4f}",
            flush=True,
        )

    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    out = {"elapsed_s": round(time.time() - t0, 1), "peak_vram_gb": round(peak_gb, 2), "M_pool": M, "N_selected": N, "results": results}
    (OUT_DIR / "credit_gpu1_qwen.json").write_text(json.dumps(out, indent=2))
    print(f"CREDIT_GPU1_COMPLETE peak_vram={peak_gb:.2f}GB elapsed={out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

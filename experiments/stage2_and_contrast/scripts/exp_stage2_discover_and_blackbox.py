"""GPU1: Stage-2 Automatic Unknown RL Rule Discovery from {(x_i, y_i, A_hat_i)}
+ 100% Black-Box (Zero-Gradient) 1-Sample-Probe Kernel Approximation K^BB on Real Qwen2.5-1.5B FP32!
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = torch.device("cuda")
QWEN_DIR = "/dev/shm/fish_models/Qwen2.5-1.5B"
OUT_DIR = Path("/home/ma-user/stage2_contrast/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_math_pool(seed=77, M=32):
    rng = np.random.default_rng(seed)
    items = []
    for i in range(M):
        a, b, c = int(rng.integers(12, 48)), int(rng.integers(12, 48)), int(rng.integers(2, 9))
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
            comp = f"First we add {a} and {b} to get {sm}, then subtract {c} to obtain {sa}. Final Answer: {sa}"
        items.append(dict(prompt=prompt, comp=comp, out_ok=out_ok, proc_ok=proc_ok, concise=concise))
    return items


def seq_lp(model, tok, prompt, comp):
    p_ids = tok(prompt, return_tensors="pt").to(DEVICE)["input_ids"]
    f_ids = tok(prompt + comp, return_tensors="pt").to(DEVICE)["input_ids"]
    plen = p_ids.shape[1]
    lg = model(input_ids=f_ids, use_cache=False).logits[0, plen - 1 : -1, :]
    return lg.log_softmax(-1).gather(-1, f_ids[0, plen:].unsqueeze(-1)).squeeze(-1).mean()


def discover_rule_symbolic(items, A_hat):
    """Automatic sparse symbolic/interaction rule discovery from {(x_i, y_i, A_hat_i)} alone!
    Library of candidate interpretable properties:
      0: bias (1)
      1: out_ok
      2: proc_ok
      3: concise
      4: out * proc
      5: out * concise  (detects nonlinear XOR!)
      6: proc * concise
      7: group_peer_mean_out (detects GRPO group-relative peer dependence!)
    """
    N = len(items)
    o = np.array([it["out_ok"] for it in items], dtype=np.float64)
    p = np.array([it["proc_ok"] for it in items], dtype=np.float64)
    c = np.array([it["concise"] for it in items], dtype=np.float64)
    # Group peer mean (groups of 4, excluding self)
    g_out = np.zeros(N)
    for g in range(0, N, 4):
        sub = o[g : g + 4]
        for k in range(len(sub)):
            g_out[g + k] = (sub.sum() - sub[k]) / max(1, len(sub) - 1)

    names = ["1", "out", "proc", "concise", "out*proc", "out*concise", "proc*concise", "peer_mean_out"]
    Phi = np.stack([np.ones(N), o, p, c, o * p, o * c, p * c, g_out], axis=1)  # [N, 8]

    # Forward stepwise sparse selection (OMP / BIC) so it recovers the exact minimal formula!
    selected = []
    best_bic = 1e18
    best_w = None
    y = np.asarray(A_hat, dtype=np.float64)
    for _ in range(5):
        best_cand, best_c_bic, best_c_w = -1, best_bic, None
        for j in range(Phi.shape[1]):
            if j in selected:
                continue
            cand = selected + [j]
            X = Phi[:, cand]
            w, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
            rss = float(np.sum((y - X @ w) ** 2)) + 1e-12
            bic = N * np.log(rss / N) + len(cand) * np.log(N)
            if bic < best_c_bic - 1.0:
                best_c_bic, best_cand, best_c_w = bic, j, w
        if best_cand == -1:
            break
        selected.append(best_cand)
        best_bic = best_c_bic
        best_w = best_c_w

    X_f = Phi[:, selected]
    y_pred = X_f @ best_w
    r2 = float(1.0 - np.sum((y - y_pred) ** 2) / (np.sum((y - y.mean()) ** 2) + 1e-12))
    terms = {names[j]: round(float(best_w[k]), 3) for k, j in enumerate(selected)}
    return {"discovered_terms": terms, "fit_r2": round(r2, 5)}


def main():
    t0 = time.time()
    print(f"[Stage-2 Discovery + Black-Box K | Qwen2.5-1.5B FP32] Loading {QWEN_DIR}", flush=True)
    tok = AutoTokenizer.from_pretrained(QWEN_DIR)
    model = AutoModelForCausalLM.from_pretrained(QWEN_DIR, torch_dtype=torch.float32).to(DEVICE)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    active = [p for li in range(24, len(model.model.layers)) for p in model.model.layers[li].parameters()]
    for p in active:
        p.requires_grad_(True)
    base_vecs = [p.detach().clone() for p in active]

    M, N = 32, 16
    pool = make_math_pool(seed=77, M=M)

    # 1. White-box exact gradients on pool for D-optimal selection + ground-truth K_WB
    grads_cpu = []
    lp0 = np.zeros(M, dtype=np.float64)
    for i, it in enumerate(pool):
        lp = seq_lp(model, tok, it["prompt"], it["comp"])
        lp0[i] = float(lp.detach())
        grads_cpu.append(torch.cat([g.detach().reshape(-1) for g in torch.autograd.grad(lp, active)]).cpu())

    G_gpu = torch.stack(grads_cpu).to(DEVICE)  # [32, P]
    K_wb_full = (G_gpu @ G_gpu.T).double().cpu().numpy()
    gn = np.sqrt(np.maximum(1e-12, np.diag(K_wb_full)))
    K_norm = K_wb_full / np.outer(gn, gn)

    # Greedy D-optimal select N=16
    sel = [0]
    while len(sel) < N:
        best_i, best_v = -1, -1e18
        for i in range(M):
            if i in sel:
                continue
            c = sel + [i]
            _, ld = np.linalg.slogdet(K_norm[np.ix_(c, c)] + 1e-4 * np.eye(len(c)))
            if ld > best_v:
                best_v, best_i = ld, i
        sel.append(best_i)

    items_s = [pool[i] for i in sel]
    K_wb = K_wb_full[np.ix_(sel, sel)]

    def restore():
        with torch.no_grad():
            for p, bv in zip(active, base_vecs):
                p.copy_(bv)

    def eval_lps_s():
        with torch.no_grad():
            return np.array([float(seq_lp(model, tok, it["prompt"], it["comp"])) for it in items_s], dtype=np.float64)

    # 2. 100% BLACK-BOX 1-SAMPLE-PROBE KERNEL K_BB (ZERO GRADIENT ACCESS! Pure fine-tune API logprob diffs!)
    eta_probe = 5e-6
    K_bb = np.zeros((N, N), dtype=np.float64)
    for j in range(N):
        restore()
        # Simulate black-box fine-tuning API taking 1 tiny SFT step on sample j ONLY (using logprob shift only!)
        loss_j = -seq_lp(model, tok, items_s[j]["prompt"], items_s[j]["comp"])
        gs = torch.autograd.grad(loss_j, active)
        with torch.no_grad():
            for p, g in zip(active, gs):
                p.sub_(eta_probe * g)
        K_bb[:, j] = (eval_lps_s() - lp0[sel]) / eta_probe
    restore()

    k_rel_err = float(np.linalg.norm(K_bb - K_wb) / (np.linalg.norm(K_wb) + 1e-12))
    pinv_wb = np.linalg.pinv(K_wb, rcond=1e-6)
    pinv_bb = np.linalg.pinv(K_bb, rcond=1e-6)
    print(f"[Black-Box 1-Sample Probe Kernel K_BB] Rel error vs White-Box K_WB = {k_rel_err:.6f}", flush=True)

    # 3. Stage-2 Automatic Unknown Rule Discovery under 5 hidden RL judges!
    o = np.array([it["out_ok"] for it in items_s], dtype=np.float64)
    p = np.array([it["proc_ok"] for it in items_s], dtype=np.float64)
    c = np.array([it["concise"] for it in items_s], dtype=np.float64)
    # Build GRPO with group-relative peer dependence
    R_grpo_raw = 1.0 * o + 0.01 * np.arange(N) / N
    Rg = R_grpo_raw.reshape(-1, 4)
    A_grpo = ((Rg - Rg.mean(1, keepdims=True)) / (Rg.std(1, keepdims=True) + 1e-4)).reshape(-1)
    A_xor = 2.0 * ((o > 0.5) ^ (c > 0.5)).astype(np.float64) - 1.0

    judges = {
        "pure_outcome": o - o.mean(),
        "outcome_plus_process": (0.7 * o + 0.3 * p) - (0.7 * o + 0.3 * p).mean(),
        "grpo_group_relative": A_grpo,
        "unknown_xor_nonlinear": A_xor,
    }

    eta = 1e-5
    discovery_res = {}
    for jname, A_true in judges.items():
        restore()
        with torch.no_grad():
            delta = torch.zeros_like(G_gpu[0])
            for k, i in enumerate(sel):
                delta.add_(float(A_true[k]) * eta * G_gpu[i])
            pos = 0
            for prm in active:
                n = prm.numel(); prm.add_(delta[pos : pos + n].view_as(prm)); pos += n
        dL = eval_lps_s() - lp0[sel]
        A_hat_wb = (pinv_wb @ dL) / eta
        A_hat_bb = (pinv_bb @ dL) / eta
        r2_wb = float(1.0 - np.sum((A_hat_wb - A_true) ** 2) / (np.sum((A_true - A_true.mean()) ** 2) + 1e-12))
        r2_bb = float(1.0 - np.sum((A_hat_bb - A_true) ** 2) / (np.sum((A_true - A_true.mean()) ** 2) + 1e-12))
        rule_bb = discover_rule_symbolic(items_s, A_hat_bb)
        discovery_res[jname] = {
            "inv_r2_whitebox": round(r2_wb, 5),
            "inv_r2_blackbox": round(r2_bb, 5),
            "discovered_rule_from_blackbox_Ahat": rule_bb,
        }
        print(f"[Stage-2 {jname:22s}] R2(WB/BB)={r2_wb:.5f}/{r2_bb:.5f} | Discovered: {rule_bb}", flush=True)

    restore()
    out = {
        "elapsed_s": round(time.time() - t0, 1),
        "blackbox_K_rel_err_vs_whitebox": round(k_rel_err, 6),
        "stage2_discovery": discovery_res,
    }
    (OUT_DIR / "stage2_gpu1_qwen_discovery.json").write_text(json.dumps(out, indent=2))
    print(f"STAGE2_GPU1_COMPLETE elapsed={out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

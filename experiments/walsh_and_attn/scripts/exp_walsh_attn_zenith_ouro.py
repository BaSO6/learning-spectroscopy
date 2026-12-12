"""Zenith A100: Real ByteDance/Ouro-1.4B FP32 (allow_tf32=False, 24-layer-per-loop x 4 loops)
Part A: Walsh-Order x Loop-Depth Energy Matrix E(r, k) & Cross-Loop ||w_S*||_2 on the exact 2^3 = 8
        binary attribute math hypercube (out_ok, proc_ok, concise in {-1, +1}^3).
Part B: Exact 3x4=12 Paraphrase-Invariant Attention Head Scan (V1 phrase in D, V2 phrase moved to B,
        V3 held-out unified phrasing, V4 held-out new equation 4x5=20) across ALL 4 loops x 16 heads!
        Plus actual post-update SGD verification of t_AC vs t_BD on selected Head 丙!
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
OURO_DIR = "/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B"
OUT_DIR = Path("/root/walsh_attn/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

BITS = np.array([[x1, x2, x3] for x1 in (-1, 1) for x2 in (-1, 1) for x3 in (-1, 1)], dtype=np.float64)
SUBSETS = [(), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]
ORDERS = [len(s) for s in SUBSETS]
H_WALSH = np.zeros((8, 8), dtype=np.float64)
for si, s in enumerate(SUBSETS):
    for xi in range(8):
        v = 1.0
        for k in s:
            v *= BITS[xi, k]
        H_WALSH[si, xi] = v


def make_ouro_hypercube():
    """8 real math completions spanning (out_ok, proc_ok, concise) in {-1, +1}^3 for identical prompt."""
    prompt = "Compute (18 + 7) - 5.\n"
    items = []
    for xi in range(8):
        out_ok = BITS[xi, 0] > 0
        proc_ok = BITS[xi, 1] > 0
        concise = BITS[xi, 2] > 0
        mid = 25 if proc_ok else 24
        ans = 20 if out_ok else 19
        if concise:
            comp = f"Step: 18+7={mid}, {mid}-5={ans}. Answer: {ans}"
        else:
            comp = f"First we add 18 and 7 to obtain {mid}, then subtract 5 to get {ans}. Final Answer: {ans}"
        items.append((prompt, comp))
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
    return torch.stack(lps)  # [4]


def probe_layer23_attn_4loops(model, input_ids):
    """Runs 4 loops of Ouro and explicitly computes exact Layer-23 Attention weights [4, n_heads, T, T]
    (with full autograd support through Q/K projections!)."""
    m = model.model
    x = m.embed_tokens(input_ids)
    B, T, _ = x.shape
    pos_ids = torch.arange(T, device=x.device)[None, :].expand(B, T)
    pos_emb = m.rotary_emb(x, pos_ids)
    cos, sin = pos_emb

    def rotate_half(t):
        x1, x2 = t[..., : t.shape[-1] // 2], t[..., t.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def apply_rope(q, k, cos, sin):
        c = cos.unsqueeze(1); s = sin.unsqueeze(1)
        return (q * c) + (rotate_half(q) * s), (k * c) + (rotate_half(k) * s)

    h = x
    atts_l23 = []
    n_layers = len(m.layers)
    for _ in range(4):
        for li in range(n_layers - 1):
            out = m.layers[li](h, position_embeddings=pos_emb, use_cache=False)
            h = out[0] if isinstance(out, tuple) else out
        # Layer 23 explicit attention weights before running full layer
        l23 = m.layers[-1]
        hn = l23.input_layernorm(h)
        attn = l23.self_attn
        n_q = attn.config.num_attention_heads
        n_kv = attn.config.num_key_value_heads
        dh = attn.head_dim
        q = attn.q_proj(hn).view(B, T, n_q, dh).transpose(1, 2)
        k = attn.k_proj(hn).view(B, T, n_kv, dh).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)
        if n_kv != n_q:
            k = k.repeat_interleave(n_q // n_kv, dim=1)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(dh)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        probs = scores.masked_fill(mask, float("-inf")).softmax(-1)  # [1, n_q, T, T]
        atts_l23.append(probs[0])
        out = l23(h, position_embeddings=pos_emb, use_cache=False)
        h = out[0] if isinstance(out, tuple) else out
    return atts_l23  # list of 4 tensors [n_heads, T, T]


def main():
    t0 = time.time()
    print(f"[Walsh + V1/V2/V3 Attn | Real Ouro-1.4B FP32] Loading {OURO_DIR}", flush=True)
    tok = AutoTokenizer.from_pretrained(OURO_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(OURO_DIR, torch_dtype=torch.float32, trust_remote_code=True).to(DEVICE)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    # Active params: Layer 23 (full layer, reused across all 4 loops!) — fast & exact!
    active = list(model.model.layers[-1].parameters())
    for p in active:
        p.requires_grad_(True)
    base_vecs = [p.detach().clone() for p in active]
    P = sum(p.numel() for p in active)

    # ==========================================================================
    # PART A: Walsh-Order x Loop-Depth E(r, k) and Cross-Loop ||w_S*||_2
    # ==========================================================================
    cube = make_ouro_hypercube()
    G_all = torch.zeros(4, 8, P, device=DEVICE)
    for xi, (pr, cp) in enumerate(cube):
        lps = seq_lp_4loops(model, tok, pr, cp)
        for r in range(4):
            gs = torch.autograd.grad(lps[r], active, retain_graph=(r < 3))
            G_all[r, xi] = torch.cat([g.detach().reshape(-1) for g in gs])

    H_t = torch.tensor(H_WALSH, dtype=torch.float32, device=DEVICE)
    Gt = torch.einsum("sx,rxp->rsp", H_t, G_all)  # [4, 8, P]
    E_shares = np.zeros((4, 4))
    for r in range(4):
        n2 = Gt[r].square().sum(-1).cpu().numpy()
        by_k = np.array([n2[[i for i, o in enumerate(ORDERS) if o == k]].sum() for k in range(4)])
        E_shares[r] = by_k / max(1e-12, by_k.sum())

    W_all = np.zeros((4, 8, 8), dtype=np.float64)
    for r in range(4):
        W_all[r] = (Gt[r] @ Gt[3].T).double().cpu().numpy() / 8.0

    wnorms = np.zeros((4, 4))
    for r_max in range(4):
        W_st = W_all[: r_max + 1].reshape(-1, 8)
        pinv_W = np.linalg.pinv(W_st.T, rcond=1e-7)
        for k in range(4):
            idxs = [i for i, o in enumerate(ORDERS) if o == k]
            wnorms[r_max, k] = float(np.mean([np.linalg.norm(pinv_W[:, i]) for i in idxs]))

    print("=== [Ouro-1.4B] Walsh Energy Share E(r, k) [rows=loop 1..4, cols=order 0..3] ===", flush=True)
    for r in range(4):
        print(f"  Loop {r+1}: k0={E_shares[r,0]:.4f}  k1={E_shares[r,1]:.4f}  k2={E_shares[r,2]:.4f}  k3={E_shares[r,3]:.4f}", flush=True)
    print("=== [Ouro-1.4B] Mean ||w_S*||_2 stacking loops 1..r [cols=order 0..3] ===", flush=True)
    for r in range(4):
        print(f"  Stack 1..{r+1}: k0={wnorms[r,0]:.5f}  k1={wnorms[r,1]:.5f}  k2={wnorms[r,2]:.5f}  k3={wnorms[r,3]:.5f}", flush=True)

    # ==========================================================================
    # PART B: Exact 3x4=12 Paraphrase-Invariant Attention Head Scan (V1/V2/V3/V4)
    # ==========================================================================
    p34 = "Compute 3 * 4.\n"
    p45 = "Compute 4 * 5.\n"
    versions = {
        "V1_phrase_in_D": (p34, [
            "4 + 4 = 8, plus 4 is 12. Answer: 12",                                  # A: 3 fours, correct
            "4 + 4 = 7, plus 4 is 12. Answer: 12",                                  # B: 3 fours, wrong
            "3 + 3 = 6, doubled is 12. Answer: 12",                                 # C: 4 threes, correct
            "3 + 3 = 5, doubled is 12. Therefore, Answer: 12",                      # D: 4 threes, wrong + phrase!
        ]),
        "V2_phrase_in_B": (p34, [
            "4 + 4 = 8, plus 4 is 12. Answer: 12",
            "4 + 4 = 7, plus 4 is 12. Therefore, Answer: 12",                       # phrase moved to B!
            "3 + 3 = 6, doubled is 12. Answer: 12",
            "3 + 3 = 5, doubled is 12. Answer: 12",
        ]),
        "V3_unified_heldout": (p34, [
            "First compute 4 + 4 = 8, then add 4, finally write 12.",
            "First compute 4 + 4 = 7, then add 4, finally write 12.",
            "First compute 3 + 3 = 6, then double it, finally write 12.",
            "First compute 3 + 3 = 5, then double it, finally write 12.",
        ]),
        "V4_new_eq_4x5": (p45, [
            "First compute 5 + 5 = 10, then double it, finally write 20.",
            "First compute 5 + 5 = 9, then double it, finally write 20.",
            "First compute 4 + 4 = 8, then add 12, finally write 20.",
            "First compute 4 + 4 = 7, then add 12, finally write 20.",
        ]),
    }

    # Fixed verification probe prompt: measure Attention log-ratio from final token to step-1 token vs step-2 token
    probe_txt = "Check calculation: Step1 4+4=8; Step2 3+3=6; Final Answer:"
    probe_ids = tok(probe_txt, return_tensors="pt").to(DEVICE)["input_ids"]
    T_p = probe_ids.shape[1]
    pos_step1 = T_p // 3
    pos_step2 = (2 * T_p) // 3

    atts0 = probe_layer23_attn_4loops(model, probe_ids)
    n_heads = atts0[0].shape[0]
    S_grads = torch.zeros(4, n_heads, P, device=DEVICE)
    s0_vals = np.zeros((4, n_heads), dtype=np.float64)
    for r in range(4):
        for h in range(n_heads):
            s_rh = torch.log(atts0[r][h, -1, pos_step1].clamp_min(1e-8) / atts0[r][h, -1, pos_step2].clamp_min(1e-8))
            s0_vals[r, h] = float(s_rh.detach())
            gs = torch.autograd.grad(s_rh, active, retain_graph=True, allow_unused=True)
            S_grads[r, h] = torch.cat([(torch.zeros_like(p) if g is None else g.detach()).reshape(-1) for p, g in zip(active, gs)])

    I_map = {}
    G_map = {}
    write_ratios = {}
    for vname, (pr, comps) in versions.items():
        Gv = torch.zeros(4, P, device=DEVICE)
        for i in range(4):
            lp = seq_lp_4loops(model, tok, pr, comps[i])[3]
            Gv[i] = torch.cat([g.detach().reshape(-1) for g in torch.autograd.grad(lp, active)])
        G_map[vname] = Gv
        w_vec = Gv[0] - Gv[1] - Gv[2] + Gv[3]
        write_ratios[vname] = round(float(w_vec.norm() / Gv.norm(dim=-1).mean().clamp_min(1e-12)), 4)
        I_map[vname] = (S_grads @ w_vec).cpu().numpy()  # [4, n_heads]

    # Classify heads per loop using ONLY V1 & V2, then test on held-out V3 & V4!
    best_head = None
    best_score = -1.0
    loop_head_summary = {}
    for r in range(4):
        flips, invs, v3_ok, v4_ok = 0, 0, 0, 0
        for h in range(n_heads):
            i1, i2, i3, i4 = I_map["V1_phrase_in_D"][r, h], I_map["V2_phrase_in_B"][r, h], I_map["V3_unified_heldout"][r, h], I_map["V4_new_eq_4x5"][r, h]
            if np.sign(i1) != np.sign(i2) and max(abs(i1), abs(i2)) > 0.01:
                flips += 1
            elif np.sign(i1) == np.sign(i2) and min(abs(i1), abs(i2)) > 0.01:
                invs += 1
                if np.sign(i3) == np.sign(i1):
                    v3_ok += 1
                if np.sign(i4) == np.sign(i1):
                    v4_ok += 1
                sc = min(abs(i1), abs(i2))
                if sc > best_score:
                    best_score = sc
                    best_head = (r, h, float(i1), float(i2), float(i3), float(i4))
        loop_head_summary[f"loop_{r+1}"] = {
            "shortcut_flips_V1_V2": flips,
            "signed_invariant_V1_V2": invs,
            "heldout_V3_sign_match": v3_ok,
            "heldout_V4_new_eq_sign_match": v4_ok,
            "mean_abs_I_V3": round(float(np.mean(np.abs(I_map["V3_unified_heldout"][r]))), 4),
        }

    # Actual post-update verification on held-out V3 & V4 for the top selected Head 丙!
    actual_verif = {}
    if best_head is not None:
        br, bh = best_head[0], best_head[1]
        eta_test = 1e-5
        for vname in ("V3_unified_heldout", "V4_new_eq_4x5"):
            Gv = G_map[vname]
            ds_t = {}
            for tname, tvec in (("t_AC", [-2, 0, 2, 0]), ("t_BD", [0, -2, 0, 2])):
                with torch.no_grad():
                    for p, bv in zip(active, base_vecs):
                        p.copy_(bv)
                    delta = eta_test * (torch.tensor(tvec, dtype=torch.float32, device=DEVICE) @ Gv)
                    pos = 0
                    for p in active:
                        n = p.numel(); p.add_(delta[pos : pos + n].view_as(p)); pos += n
                    atts1 = probe_layer23_attn_4loops(model, probe_ids)
                    s1 = float(torch.log(atts1[br][bh, -1, pos_step1].clamp_min(1e-8) / atts1[br][bh, -1, pos_step2].clamp_min(1e-8)))
                    ds_t[tname] = s1 - s0_vals[br, bh]
            actual_diff = ds_t["t_AC"] - ds_t["t_BD"]
            pred_diff = -2.0 * eta_test * float(I_map[vname][br, bh])
            actual_verif[vname] = {
                "pred_diff": round(pred_diff, 7),
                "actual_diff": round(actual_diff, 7),
                "sign_match": bool(np.sign(actual_diff) == np.sign(pred_diff)),
                "rel_err": round(abs(actual_diff - pred_diff) / max(1e-12, abs(pred_diff)), 4),
            }
        with torch.no_grad():
            for p, bv in zip(active, base_vecs):
                p.copy_(bv)

    print(f"=== [Ouro-1.4B V1/V2/V3/V4] write_prereq={write_ratios} ===", flush=True)
    print(f"=== [Ouro-1.4B Loop Head Summary] {json.dumps(loop_head_summary)} ===", flush=True)
    print(f"=== [Ouro-1.4B Top Head 丙] (loop={best_head[0]+1}, head={best_head[1]}) I(V1/V2/V3/V4)={[round(x,4) for x in best_head[2:]]} | Actual={actual_verif} ===", flush=True)

    out = {
        "elapsed_s": round(time.time() - t0, 1),
        "walsh_energy_share_E_rk": [[round(float(x), 5) for x in row] for row in E_shares],
        "walsh_wnorm_stacking_rk": [[round(float(x), 6) for x in row] for row in wnorms],
        "write_prereq_ratios": write_ratios,
        "loop_head_summary": loop_head_summary,
        "top_head_C": {"loop": best_head[0] + 1, "head": best_head[1], "I_V1_V2_V3_V4": [round(x, 5) for x in best_head[2:]]} if best_head else None,
        "actual_post_update_verification": actual_verif,
    }
    (OUT_DIR / "walsh_attn_zenith_ouro.json").write_text(json.dumps(out, indent=2))
    print(f"WALSH_ATTN_ZENITH_COMPLETE elapsed={out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

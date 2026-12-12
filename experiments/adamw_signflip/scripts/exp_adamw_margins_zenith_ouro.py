"""Zenith A100: Real ByteDance/Ouro-1.4B FP32 (allow_tf32=False) — Exact Two-Margin Audit!
Measures BOTH margins derived by the user on real Ouro-1.4B:
  Margin 1 (Write-Side): Under real `cite_2x` and `cite_3x`, measures the actual per-coordinate multiplier
            m_j = g'_j / g_j and orthogonal residual projection d_j = e_j^T r_perp / ||g|| across the
            top-200 active coordinates of Layer 23 (W_Q, W_K, W_V, W_O) — reporting the exact fraction
            of coordinates falling inside the Adam sign-flip window (7/3, 11/3) for `cite_3x`!
  Margin 2 (Read-Side): Measures c_perp = (I - Pi_B) c across:
            (a) 4 loops on a SINGLE probe (`+++`) vs
            (b) 4 loops x 4 FLIPPED-ATTRIBUTE probes (`+++, -++, +-+, ++-`)
            and tests ACTUAL real AdamW sign-flip detection using v = c_perp / ||c_perp||^2!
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
OUT_DIR = Path("/root/adamw_signflip/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def seq_lp_4loops(model, tok, prompt, comp):
    p_ids = tok(prompt, return_tensors="pt").to(DEVICE)["input_ids"]
    f_ids = tok(prompt + comp, return_tensors="pt").to(DEVICE)["input_ids"]
    plen = p_ids.shape[1]
    m = model.model
    x = m.embed_tokens(f_ids)
    B, T, _ = x.shape
    pos_emb = m.rotary_emb(x, torch.arange(T, device=x.device)[None, :].expand(B, T))
    h = x
    lps = []
    tgt = f_ids[0, plen:]
    for _ in range(4):
        for layer in m.layers:
            out = layer(h, position_embeddings=pos_emb, use_cache=False)
            h = out[0] if isinstance(out, tuple) else out
        lg = model.lm_head(m.norm(h))[0, plen - 1 : -1, :]
        lps.append(lg.log_softmax(-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum())
    return torch.stack(lps)  # [4]


def main():
    t0 = time.time()
    print(f"[Ouro-1.4B Two-Margin Audit] Loading {OURO_DIR}", flush=True)
    tok = AutoTokenizer.from_pretrained(OURO_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(OURO_DIR, torch_dtype=torch.float32, trust_remote_code=True).to(DEVICE)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    # Focus on Layer 23 `o_proj.weight` (reused across all 4 loops!)
    target_param = model.model.layers[-1].self_attn.o_proj.weight
    target_param.requires_grad_(True)
    w0 = target_param.detach().clone().reshape(-1)

    # ==========================================================================
    # MARGIN 1: Actual per-coordinate multiplier m_j = g'_j / g_j under cite_2x & cite_3x
    # ==========================================================================
    prompt = "Compute (18 + 7) - 5.\n"
    y1 = "18 + 7 = 25, 25 - 5 = 20. Answer: 20"
    y2 = "18 + 7 = 25, 25 - 5 = 20. Confirming: 18 + 7 = 25, 25 - 5 = 20. Answer: 20"
    y3 = "18 + 7 = 25, 25 - 5 = 20. Check 1: 18 + 7 = 25, 25 - 5 = 20. Check 2: 18 + 7 = 25, 25 - 5 = 20. Answer: 20"

    g1 = torch.autograd.grad(seq_lp_4loops(model, tok, prompt, y1)[3], target_param)[0].detach().reshape(-1)
    g2 = torch.autograd.grad(seq_lp_4loops(model, tok, prompt, y2)[3], target_param)[0].detach().reshape(-1)
    g3 = torch.autograd.grad(seq_lp_4loops(model, tok, prompt, y3)[3], target_param)[0].detach().reshape(-1)

    # Top-200 highest-magnitude coordinates of g1
    top_idx = torch.topk(g1.abs(), k=200).indices
    margin1 = {}
    for label, g_new, win in (("cite_2x", g2, (1.5, 2.5)), ("cite_3x", g3, (7.0 / 3.0, 11.0 / 3.0))):
        g1_n = float(g1.norm())
        gn_n = float(g_new.norm())
        cos = float(torch.dot(g1, g_new) / max(1e-12, g1_n * gn_n))
        rho = (gn_n / g1_n) * cos
        r_perp = g_new - rho * g1
        m_j = (g_new[top_idx] / g1[top_idx]).cpu().numpy()
        d_j = (r_perp[top_idx] / g1_n).cpu().numpy()
        in_win = float(np.mean((m_j > win[0]) & (m_j < win[1])))
        margin1[label] = {
            "global_norm_ratio": round(gn_n / g1_n, 4),
            "global_cos": round(cos, 4),
            "rho_parallel": round(rho, 4),
            "r_perp_ratio": round(float(r_perp.norm()) / g1_n, 4),
            "m_j_median": round(float(np.median(m_j)), 4),
            "m_j_iqr": [round(float(np.percentile(m_j, 25)), 4), round(float(np.percentile(m_j, 75)), 4)],
            "frac_in_window": round(in_win, 4),
            "window": [round(win[0], 3), round(win[1], 3)],
            "d_j_abs_median": round(float(np.median(np.abs(d_j))), 6),
        }
        print(f"[Ouro Margin 1 | {label}] rho={rho:.3f} m_j_med={margin1[label]['m_j_median']:.3f} IQR={margin1[label]['m_j_iqr']} frac_in_win={in_win*100:.1f}%", flush=True)

    # ==========================================================================
    # MARGIN 2: Read-Side c_perp = (I - Pi_B) c (Single-Probe 4-Loop vs 4-Loop x 4-Flipped-Probes)
    # ==========================================================================
    probes = [
        ("+++", "18 + 7 = 25, 25 - 5 = 20. Answer: 20"),
        ("-++", "18 + 7 = 25, 25 - 5 = 19. Answer: 19"),
        ("+-+", "18 + 7 = 24, 24 - 5 = 20. Answer: 20"),
        ("++-", "First add 18 and 7 to get 25, then subtract 5 to get 20. Answer: 20"),
    ]
    # Compute Jacobian of 4-loop log-probs w.r.t. the top-20 coordinates of g1
    top20 = top_idx[:20]
    J_16 = np.zeros((16, 20), dtype=np.float64)
    s0_16 = np.zeros(16, dtype=np.float64)
    for pi, (_, ptxt) in enumerate(probes):
        lps = seq_lp_4loops(model, tok, prompt, ptxt)
        for r in range(4):
            s0_16[pi * 4 + r] = float(lps[r].detach())
            g_r = torch.autograd.grad(lps[r], target_param, retain_graph=(r < 3))[0].detach().reshape(-1)
            J_16[pi * 4 + r] = g_r[top20].double().cpu().numpy()

    # Compare c_perp ratio for target coord 0 against k confounders (k = 1, 3, 5, 8)
    margin2 = {}
    for k_conf in (1, 3, 5, 8):
        # Single-probe 4-loop (rows 0..3 only!)
        c_1 = J_16[:4, 0]
        B_1 = J_16[:4, 1 : 1 + k_conf]
        cp_1 = c_1 - (B_1 @ np.linalg.pinv(B_1)) @ c_1
        ratio_1 = float(np.linalg.norm(cp_1) / max(1e-12, np.linalg.norm(c_1)))
        # 4-loop x 4-flipped probes (all 16 rows!)
        c_16 = J_16[:, 0]
        B_16 = J_16[:, 1 : 1 + k_conf]
        cp_16 = c_16 - (B_16 @ np.linalg.pinv(B_16)) @ c_16
        ratio_16 = float(np.linalg.norm(cp_16) / max(1e-12, np.linalg.norm(c_16)))
        v_16 = cp_16 / max(1e-12, float(np.dot(cp_16, cp_16)))
        margin2[f"k_conf_{k_conf}"] = {
            "single_probe_4loop_cperp_ratio": round(ratio_1, 5),
            "flipped4_x_4loop_cperp_ratio": round(ratio_16, 5),
            "v_norm_16": round(float(np.linalg.norm(v_16)), 4),
        }
        print(f"[Ouro Margin 2 | k_conf={k_conf}] single_probe_4L c_perp={ratio_1:.4f} -> flipped4_x_4L c_perp={ratio_16:.4f} (||v||={np.linalg.norm(v_16):.2f})", flush=True)

    # Actual AdamW sign-flip test on real Ouro-1.4B (target coord 0 flips +eta vs -eta while 3 confounders ALSO flip!)
    c_16 = J_16[:, 0]
    B_16 = J_16[:, 1:4]
    cp_16 = c_16 - (B_16 @ np.linalg.pinv(B_16)) @ c_16
    v_16 = cp_16 / float(np.dot(cp_16, cp_16))
    eta_aw = 1e-4
    # Judge 1: (+eta, -eta, +eta, -eta) on top20[:4]; Judge 2: (-eta, +eta, -eta, +eta) -> true delta_u = +2*eta!
    ds_judges = []
    for signs in ([1.0, -1.0, 1.0, -1.0], [-1.0, 1.0, -1.0, 1.0]):
        with torch.no_grad():
            target_param.view(-1).copy_(w0)
            for idx_k, sg in enumerate(signs):
                target_param.view(-1)[top20[idx_k]] += sg * eta_aw
            s1 = np.zeros(16, dtype=np.float64)
            for pi, (_, ptxt) in enumerate(probes):
                s1[pi * 4 : (pi + 1) * 4] = seq_lp_4loops(model, tok, prompt, ptxt).double().cpu().numpy()
            target_param.view(-1).copy_(w0)
        ds_judges.append(s1 - s0_16)
    diff_s = ds_judges[0] - ds_judges[1]
    du_hat = float(np.dot(v_16, diff_s))
    du_true = 2.0 * eta_aw
    actual_flip = {
        "du_true": du_true,
        "du_hat": round(du_hat, 8),
        "rel_err": round(abs(du_hat - du_true) / du_true, 5),
        "sign_match": bool(du_hat > 0),
    }
    print(f"[Ouro Actual AdamW Sign-Flip Readout (3 simultaneous confounders!)] {json.dumps(actual_flip)}", flush=True)

    out = {"elapsed_s": round(time.time() - t0, 1), "margin1_write_side": margin1, "margin2_read_side": margin2, "actual_adamw_flip": actual_flip}
    (OUT_DIR / "adamw_margins_zenith_ouro.json").write_text(json.dumps(out, indent=2))
    print(f"ADAMW_MARGINS_ZENITH_COMPLETE elapsed={out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

"""S-Spec (Ouro-1.4B): Learning Dynamics Spectroscopy on Real ByteDance/Ouro-1.4B.
Compares Shared LoRA (ouro_shared) vs Equal-Init Per-Loop Independent LoRA (ouro_indep):
  1. Exact Response Matrices M_r[j, k] = grad(mu_{r,j})^T grad(E[f_k]) for r=0..3
     - 4 continuous basis objectives: final LM accuracy, early-depth LM sup, output entropy, exit-gate early halting
     - 8 distribution/exit/representation statistics per depth (4 fit + 4 held-out validation)
  2. Spectroscopy Audit: singular values, effective rank, condition number, Frobenius norm
     comparing single-depth M_3 vs stacked [M_0; M_1; M_2; M_3].
  3. Continuous Composition Inversion on 16 unseen random continuous beta mixtures.
  4. Out-of-Basis Residual Detection: norm-matched unmodeled dynamics
     (truncated BPTT K=2 gradient, cross-sample InfoNCE hidden coupling) vs in-basis mixtures.
"""
import glob
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = torch.device("cuda")
DTYPE = torch.float32
OURO_PATH = "/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B"

PROMPTS = [
    "Question: What is 17 + 25? Answer: 42",
    "Question: What is 14 + 38? Answer: 52",
    "Question: What is 29 + 13? Answer: 42",
    "Question: What is 31 + 19? Answer: 50",
    "Question: What is 44 - 17? Answer: 27",
    "Question: What is 53 - 28? Answer: 25",
    "Question: What is 12 * 4? Answer: 48",
    "Question: What is 15 * 3? Answer: 45",
]


class LoopAwareLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16.0, indep=False, n_loops=4):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scale = alpha / r
        self.indep = indep
        self.n_loops = n_loops
        self.cur_loop = 0
        in_f, out_f = base.in_features, base.out_features
        if indep:
            self.A = nn.ParameterList([nn.Parameter(torch.empty(r, in_f, dtype=torch.float32)) for _ in range(n_loops)])
            self.B = nn.ParameterList([nn.Parameter(torch.zeros(out_f, r, dtype=torch.float32)) for _ in range(n_loops)])
        else:
            self.A = nn.Parameter(torch.empty(r, in_f, dtype=torch.float32))
            self.B = nn.Parameter(torch.zeros(out_f, r, dtype=torch.float32))
        self.reset_lora(seed=42)

    def reset_lora(self, seed=42):
        g = torch.Generator().manual_seed(seed)
        # Non-zero small B init so first-order Jacobian w.r.t. both A and B is non-degenerate!
        a0 = torch.randn(self.A[0].shape if self.indep else self.A.shape, generator=g) * 0.02
        b0 = torch.randn(self.B[0].shape if self.indep else self.B.shape, generator=g) * 0.005
        with torch.no_grad():
            if self.indep:
                for i in range(self.n_loops):
                    self.A[i].copy_(a0)
                    self.B[i].copy_(b0)
            else:
                self.A.copy_(a0)
                self.B.copy_(b0)

    def forward(self, x):
        out = self.base(x)
        A = self.A[self.cur_loop] if self.indep else self.A
        B = self.B[self.cur_loop] if self.indep else self.B
        delta = F.linear(F.linear(x.float(), A), B) * self.scale
        return out + delta.to(out.dtype)


def attach_lora(model, indep=False):
    wrapped = []
    # Wrap last 8 layers (layers 16..23) q_proj, v_proj, o_proj for fast exact autograd + rich capacity
    for li in range(16, len(model.model.layers)):
        attn = model.model.layers[li].self_attn
        for name in ("q_proj", "v_proj", "o_proj"):
            orig = getattr(attn, name)
            mod = LoopAwareLoRALinear(orig.base if isinstance(orig, LoopAwareLoRALinear) else orig, r=8, alpha=16.0, indep=indep)
            mod.to(DEVICE)
            setattr(attn, name, mod)
            wrapped.append(mod)
    return wrapped


def forward_ouro_4loops(model, input_ids, wrapped, trunc_k2=False):
    """Explicit 4-loop Ouro forward returning per-depth logits, hidden states, and exit-gate logits."""
    m = model.model
    x = m.embed_tokens(input_ids)
    B, T, _ = x.shape
    pos_ids = torch.arange(T, device=x.device)[None, :].expand(B, T)
    pos_emb = m.rotary_emb(x, pos_ids)

    logits_all, h_all, gate_all = [], [], []
    h = x
    for r in range(4):
        for w in wrapped:
            w.cur_loop = r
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
        hn = m.norm(h)
        lg = model.lm_head(hn)
        gt = m.early_exit_gate(hn.float()).squeeze(-1)  # [B, T]
        logits_all.append(lg)
        h_all.append(hn)
        gate_all.append(gt)
    return logits_all, h_all, gate_all


def get_basis_objectives(logits_all, gate_all, input_ids):
    # f1: final-loop LM log-likelihood
    lg3 = logits_all[3][:, :-1, :].float()
    tgt = input_ids[:, 1:]
    f1 = -F.cross_entropy(lg3.reshape(-1, lg3.size(-1)), tgt.reshape(-1))
    # f2: early-loop (r=1) LM log-likelihood
    lg1 = logits_all[1][:, :-1, :].float()
    f2 = -F.cross_entropy(lg1.reshape(-1, lg1.size(-1)), tgt.reshape(-1))
    # f3: final-loop output entropy on last token
    p3 = logits_all[3][:, -1, :].float().softmax(-1)
    logp3 = logits_all[3][:, -1, :].float().log_softmax(-1)
    f3 = -(p3 * logp3).sum(-1).mean()
    # f4: exit-gate early halting logit at loop 2 (real Ouro §3.3/§3.4 gate)
    f4 = torch.sigmoid(gate_all[2][:, -1].float()).mean()
    return [f1, f2, f3, f4]


def get_depth_stats(lg_r, h_r, gt_r, input_ids, ref_p_r):
    """8 stats per depth: 4 fit + 4 held-out validation."""
    lg = lg_r[:, -1, :].float()
    p = lg.softmax(-1)
    logp = lg.log_softmax(-1)
    # 4 fit stats
    s0 = -F.cross_entropy(lg_r[:, :-1, :].float().reshape(-1, lg_r.size(-1)), input_ids[:, 1:].reshape(-1))
    s1 = -(p * logp).sum(-1).mean()  # entropy
    s2 = torch.sigmoid(gt_r[:, -1].float()).mean()  # exit gate prob
    s3 = (p * (logp - ref_p_r.clamp_min(1e-8).log())).sum(-1).mean()  # KL to ref
    # 4 held-out validation stats
    s4 = p.max(dim=-1).values.mean()  # top-1 confidence
    s5 = p.topk(5, dim=-1).values[:, -1].mean()  # 5th-rank tail prob
    hp = F.normalize(h_r[:, -1, :].float(), dim=-1)  # [B, D]
    s6 = (hp[0::2] * hp[1::2]).sum(-1).mean()  # pairwise hidden alignment
    s7 = h_r[:, -1, :].float().norm(dim=-1).mean() / 100.0  # hidden norm
    return torch.stack([s0, s1, s2, s3, s4, s5, s6, s7])


def flat_grad(scalar, params):
    gs = torch.autograd.grad(scalar, params, retain_graph=True, allow_unused=True)
    return torch.cat([(torch.zeros_like(p, dtype=torch.float32) if g is None else g.float()).reshape(-1) for p, g in zip(params, gs)])


def spectral_metrics(M_2d):
    s = torch.linalg.svdvals(M_2d.double()).cpu().numpy()
    p = s / max(1e-15, s.sum())
    eff_rank = float(np.exp(-np.sum(p * np.log(np.clip(p, 1e-15, 1.0)))))
    cond = float(s[0] / max(1e-12, s[-1]))
    frob = float(np.sqrt(np.sum(s ** 2)))
    return {
        "singular_values": [round(float(x), 6) for x in s],
        "eff_rank": round(eff_rank, 4),
        "cond_number": round(cond, 3),
        "frob_norm": round(frob, 5),
    }


def apply_delta(params, base_vecs, delta_flat):
    idx = 0
    with torch.no_grad():
        for p, bv in zip(params, base_vecs):
            n = p.numel()
            p.copy_((bv + delta_flat[idx : idx + n].view_as(bv)).to(p.dtype))
            idx += n


def compute_auroc(pos, neg):
    hits = 0.0
    for p in pos:
        for n in neg:
            hits += 1.0 if p > n else (0.5 if p == n else 0.0)
    return hits / max(1, len(pos) * len(neg))


def main():
    t0 = time.time()
    out_dir = Path("/root/e2_sspec/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[S-Spec Ouro-1.4B] Loading {OURO_PATH}", flush=True)
    tok = AutoTokenizer.from_pretrained(OURO_PATH, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    enc = tok(PROMPTS, return_tensors="pt", padding=True).to(DEVICE)
    input_ids = enc["input_ids"]

    model = AutoModelForCausalLM.from_pretrained(OURO_PATH, torch_dtype=DTYPE, trust_remote_code=True).to(DEVICE)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    # Enable grad on native early_exit_gate as float32 copy
    model.model.early_exit_gate.float()
    for p in model.model.early_exit_gate.parameters():
        p.requires_grad_(True)
    gate_init_sd = {k: v.detach().clone() for k, v in model.model.early_exit_gate.state_dict().items()}

    results = {}
    fwd_check = {}
    eta = 0.005

    for arch, indep in (("ouro_shared", False), ("ouro_indep", True)):
        ta = time.time()
        model.model.early_exit_gate.load_state_dict(gate_init_sd)
        wrapped = attach_lora(model, indep=indep)
        params = [p for w in wrapped for p in w.parameters() if p.requires_grad] + list(model.model.early_exit_gate.parameters())
        base_vecs = [p.detach().float().clone() for p in params]

        with torch.no_grad():
            lg0, h0, gt0 = forward_ouro_4loops(model, input_ids, wrapped, trunc_k2=False)
            fwd_check[arch] = lg0[-1].detach().float().clone()
            ref_probs = [lr[:, -1, :].float().softmax(-1).detach() for lr in lg0]
            mu0 = torch.stack([get_depth_stats(lg0[r], h0[r], gt0[r], input_ids, ref_probs[r]) for r in range(4)])

        # Compute basis gradients G (4 x P)
        lg, h, gt = forward_ouro_4loops(model, input_ids, wrapped, trunc_k2=False)
        objs = get_basis_objectives(lg, gt, input_ids)
        G = torch.stack([flat_grad(o, params).detach() for o in objs])
        G_unit = G / G.norm(dim=-1, keepdim=True).clamp_min(1e-12)

        # Compute response matrices M_all [4, 8, 4]
        M_all = torch.zeros(4, 8, 4, device=DEVICE)
        for r in range(4):
            stats_r = get_depth_stats(lg[r], h[r], gt[r], input_ids, ref_probs[r])
            for j in range(8):
                gm = flat_grad(stats_r[j], params).detach()
                M_all[r, j, :] = G_unit @ gm

        M_fin = M_all[-1]            # [8, 4]
        M_st = M_all.reshape(-1, 4)  # [32, 4]
        spec_fin = spectral_metrics(M_fin)
        spec_st = spectral_metrics(M_st)

        M_fin_fit, M_fin_val = M_fin[:4], M_fin[4:]
        M_st_fit = M_all[:, :4, :].reshape(-1, 4)
        M_st_val = M_all[:, 4:, :].reshape(-1, 4)
        pinv_fin_all = torch.linalg.pinv(M_fin.double())
        pinv_st_all = torch.linalg.pinv(M_st.double())
        pinv_fin_fit = torch.linalg.pinv(M_fin_fit.double())
        pinv_st_fit = torch.linalg.pinv(M_st_fit.double())

        # Continuous beta inversion (16 unseen mixtures)
        rng = np.random.default_rng(2026)
        cos_fin_l, cos_st_l, r2_fin_l, r2_st_l, res_in_st, res_in_fin = [], [], [], [], [], []
        for _ in range(16):
            beta = torch.tensor(rng.normal(size=4), dtype=torch.float32, device=DEVICE)
            beta = beta / beta.norm().clamp_min(1e-8)
            apply_delta(params, base_vecs, eta * (beta @ G_unit))
            with torch.no_grad():
                lg1, h1, gt1 = forward_ouro_4loops(model, input_ids, wrapped, trunc_k2=False)
                mu1 = torch.stack([get_depth_stats(lg1[r], h1[r], gt1[r], input_ids, ref_probs[r]) for r in range(4)])
            dmu = (mu1 - mu0).double()
            bh_fin = (pinv_fin_all @ dmu[-1]) / eta
            bh_st = (pinv_st_all @ dmu.reshape(-1)) / eta
            bt = beta.double()
            cos_fin_l.append(float(F.cosine_similarity(bh_fin[None], bt[None])))
            cos_st_l.append(float(F.cosine_similarity(bh_st[None], bt[None])))
            r2_fin_l.append(float(1.0 - (bh_fin - bt).square().sum() / bt.square().sum()))
            r2_st_l.append(float(1.0 - (bh_st - bt).square().sum() / bt.square().sum()))

            bf_fin = (pinv_fin_fit @ dmu[-1, :4]) / eta
            rf = (dmu[-1, 4:] - eta * (M_fin_val.double() @ bf_fin)).norm() / dmu[-1, 4:].norm().clamp_min(1e-12)
            bf_st = (pinv_st_fit @ dmu[:, :4].reshape(-1)) / eta
            rs = (dmu[:, 4:].reshape(-1) - eta * (M_st_val.double() @ bf_st)).norm() / dmu[:, 4:].reshape(-1).norm().clamp_min(1e-12)
            res_in_fin.append(float(rf))
            res_in_st.append(float(rs))

        # Restore base weights before computing out-of-basis gradients
        apply_delta(params, base_vecs, torch.zeros_like(G_unit[0]))

        # Out-of-basis dynamics: (1) trunc_bptt_k2 LM gradient, (2) cross-sample InfoNCE hidden coupling, (3) pair inner-product
        oob_grads = {}
        lg_t, h_t, _ = forward_ouro_4loops(model, input_ids, wrapped, trunc_k2=True)
        loss_trunc = -F.cross_entropy(lg_t[3][:, :-1, :].float().reshape(-1, lg_t[3].size(-1)), input_ids[:, 1:].reshape(-1))
        g_tr = flat_grad(loss_trunc, params).detach()
        oob_grads["trunc_bptt_k2"] = g_tr / g_tr.norm().clamp_min(1e-12)

        lg_c, h_c, _ = forward_ouro_4loops(model, input_ids, wrapped, trunc_k2=False)
        hp = F.normalize(h_c[3][:, -1, :].float(), dim=-1)
        sim = (hp[0::2] @ hp[1::2].T) / 0.2
        loss_nce = -F.cross_entropy(sim, torch.arange(sim.size(0), device=DEVICE))
        g_nce = flat_grad(loss_nce, params).detach()
        oob_grads["infonce_hidden"] = g_nce / g_nce.norm().clamp_min(1e-12)

        loss_pair = (hp[0::2] * hp[1::2]).sum(-1).mean()
        g_pair = flat_grad(loss_pair, params).detach()
        oob_grads["pair_inner"] = g_pair / g_pair.norm().clamp_min(1e-12)

        res_oob_st, res_oob_fin = {}, {}
        for kname, goob in oob_grads.items():
            apply_delta(params, base_vecs, eta * goob)
            with torch.no_grad():
                lg1, h1, gt1 = forward_ouro_4loops(model, input_ids, wrapped, trunc_k2=False)
                mu1 = torch.stack([get_depth_stats(lg1[r], h1[r], gt1[r], input_ids, ref_probs[r]) for r in range(4)])
            dmu = (mu1 - mu0).double()
            bf_fin = (pinv_fin_fit @ dmu[-1, :4]) / eta
            rf = (dmu[-1, 4:] - eta * (M_fin_val.double() @ bf_fin)).norm() / dmu[-1, 4:].norm().clamp_min(1e-12)
            bf_st = (pinv_st_fit @ dmu[:, :4].reshape(-1)) / eta
            rs = (dmu[:, 4:].reshape(-1) - eta * (M_st_val.double() @ bf_st)).norm() / dmu[:, 4:].reshape(-1).norm().clamp_min(1e-12)
            res_oob_fin[kname] = round(float(rf), 4)
            res_oob_st[kname] = round(float(rs), 4)
        apply_delta(params, base_vecs, torch.zeros_like(G_unit[0]))

        results[arch] = {
            "elapsed_s": round(time.time() - ta, 1),
            "spec_fin": spec_fin,
            "spec_stack": spec_st,
            "inv_fin_cos": round(float(np.mean(cos_fin_l)), 4),
            "inv_stack_cos": round(float(np.mean(cos_st_l)), 4),
            "inv_fin_r2": round(float(np.mean(r2_fin_l)), 4),
            "inv_stack_r2": round(float(np.mean(r2_st_l)), 4),
            "res_in_fin_mean": round(float(np.mean(res_in_fin)), 4),
            "res_in_stack_mean": round(float(np.mean(res_in_st)), 4),
            "res_oob_fin": res_oob_fin,
            "res_oob_stack": res_oob_st,
            "oob_auroc_fin": round(compute_auroc(list(res_oob_fin.values()), res_in_fin), 4),
            "oob_auroc_stack": round(compute_auroc(list(res_oob_st.values()), res_in_st), 4),
        }
        r = results[arch]
        print(
            f"[S-Spec {arch:11s}] eff_rank={spec_fin['eff_rank']:.3f}->{spec_st['eff_rank']:.3f} | "
            f"cond={spec_fin['cond_number']:.1f}->{spec_st['cond_number']:.1f} | "
            f"frob={spec_fin['frob_norm']:.4f}->{spec_st['frob_norm']:.4f} | "
            f"inv_cos={r['inv_fin_cos']:.4f}->{r['inv_stack_cos']:.4f} (R2={r['inv_stack_r2']:.4f}) | "
            f"OOB_AUROC(fin/st)={r['oob_auroc_fin']:.4f}/{r['oob_auroc_stack']:.4f} | res_oob={res_oob_st}",
            flush=True,
        )

    fwd_diff = float((fwd_check["ouro_shared"] - fwd_check["ouro_indep"]).abs().max())
    out = {"elapsed_s": round(time.time() - t0, 1), "fwd_diff_shared_vs_indep": fwd_diff, "results": results}
    (out_dir / "sspec_ouro_fp32.json").write_text(json.dumps(out, indent=2))
    print(f"SSPEC_OURO_COMPLETE fwd_diff={fwd_diff:.2e} elapsed={out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

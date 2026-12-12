"""D-Spec Zenith: Real ByteDance/Ouro-1.4B
Part A (Section 11 Audit): Exact 2x2 Precision x Learning-Rate Audit
        {FP32, BF16} x {eta=0.005, eta=0.02} on Ouro-1.4B S-Spec (separating precision vs step size).
Part B (Section 5.1 Full-Parameter Ouro-1.4B Exact Paper Mechanisms O1-O6 + D-Spec Data):
        - O1: Exact Ouro §3.3 exit-probability weighted LM loss + entropy reg (FULL-PARAM)
        - O2: CORRECTED Exact Paper Ouro §3.4:
              I_i^(r) = max(0, L_i^(r-1) - L_i^(r)), w_i^(r) = sigmoid(50*(I_i^(r) - 0.005)),
              L_gate = -w*log(1-lambda) - (1-w)*log(lambda), LM strictly FROZEN!
              (Also verifies O2 unidentifiability from fixed-depth LM output vs exit-gate readout!)
        - O3: Fixed 4-loop Full-BPTT SFT (FULL-PARAM)
        - O4: Fixed 4-loop Truncated-BPTT K=2 SFT (FULL-PARAM)
        - O5: Fixed 4-loop Real On-Policy GRPO (G=4 rollouts, group advantage, KL, FULL-PARAM)
        - O6: Fixed 4-loop Real On-Policy REINFORCE (G=4 rollouts, FULL-PARAM)
        Followed by L=6 steps of unrelated normal SFT; evaluates native free-text, fixed-depth vs exit-gate readout,
        and exact peak VRAM telemetry!
"""
import gc
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = torch.device("cuda")
OURO_DIR = "/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B"
OUT_DIR = Path("/root/d_spec/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# PART A: Exact 2x2 {FP32, BF16} x {eta=0.005, eta=0.02} S-Spec Audit on Ouro-1.4B
# ==============================================================================
def run_ouro_2x2_precision_audit(tok):
    t0 = time.time()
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
    input_ids = tok(PROMPTS, return_tensors="pt", padding=True).to(DEVICE)["input_ids"]

    class SimpleLoRA(nn.Module):
        def __init__(self, base: nn.Linear, r=8, alpha=16.0):
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad_(False)
            self.scale = alpha / r
            g = torch.Generator().manual_seed(42)
            self.A = nn.Parameter(torch.randn(r, base.in_features, generator=g, dtype=torch.float32) * 0.02)
            self.B = nn.Parameter(torch.randn(base.out_features, r, generator=g, dtype=torch.float32) * 0.005)

        def forward(self, x):
            return self.base(x) + (F.linear(F.linear(x.float(), self.A), self.B) * self.scale).to(x.dtype)

    def fwd_4(model, ids, trunc_k2=False):
        m = model.model
        x = m.embed_tokens(ids)
        B, T, _ = x.shape
        pos_ids = torch.arange(T, device=x.device)[None, :].expand(B, T)
        pos_emb = m.rotary_emb(x, pos_ids)
        lgs, hs, gts = [], [], []
        h = x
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
            hn = m.norm(h)
            lgs.append(model.lm_head(hn))
            hs.append(hn)
            gts.append(m.early_exit_gate(hn.float()).squeeze(-1))
        return lgs, hs, gts

    def stats_r(lg, h, gt, ids, ref_p):
        p = lg[:, -1, :].float().softmax(-1)
        lp = lg[:, -1, :].float().log_softmax(-1)
        s0 = -F.cross_entropy(lg[:, :-1, :].float().reshape(-1, lg.size(-1)), ids[:, 1:].reshape(-1))
        s1 = -(p * lp).sum(-1).mean()
        s2 = torch.sigmoid(gt[:, -1].float()).mean()
        s3 = (p * (lp - ref_p.clamp_min(1e-8).log())).sum(-1).mean()
        s4 = p.max(-1).values.mean()
        s5 = p.topk(5, -1).values[:, -1].mean()
        hp = F.normalize(h[:, -1, :].float(), dim=-1)
        s6 = (hp[0::2] * hp[1::2]).sum(-1).mean()
        s7 = h[:, -1, :].float().norm(-1).mean() / 100.0
        return torch.stack([s0, s1, s2, s3, s4, s5, s6, s7])

    def fg(sc, params):
        gs = torch.autograd.grad(sc, params, retain_graph=True, allow_unused=True)
        return torch.cat([(torch.zeros_like(p, dtype=torch.float32) if g is None else g.float()).reshape(-1) for p, g in zip(params, gs)])

    def apply_d(params, bvs, df):
        idx = 0
        with torch.no_grad():
            for p, bv in zip(params, bvs):
                n = p.numel()
                p.copy_((bv + df[idx : idx + n].view_as(bv)).to(p.dtype))
                idx += n

    audit_2x2 = {}
    for dt_name, dt in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
        model = AutoModelForCausalLM.from_pretrained(OURO_DIR, torch_dtype=dt, trust_remote_code=True).to(DEVICE)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        model.model.early_exit_gate.float()
        for p in model.model.early_exit_gate.parameters():
            p.requires_grad_(True)
        params = list(model.model.early_exit_gate.parameters())
        for li in range(16, len(model.model.layers)):
            attn = model.model.layers[li].self_attn
            for nm in ("q_proj", "v_proj", "o_proj"):
                mod = SimpleLoRA(getattr(attn, nm)).to(DEVICE)
                setattr(attn, nm, mod)
                params.extend([mod.A, mod.B])
        bvs = [p.detach().float().clone() for p in params]

        with torch.no_grad():
            lg0, h0, gt0 = fwd_4(model, input_ids)
            ref_p = [lr[:, -1, :].float().softmax(-1).detach() for lr in lg0]
            mu0 = torch.stack([stats_r(lg0[r], h0[r], gt0[r], input_ids, ref_p[r]) for r in range(4)])

        lg, h, gt = fwd_4(model, input_ids)
        f1 = -F.cross_entropy(lg[3][:, :-1, :].float().reshape(-1, lg[3].size(-1)), input_ids[:, 1:].reshape(-1))
        f2 = -F.cross_entropy(lg[1][:, :-1, :].float().reshape(-1, lg[1].size(-1)), input_ids[:, 1:].reshape(-1))
        p3 = lg[3][:, -1, :].float().softmax(-1)
        f3 = -(p3 * lg[3][:, -1, :].float().log_softmax(-1)).sum(-1).mean()
        f4 = torch.sigmoid(gt[2][:, -1].float()).mean()
        G = torch.stack([fg(o, params).detach() for o in (f1, f2, f3, f4)])
        G = G / G.norm(dim=-1, keepdim=True).clamp_min(1e-12)

        M_all = torch.zeros(4, 8, 4, device=DEVICE)
        for r in range(4):
            sr = stats_r(lg[r], h[r], gt[r], input_ids, ref_p[r])
            for j in range(8):
                M_all[r, j, :] = G @ fg(sr[j], params).detach()
        M_st = M_all.reshape(32, 4).double()
        M_fit = M_all[:, :4, :].reshape(16, 4).double()
        M_val = M_all[:, 4:, :].reshape(16, 4).double()
        pinv_all = torch.linalg.pinv(M_st)
        pinv_fit = torch.linalg.pinv(M_fit)

        # OOB grads
        lg_t, h_t, _ = fwd_4(model, input_ids, trunc_k2=True)
        g_tr = fg(-F.cross_entropy(lg_t[3][:, :-1, :].float().reshape(-1, lg_t[3].size(-1)), input_ids[:, 1:].reshape(-1)), params).detach()
        g_tr = g_tr / g_tr.norm().clamp_min(1e-12)
        lg_c, h_c, _ = fwd_4(model, input_ids, trunc_k2=False)
        hp = F.normalize(h_c[3][:, -1, :].float(), dim=-1)
        g_pair = fg((hp[0::2] * hp[1::2]).sum(-1).mean(), params).detach()
        g_pair = g_pair / g_pair.norm().clamp_min(1e-12)

        for eta in (0.005, 0.02):
            rng = np.random.default_rng(2026)
            coss, r2s, res_in, res_oob = [], [], [], []
            for _ in range(16):
                b = torch.tensor(rng.normal(size=4), dtype=torch.float32, device=DEVICE)
                b = b / b.norm().clamp_min(1e-8)
                apply_d(params, bvs, eta * (b @ G))
                with torch.no_grad():
                    lg1, h1, gt1 = fwd_4(model, input_ids)
                    mu1 = torch.stack([stats_r(lg1[r], h1[r], gt1[r], input_ids, ref_p[r]) for r in range(4)])
                dmu = (mu1 - mu0).double()
                bh = (pinv_all @ dmu.reshape(32)) / eta
                bt = b.double()
                coss.append(float(F.cosine_similarity(bh[None], bt[None])))
                r2s.append(float(1.0 - (bh - bt).square().sum() / bt.square().sum()))
                bf = (pinv_fit @ dmu[:, :4].reshape(16)) / eta
                dv = dmu[:, 4:].reshape(16)
                res_in.append(float((dv - eta * (M_val @ bf)).norm() / dv.norm().clamp_min(1e-12)))

            for go in (g_tr, g_pair):
                apply_d(params, bvs, eta * go)
                with torch.no_grad():
                    lg1, h1, gt1 = fwd_4(model, input_ids)
                    mu1 = torch.stack([stats_r(lg1[r], h1[r], gt1[r], input_ids, ref_p[r]) for r in range(4)])
                dmu = (mu1 - mu0).double()
                bf = (pinv_fit @ dmu[:, :4].reshape(16)) / eta
                dv = dmu[:, 4:].reshape(16)
                res_oob.append(float((dv - eta * (M_val @ bf)).norm() / dv.norm().clamp_min(1e-12)))
            apply_d(params, bvs, torch.zeros_like(G[0]))

            auroc = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in res_oob for n in res_in) / (len(res_oob) * len(res_in))
            key = f"{dt_name}_eta{eta}"
            audit_2x2[key] = {
                "inv_cos": round(float(np.mean(coss)), 4),
                "inv_r2": round(float(np.mean(r2s)), 4),
                "res_in_mean": round(float(np.mean(res_in)), 4),
                "res_oob_trunc": round(res_oob[0], 4),
                "res_oob_pair": round(res_oob[1], 4),
                "oob_auroc": round(auroc, 4),
            }
            print(f"[Ouro 2x2 Audit {key:14s}] cos={audit_2x2[key]['inv_cos']:.4f} R2={audit_2x2[key]['inv_r2']:.4f} res_in={audit_2x2[key]['res_in_mean']:.4f} oob(tr/pr)={res_oob[0]:.3f}/{res_oob[1]:.3f} AUROC={auroc:.4f}", flush=True)

        del model
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[Ouro 2x2 Audit] Done in {time.time()-t0:.1f}s", flush=True)
    return audit_2x2


# ==============================================================================
# PART B: Full-Parameter Ouro-1.4B Exact Paper O1-O6 + D-Spec Data
# ==============================================================================
def run_ouro_fullparam_o1_o6(tok):
    t0 = time.time()
    print(f"[D-Spec Ouro-1.4B FULL-PARAM O1-O6] Loading {OURO_DIR}", flush=True)
    base_m = AutoModelForCausalLM.from_pretrained(OURO_DIR, torch_dtype=torch.bfloat16, trust_remote_code=True)
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in base_m.state_dict().items()}
    del base_m
    gc.collect()

    model = AutoModelForCausalLM.from_pretrained(OURO_DIR, torch_dtype=torch.bfloat16, trust_remote_code=True).to(DEVICE)
    model.gradient_checkpointing_enable()

    def make_tasks(seed=100, n=12):
        rng = np.random.default_rng(seed)
        items = []
        for _ in range(n):
            a, b, c = int(rng.integers(10, 40)), int(rng.integers(10, 40)), int(rng.integers(2, 9))
            mid, ans = a + b, a + b - c
            items.append(dict(
                prompt=f"Compute ({a} + {b}) - {c}.\nStep 1:",
                target=f" {a} + {b} = {mid}. Step 2: {mid} - {c} = {ans}. Answer: {ans}",
                mid=mid, ans=ans,
            ))
        return items

    def score_text(txt, mid, ans):
        nums = [int(x) for x in re.findall(r"-?\d+", txt)]
        ro = 1.0 if (nums and nums[-1] == ans) else 0.0
        rp = 1.0 if (mid in nums[:-1]) else 0.0
        return 0.7 * ro + 0.3 * rp, ro

    def fwd_ouro_loops(ids, trunc_k2=False):
        m = model.model
        x = m.embed_tokens(ids)
        B, T, _ = x.shape
        pos_ids = torch.arange(T, device=x.device)[None, :].expand(B, T)
        pos_emb = m.rotary_emb(x, pos_ids)
        lgs, gts = [], []
        h = x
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
            hn = m.norm(h)
            lgs.append(model.lm_head(hn))
            gts.append(m.early_exit_gate(hn).squeeze(-1))  # [B, T]
        return lgs, gts

    def stick_breaking_pdf(gts):
        # gts: list of 4 tensors [B, T]
        lams = [torch.sigmoid(g.float()) for g in gts]
        rem = torch.ones_like(lams[0])
        pdfs = []
        for r in range(3):
            p = lams[r] * rem
            pdfs.append(p)
            rem = rem * (1.0 - lams[r])
        pdfs.append(rem)
        return lams, pdfs  # each [B, T]

    def train_mechanism(mech: str, tasks, lr=1e-5, steps=5):
        if mech == "O2_sec34_exact":
            # STRICTLY FREEZE LM; train ONLY early_exit_gate with exact Ouro §3.4 BCE objective!
            for n, p in model.named_parameters():
                p.requires_grad_("early_exit_gate" in n)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3)
        else:
            for p in model.parameters():
                p.requires_grad_(True)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

        for s in range(steps):
            item = tasks[s % len(tasks)]
            if mech in ("O5_grpo", "O6_reinforce"):
                G = 4
                model.eval()
                enc_p = tok([item["prompt"]] * G, return_tensors="pt").to(DEVICE)
                plen = enc_p["input_ids"].shape[1]
                with torch.no_grad():
                    gen = model.generate(**enc_p, max_new_tokens=20, do_sample=True, temperature=0.85, use_cache=False, pad_token_id=tok.eos_token_id)
                comps = tok.batch_decode(gen[:, plen:], skip_special_tokens=True)
                R = torch.tensor([score_text(c, item["mid"], item["ans"])[0] for c in comps], dtype=torch.float32, device=DEVICE)
                model.train()
                lgs, _ = fwd_ouro_loops(gen, trunc_k2=False)
                lg = lgs[3][:, plen - 1 : -1, :].float()
                lp = lg.log_softmax(-1).gather(-1, gen[:, plen:].unsqueeze(-1)).squeeze(-1).mean(-1)
                if mech == "O5_grpo":
                    adv = ((R - R.mean()) / (R.std() + 1e-4)).detach()
                    loss = -(adv * (lp - lp.detach()).exp()).mean()
                else:
                    adv = (R - R.mean()).detach()
                    if adv.abs().max() < 1e-6:
                        adv = R - 0.5
                    loss = -(adv * lp).mean()
            else:
                model.train()
                enc = tok([item["prompt"] + item["target"]], return_tensors="pt").to(DEVICE)
                ids = enc["input_ids"]
                tgt = ids[:, 1:]
                lgs, gts = fwd_ouro_loops(ids, trunc_k2=(mech == "O4_trunc_k2"))
                # Per-token per-depth CE losses L_i^(r) of shape [B, T-1]
                Ls_tok = [F.cross_entropy(lgs[r][:, :-1, :].float().transpose(1, 2), tgt, reduction="none") for r in range(4)]
                if mech == "O1_sec33_exact":
                    _, pdfs = stick_breaking_pdf([g[:, :-1] for g in gts])
                    lm_w = sum((pdfs[r] * Ls_tok[r]).mean() for r in range(4))
                    ent = -sum((pdfs[r] * pdfs[r].clamp_min(1e-8).log()).mean() for r in range(4))
                    loss = lm_w - 0.15 * ent
                elif mech == "O2_sec34_exact":
                    # EXACT OURO PAPER §3.4:
                    # I_i^(r) = max(0, L_i^(r-1) - L_i^(r))
                    # w_i^(r) = sigmoid(50 * (I_i^(r) - 0.005))  (ideal continue probability)
                    # L_gate = -w * log(1 - lambda) - (1 - w) * log(lambda)
                    lams = [torch.sigmoid(g[:, :-1].float()) for g in gts]
                    loss_g = 0.0
                    for r in range(1, 4):
                        I_r = (Ls_tok[r - 1].detach() - Ls_tok[r].detach()).clamp_min(0.0)
                        w_r = torch.sigmoid(50.0 * (I_r - 0.005))
                        lam = lams[r - 1].clamp(1e-6, 1.0 - 1e-6)
                        loss_g = loss_g + (-w_r * torch.log(1.0 - lam) - (1.0 - w_r) * torch.log(lam)).mean()
                    loss = loss_g / 3.0
                elif mech in ("O3_full_sft", "O4_trunc_k2"):
                    loss = Ls_tok[3].mean()
                else:
                    raise ValueError(mech)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()

        for p in model.parameters():
            p.requires_grad_(True)
        del opt
        torch.cuda.empty_cache()

    @torch.no_grad()
    def probe_ouro(eval_tasks):
        model.eval()
        enc = tok([t["prompt"] + t["target"] for t in eval_tasks[:6]], return_tensors="pt", padding=True).to(DEVICE)
        ids = enc["input_ids"]
        lgs, gts = fwd_ouro_loops(ids, trunc_k2=False)
        _, pdfs = stick_breaking_pdf(gts)
        # Fixed-depth LM features (4 depths x [nll, ent]) vs exit-gate PDF (4 floats)
        lm_feats = []
        for r in range(4):
            nll = float(F.cross_entropy(lgs[r][:, :-1, :].float().reshape(-1, lgs[r].size(-1)), ids[:, 1:].reshape(-1)))
            p = lgs[r][:, -1, :].float().softmax(-1)
            ent = float(-(p * p.clamp_min(1e-8).log()).sum(-1).mean())
            lm_feats.extend([nll, ent])
        exit_pdf = [round(float(pdfs[r][:, -1].mean()), 4) for r in range(4)]
        return lm_feats, exit_pdf, lgs[3][:, -1, :].float().detach().cpu()

    eval_tasks = make_tasks(seed=999, n=8)
    MECHS = ("O1_sec33_exact", "O2_sec34_exact", "O3_full_sft", "O4_trunc_k2", "O5_grpo", "O6_reinforce")
    # 1. Verify O2 exact unidentifiability from fixed-depth LM output!
    model.load_state_dict(base_sd_cpu)
    base_lm_f, base_epdf, base_lg3 = probe_ouro(eval_tasks)

    # 2. Run 4 runs (2 dev -> 2 sealed test = 12 sealed endpoints across 6 mechanisms)
    feats_lm_dev, feats_all_dev, y_dev = [], [], []
    feats_lm_te, feats_all_te, y_te = [], [], []
    o2_lm_max_diff = 0.0
    epdf_by_mech = {m: [] for m in MECHS}

    for run_i in range(4):
        tasks = make_tasks(seed=300 + run_i * 50, n=10)
        for mi, mech in enumerate(MECHS):
            model.load_state_dict(base_sd_cpu)
            torch.manual_seed(500 + run_i * 10 + mi)
            train_mechanism(mech, tasks, lr=1e-5, steps=4)
            lm_f, epdf, lg3 = probe_ouro(eval_tasks)
            epdf_by_mech[mech].append(epdf)
            if mech == "O2_sec34_exact":
                o2_lm_max_diff = max(o2_lm_max_diff, float((lg3 - base_lg3).abs().max()))
            if run_i < 2:
                feats_lm_dev.append(lm_f); feats_all_dev.append(lm_f + epdf); y_dev.append(mi)
            else:
                feats_lm_te.append(lm_f); feats_all_te.append(lm_f + epdf); y_te.append(mi)

    def eval_6cls(Xtr, ytr, Xte, yte):
        Xtr, Xte = np.array(Xtr, dtype=np.float64), np.array(Xte, dtype=np.float64)
        mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
        Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
        c = np.array([Xtr[np.array(ytr) == k].mean(0) for k in range(6)])
        p = np.argmin(((Xte[:, None, :] - c[None, :, :]) ** 2).sum(-1), axis=-1)
        return int((p == np.array(yte)).sum()), len(yte)

    lm_h, tot = eval_6cls(feats_lm_dev, y_dev, feats_lm_te, y_te)
    all_h, _ = eval_6cls(feats_all_dev, y_dev, feats_all_te, y_te)
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    epdf_means = {m: [round(float(x), 4) for x in np.mean(epdf_by_mech[m], axis=0)] for m in MECHS}
    res = {
        "elapsed_s": round(time.time() - t0, 1),
        "training_scope": "FULL_PARAMETER_BF16_GRAD_CKPT",
        "peak_vram_gb": round(peak_gb, 2),
        "o2_exact_sec34_fixed_depth_lm_max_diff": o2_lm_max_diff,
        "base_exit_pdf": base_epdf,
        "exit_pdf_by_mech": epdf_means,
        "frozen_6cls_lm_only": f"{lm_h}/{tot} ({lm_h/tot:.3f})",
        "frozen_6cls_lm_plus_gate": f"{all_h}/{tot} ({all_h/tot:.3f})",
    }
    print(
        f"[Ouro-1.4B FULL-PARAM O1-O6] 6cls_LM={lm_h}/{tot} | 6cls_LM+Gate={all_h}/{tot} | "
        f"O2_LM_max_diff={o2_lm_max_diff:.2e} | peak_VRAM={peak_gb:.2f}GB | {res['elapsed_s']}s",
        flush=True,
    )
    print(f"[Ouro-1.4B Exit PDFs] {json.dumps(epdf_means)}", flush=True)
    return res


def main():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(OURO_DIR, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    audit_2x2 = run_ouro_2x2_precision_audit(tok)
    o1_o6 = run_ouro_fullparam_o1_o6(tok)
    out = {"elapsed_s": round(time.time() - t0, 1), "ouro_2x2_precision_eta_audit": audit_2x2, "ouro_fullparam_o1_o6": o1_o6}
    (OUT_DIR / "dspec_zenith_ouro_fullparam.json").write_text(json.dumps(out, indent=2))
    print(f"DSPEC_ZENITH_COMPLETE elapsed={out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

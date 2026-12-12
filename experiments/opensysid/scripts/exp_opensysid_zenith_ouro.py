"""OpenSysID-1 Zenith: Full-Parameter Ouro-1.4B Separating Training Dynamics (Phi) vs Computational Dynamics (F_theta).
Runs FULL-PARAMETER BF16 + gradient checkpointing across 8 regimes (4 families):
  - Loop-Exit family: O1_sec33_exact, O2_sec34_exact (LM frozen!)
  - BPTT/SFT family: O3_full_sft, O4_trunc_k2
  - Real RL family: O5_grpo, O6_reinforce
  - Data/Opt family: O7_hard_curriculum_ce (identical CE!), O8_sgd_momentum

Separately measures:
  - Z_Phi: Training-dynamics functional response (per-depth LM stats + exit-gate PDF shift)
  - Z_F:   Computational-dynamics internal trajectory (per-loop hidden coding-rate compression
           R(H_r) across loops r=0..3, directly from Ma Yi CRATE/MCR2 white-box view)
Evaluates MCR2 Delta_R(Z_Phi) vs Delta_R(Z_F) and Leave-Family-Out Dictionary AUROC!
"""
import gc
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = torch.device("cuda")
OURO_DIR = "/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B"
OUT_DIR = Path("/root/opensysid/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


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
    return 0.7 * ro + 0.3 * rp


def coding_rate_np(Z, eps2=0.25):
    d, N = Z.shape
    if N < 2:
        return 0.0
    Zc = Z - Z.mean(axis=1, keepdims=True)
    _, ld = np.linalg.slogdet(np.eye(d) + (d / (N * eps2)) * (Zc @ Zc.T))
    return 0.5 * float(ld)


def mcr2_delta_r(Z, labels, eps2=0.25):
    R_all = coding_rate_np(Z, eps2)
    N = Z.shape[1]
    R_c = sum((Z[:, labels == c].shape[1] / N) * coding_rate_np(Z[:, labels == c], eps2) for c in np.unique(labels))
    return R_all - R_c, R_all, R_c


def learn_dict_lofo(Z_tr, Z_in, Z_out, K=5, lam=0.10):
    rng = np.random.default_rng(42)
    d = Z_tr.shape[0]
    D = rng.normal(size=(d, K))
    D /= np.linalg.norm(D, axis=0, keepdims=True) + 1e-12
    A = np.zeros((K, Z_tr.shape[1]))
    for _ in range(50):
        step = 1.0 / (float(np.linalg.norm(D.T @ D, 2)) + 1e-6)
        for _ in range(20):
            u = A - step * (D.T @ (D @ A - Z_tr))
            A = np.sign(u) * np.maximum(np.abs(u) - step * lam, 0.0)
        D = (Z_tr @ A.T) @ np.linalg.inv(A @ A.T + 1e-4 * np.eye(K))
        D /= np.linalg.norm(D, axis=0, keepdims=True) + 1e-12

    def enc_res(Z):
        Ak = np.zeros((K, Z.shape[1]))
        step = 1.0 / (float(np.linalg.norm(D.T @ D, 2)) + 1e-6)
        for _ in range(30):
            u = Ak - step * (D.T @ (D @ Ak - Z))
            Ak = np.sign(u) * np.maximum(np.abs(u) - step * lam, 0.0)
        return np.linalg.norm(Z - D @ Ak, axis=0) / (np.linalg.norm(Z, axis=0) + 1e-12)

    ri, ro = enc_res(Z_in), enc_res(Z_out)
    auroc = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in ro for n in ri) / max(1, len(ro) * len(ri))
    return round(float(ri.mean()), 4), round(float(ro.mean()), 4), round(float(auroc), 4)


def main():
    t0 = time.time()
    print(f"[OpenSysID Zenith Ouro-1.4B FULL-PARAM] Loading {OURO_DIR}", flush=True)
    tok = AutoTokenizer.from_pretrained(OURO_DIR, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bm = AutoModelForCausalLM.from_pretrained(OURO_DIR, torch_dtype=torch.bfloat16, trust_remote_code=True)
    base_sd = {k: v.detach().cpu().clone() for k, v in bm.state_dict().items()}
    del bm; gc.collect()

    model = AutoModelForCausalLM.from_pretrained(OURO_DIR, torch_dtype=torch.bfloat16, trust_remote_code=True).to(DEVICE)
    model.gradient_checkpointing_enable()

    def fwd_4(ids, trunc_k2=False):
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
            gts.append(m.early_exit_gate(hn).squeeze(-1))
        return lgs, hs, gts

    def stick_pdf(gts):
        lams = [torch.sigmoid(g.float()) for g in gts]
        rem = torch.ones_like(lams[0])
        pdfs = []
        for r in range(3):
            pdfs.append(lams[r] * rem)
            rem = rem * (1.0 - lams[r])
        pdfs.append(rem)
        return lams, pdfs

    @torch.no_grad()
    def measure_phi_and_f(eval_tasks):
        """Separately measures Z_Phi (output + exit gate) and Z_F (internal loop-to-loop compression/contraction)."""
        model.eval()
        enc = tok([t["prompt"] + t["target"] for t in eval_tasks], return_tensors="pt", padding=True).to(DEVICE)
        ids = enc["input_ids"]
        lgs, hs, gts = fwd_4(ids, trunc_k2=False)
        _, pdfs = stick_pdf(gts)

        # Z_Phi: 12-dim (4 depths x [nll, ent] + 4 exit PDF)
        z_phi = []
        for r in range(4):
            nll = float(F.cross_entropy(lgs[r][:, :-1, :].float().reshape(-1, lgs[r].size(-1)), ids[:, 1:].reshape(-1)))
            p = lgs[r][:, -1, :].float().softmax(-1)
            ent = float(-(p * p.clamp_min(1e-8).log()).sum(-1).mean())
            z_phi.extend([nll, ent])
        z_phi.extend([float(pdfs[r][:, -1].mean()) for r in range(4)])

        # Z_F: 12-dim internal computational dynamics (per-loop hidden norm, token-level coding rate R(H_r),
        #      and loop-to-loop step contraction ||H_{r+1} - H_r|| / ||H_r||)
        z_f = []
        h_last = [hs[r][:, -1, :].float() for r in range(4)]  # each [B, D]
        for r in range(4):
            hr = h_last[r]
            hnorm = float(hr.norm(dim=-1).mean()) / 100.0
            # Coding rate proxy on B x B Gram matrix (exact logdet identity!)
            hn = F.normalize(hr, dim=-1)
            gram = (hn @ hn.T).cpu().numpy()
            _, ld = np.linalg.slogdet(np.eye(gram.shape[0]) + 4.0 * gram)
            z_f.extend([hnorm, 0.5 * float(ld)])
        for r in range(3):
            step_r = float((h_last[r + 1] - h_last[r]).norm(dim=-1).mean() / h_last[r].norm(dim=-1).mean().clamp_min(1e-6))
            z_f.append(step_r)
        # Final loop-0 to loop-3 cosine
        z_f.append(float((F.normalize(h_last[0], dim=-1) * F.normalize(h_last[3], dim=-1)).sum(-1).mean()))
        return np.array(z_phi, dtype=np.float64), np.array(z_f, dtype=np.float64)

    eval_tasks = make_tasks(seed=999, n=6)
    model.load_state_dict(base_sd)
    z0_phi, z0_f = measure_phi_and_f(eval_tasks)

    REGIMES = [
        ("O1_sec33_exact", "exit_loop"),
        ("O2_sec34_exact", "exit_loop"),
        ("O3_full_sft", "bptt"),
        ("O4_trunc_k2", "bptt"),
        ("O5_grpo", "rl"),
        ("O6_reinforce", "rl"),
        ("O7_hard_curriculum_ce", "data_opt"),
        ("O8_sgd_momentum", "data_opt"),
    ]
    FAMILIES = ["exit_loop", "bptt", "rl", "data_opt"]
    records = []

    for run_i in range(4):  # 0..1 dev, 2..3 sealed test
        tasks = make_tasks(seed=300 + run_i * 50, n=10)
        for ri, (rname, fam) in enumerate(REGIMES):
            model.load_state_dict(base_sd)
            torch.manual_seed(600 + run_i * 20 + ri)
            if rname == "O2_sec34_exact":
                for n, p in model.named_parameters():
                    p.requires_grad_("early_exit_gate" in n)
                opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3)
            elif rname == "O8_sgd_momentum":
                for p in model.parameters():
                    p.requires_grad_(True)
                opt = torch.optim.SGD(model.parameters(), lr=2e-4, momentum=0.9)
            else:
                for p in model.parameters():
                    p.requires_grad_(True)
                opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)

            for s in range(4):
                if rname in ("O5_grpo", "O6_reinforce"):
                    item = tasks[s % len(tasks)]
                    G = 4
                    model.eval()
                    ep = tok([item["prompt"]] * G, return_tensors="pt").to(DEVICE)
                    plen = ep["input_ids"].shape[1]
                    with torch.no_grad():
                        gen = model.generate(**ep, max_new_tokens=16, do_sample=True, temperature=0.85, use_cache=False, pad_token_id=tok.eos_token_id)
                    comps = tok.batch_decode(gen[:, plen:], skip_special_tokens=True)
                    R = torch.tensor([score_text(c, item["mid"], item["ans"]) for c in comps], dtype=torch.float32, device=DEVICE)
                    model.train()
                    lgs, _, _ = fwd_4(gen, trunc_k2=False)
                    lp = lgs[3][:, plen - 1 : -1, :].float().log_softmax(-1).gather(-1, gen[:, plen:].unsqueeze(-1)).squeeze(-1).mean(-1)
                    if rname == "O5_grpo":
                        adv = ((R - R.mean()) / (R.std() + 1e-4)).detach()
                        loss = -(adv * (lp - lp.detach()).exp()).mean()
                    else:
                        adv = (R - R.mean()).detach()
                        if adv.abs().max() < 1e-6:
                            adv = R - 0.5
                        loss = -(adv * lp).mean()
                elif rname == "O7_hard_curriculum_ce":
                    model.eval()
                    cand = tasks[(s * 2) % len(tasks) : (s * 2) % len(tasks) + 4]
                    if len(cand) < 2:
                        cand = tasks[:4]
                    with torch.no_grad():
                        ls = []
                        for it in cand:
                            ids = tok([it["prompt"] + it["target"]], return_tensors="pt").to(DEVICE)["input_ids"]
                            lgs, _, _ = fwd_4(ids)
                            ls.append(float(F.cross_entropy(lgs[3][:, :-1, :].float().reshape(-1, lgs[3].size(-1)), ids[:, 1:].reshape(-1))))
                    item = cand[int(np.argmax(ls))]
                    model.train()
                    ids = tok([item["prompt"] + item["target"]], return_tensors="pt").to(DEVICE)["input_ids"]
                    lgs, _, _ = fwd_4(ids)
                    loss = F.cross_entropy(lgs[3][:, :-1, :].float().reshape(-1, lgs[3].size(-1)), ids[:, 1:].reshape(-1))
                else:
                    item = tasks[s % len(tasks)]
                    model.train()
                    ids = tok([item["prompt"] + item["target"]], return_tensors="pt").to(DEVICE)["input_ids"]
                    tgt = ids[:, 1:]
                    lgs, _, gts = fwd_4(ids, trunc_k2=(rname == "O4_trunc_k2"))
                    Ls = [F.cross_entropy(lgs[r][:, :-1, :].float().transpose(1, 2), tgt, reduction="none") for r in range(4)]
                    if rname == "O1_sec33_exact":
                        _, pdfs = stick_pdf([g[:, :-1] for g in gts])
                        loss = sum((pdfs[r] * Ls[r]).mean() for r in range(4)) - 0.15 * (-sum((pdfs[r] * pdfs[r].clamp_min(1e-8).log()).mean() for r in range(4)))
                    elif rname == "O2_sec34_exact":
                        lams = [torch.sigmoid(g[:, :-1].float()) for g in gts]
                        lg_sum = 0.0
                        for r in range(1, 4):
                            I_r = (Ls[r - 1].detach() - Ls[r].detach()).clamp_min(0.0)
                            w_r = torch.sigmoid(50.0 * (I_r - 0.005))
                            lam = lams[r - 1].clamp(1e-6, 1.0 - 1e-6)
                            lg_sum = lg_sum + (-w_r * torch.log(1.0 - lam) - (1.0 - w_r) * torch.log(lam)).mean()
                        loss = lg_sum / 3.0
                    else:
                        loss = Ls[3].mean()

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()

            for p in model.parameters():
                p.requires_grad_(True)
            del opt; torch.cuda.empty_cache()
            zp, zf = measure_phi_and_f(eval_tasks)
            records.append(dict(run=run_i, split="dev" if run_i < 2 else "test", regime=rname, family=fam, dphi=zp - z0_phi, df=zf - z0_f))
        print(f"[OpenSysID Ouro-1.4B] Finished run {run_i}/3 in {time.time()-t0:.1f}s", flush=True)

    dev_r = [r for r in records if r["split"] == "dev"]
    te_r = [r for r in records if r["split"] == "test"]
    fam_te = np.array([FAMILIES.index(r["family"]) for r in te_r])

    res_views = {}
    for view_name, key in (("Z_Phi_TrainingDynamics", "dphi"), ("Z_F_ComputationalDynamics", "df")):
        Zd = np.stack([r[key] for r in dev_r], axis=1)
        mu, sd = Zd.mean(1, keepdims=True), Zd.std(1, keepdims=True) + 1e-6
        norm = lambda rs: (np.stack([r[key] for r in rs], axis=1) - mu) / sd
        Z_te = norm(te_r)
        dr, _, _ = mcr2_delta_r(Z_te, fam_te, eps2=0.25)
        rng_p = np.random.default_rng(77)
        pdrs = [mcr2_delta_r(Z_te, rng_p.permutation(fam_te), eps2=0.25)[0] for _ in range(100)]
        lofo = {}
        for hf in FAMILIES:
            ri, ro, auroc = learn_dict_lofo(
                norm([r for r in dev_r if r["family"] != hf]),
                norm([r for r in te_r if r["family"] != hf]),
                norm([r for r in te_r if r["family"] == hf]),
            )
            lofo[hf] = {"res_in": ri, "res_out": ro, "auroc": auroc}
        res_views[view_name] = {
            "mcr2_delta_R": round(dr, 4),
            "perm_null_mean": round(float(np.mean(pdrs)), 4),
            "z_score": round((dr - float(np.mean(pdrs))) / max(1e-6, float(np.std(pdrs))), 2),
            "lofo_dict_auroc": lofo,
        }

    # Check O2 computational-dynamics invariance (LM frozen => Z_F shift must be exact 0.0!)
    o2_df_max = max(float(np.max(np.abs(r["df"]))) for r in records if r["regime"] == "O2_sec34_exact")
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    out = {
        "elapsed_s": round(time.time() - t0, 1),
        "peak_vram_gb": round(peak_gb, 2),
        "o2_computational_dynamics_max_shift": o2_df_max,
        "views": res_views,
    }
    (OUT_DIR / "opensysid_zenith_ouro.json").write_text(json.dumps(out, indent=2))
    print(f"[OpenSysID Ouro-1.4B] {json.dumps(out)}", flush=True)
    print("OPENSYSID_ZENITH_COMPLETE", flush=True)


if __name__ == "__main__":
    main()

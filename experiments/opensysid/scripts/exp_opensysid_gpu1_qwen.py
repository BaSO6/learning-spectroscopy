"""OpenSysID-1 GPU1: Open-Set Learning Dynamics System Identification on Full-Parameter Qwen2.5-1.5B.
Runs FULL-PARAMETER BF16 + gradient checkpointing across 4 Mechanism Families (8 regimes):
  1. Data Selection (IDENTICAL CE loss!): data_uniform_ce, data_hard_curriculum_ce
  2. Supervision: sup_hard_sft, sup_soft_distill (T=2 KL distillation)
  3. Real On-Policy RL (G=4 rollouts): rl_reinforce, rl_grpo
  4. Optimizer State S_t: opt_sgd_mom (SGD momentum=0.9), opt_adamw

Evaluates:
  - Unsupervised Sparse Dictionary Learning (Leave-Entire-Family-Out Residual AUROC)
  - MCR2 Subspace Coding-Rate Gain Delta_R(Z, Pi) on sealed runs vs permutation null
  - Same-CE Data Selection Separability (uniform vs hard curriculum under identical CE!)
  - Peak VRAM telemetry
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
QWEN_DIR = "/dev/shm/fish_models/Qwen2.5-1.5B"
OUT_DIR = Path("/home/ma-user/opensysid/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_tasks(seed=100, n=16):
    rng = np.random.default_rng(seed)
    items = []
    for _ in range(n):
        a, b, c = int(rng.integers(11, 49)), int(rng.integers(11, 49)), int(rng.integers(2, 9))
        mid, ans = a + b, a + b - c
        items.append(dict(
            prompt=f"Compute ({a} + {b}) - {c} step by step.\nStep 1:",
            target=f" {a} + {b} = {mid}. Step 2: {mid} - {c} = {ans}. Answer: {ans}",
            mid=mid, ans=ans,
        ))
    return items


def score_rollout(text, mid, ans):
    nums = [int(x) for x in re.findall(r"-?\d+", text)]
    ro = 1.0 if (nums and nums[-1] == ans) else 0.0
    rp = 1.0 if (mid in nums[:-1]) else 0.0
    return 0.7 * ro + 0.3 * rp


@torch.no_grad()
def measure_qwen_z(model, tok, probe_tasks, ref_probs):
    """16-dim functional & representation response vector on held-out probe tasks."""
    model.eval()
    nlls, ents, top1s, top5s, kls, h_norms = [], [], [], [], [], []
    h_vecs = []
    for i, item in enumerate(probe_tasks):
        enc = tok(item["prompt"] + item["target"], return_tensors="pt").to(DEVICE)
        out = model(input_ids=enc["input_ids"], labels=enc["input_ids"], output_hidden_states=True, use_cache=False)
        nlls.append(float(out.loss))
        lg = out.logits[0, -2].float()
        p = lg.softmax(-1); lp = lg.log_softmax(-1)
        ents.append(float(-(p * lp).sum()))
        top1s.append(float(p.max()))
        top5s.append(float(p.topk(5).values[-1]))
        kls.append(float((p * (lp - ref_probs[i].clamp_min(1e-8).log())).sum()))
        hv = out.hidden_states[-1][0, -1].float()
        h_norms.append(float(hv.norm()) / 100.0)
        h_vecs.append(F.normalize(hv, dim=0))
    H = torch.stack(h_vecs)  # [N, D]
    pair_cos = float((H[0::2] * H[1::2]).sum(-1).mean())
    nonpair_cos = float((H[0::2] * H[1::2].roll(1, 0)).sum(-1).mean())
    return np.array([
        np.mean(nlls), np.std(nlls), np.mean(ents), np.std(ents),
        np.mean(top1s), np.std(top1s), np.mean(top5s), np.mean(kls),
        np.std(kls), np.mean(h_norms), np.std(h_norms), pair_cos, nonpair_cos,
        nlls[0] - nlls[1], ents[0] - ents[1], top1s[0] - top1s[1],
    ], dtype=np.float64)


def coding_rate(Z, eps2=0.2):
    d, N = Z.shape
    if N < 2:
        return 0.0
    Zc = Z - Z.mean(axis=1, keepdims=True)
    _, ld = np.linalg.slogdet(np.eye(d) + (d / (N * eps2)) * (Zc @ Zc.T))
    return 0.5 * float(ld)


def mcr2_delta_r(Z, labels, eps2=0.2):
    R_all = coding_rate(Z, eps2)
    N = Z.shape[1]
    R_c = sum((Z[:, labels == c].shape[1] / N) * coding_rate(Z[:, labels == c], eps2) for c in np.unique(labels))
    return R_all - R_c, R_all, R_c


def learn_dict_and_res(Z_tr, Z_in, Z_out, K=6, lam=0.10):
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
    return float(ri.mean()), float(ro.mean()), float(auroc)


def main():
    t0 = time.time()
    print(f"[OpenSysID GPU1 Qwen2.5-1.5B FULL-PARAM] Loading {QWEN_DIR}", flush=True)
    tok = AutoTokenizer.from_pretrained(QWEN_DIR)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bm = AutoModelForCausalLM.from_pretrained(QWEN_DIR, torch_dtype=torch.bfloat16)
    base_sd = {k: v.detach().cpu().clone() for k, v in bm.state_dict().items()}
    del bm; gc.collect()

    model = AutoModelForCausalLM.from_pretrained(QWEN_DIR, torch_dtype=torch.bfloat16).to(DEVICE)
    model.gradient_checkpointing_enable()

    probe_tasks = make_tasks(seed=999, n=8)
    with torch.no_grad():
        ref_probs = []
        for item in probe_tasks:
            enc = tok(item["prompt"] + item["target"], return_tensors="pt").to(DEVICE)
            lg = model(input_ids=enc["input_ids"], use_cache=False).logits[0, -2].float()
            ref_probs.append(lg.softmax(-1).detach())
    z0 = measure_qwen_z(model, tok, probe_tasks, ref_probs)

    REGIMES = [
        ("data_uniform_ce", "data"),
        ("data_hard_curriculum_ce", "data"),
        ("sup_hard_sft", "sup"),
        ("sup_soft_distill", "sup"),
        ("rl_reinforce", "rl"),
        ("rl_grpo", "rl"),
        ("opt_sgd_mom", "opt"),
        ("opt_adamw", "opt"),
    ]
    FAMILIES = ["data", "sup", "rl", "opt"]
    records = []

    for run_i in range(4):  # 0..1 dev, 2..3 sealed test
        tasks = make_tasks(seed=200 + run_i * 50, n=12)
        for ri, (rname, fam) in enumerate(REGIMES):
            model.load_state_dict(base_sd)
            torch.manual_seed(1000 + run_i * 20 + ri)
            if rname == "opt_sgd_mom":
                opt = torch.optim.SGD(model.parameters(), lr=2e-4, momentum=0.9)
            else:
                opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)

            for s in range(4):
                if rname == "data_hard_curriculum_ce":
                    # Pick hardest task out of 4 candidates (IDENTICAL CE loss!)
                    model.eval()
                    cand = tasks[(s * 3) % len(tasks) : (s * 3) % len(tasks) + 4]
                    if len(cand) < 2:
                        cand = tasks[:4]
                    with torch.no_grad():
                        ls = []
                        for it in cand:
                            e = tok(it["prompt"] + it["target"], return_tensors="pt").to(DEVICE)
                            ls.append(float(model(input_ids=e["input_ids"], labels=e["input_ids"], use_cache=False).loss))
                    item = cand[int(np.argmax(ls))]
                    model.train()
                    e = tok(item["prompt"] + item["target"], return_tensors="pt").to(DEVICE)
                    loss = model(input_ids=e["input_ids"], labels=e["input_ids"], use_cache=False).loss
                elif rname == "sup_soft_distill":
                    item = tasks[s % len(tasks)]
                    e = tok(item["prompt"] + item["target"], return_tensors="pt").to(DEVICE)
                    with torch.no_grad():
                        # Softened self-teacher target (T=2.0)
                        t_lg = model(input_ids=e["input_ids"], use_cache=False).logits[:, :-1, :].float()
                        t_p = (t_lg / 2.0).softmax(-1)
                    model.train()
                    s_lg = model(input_ids=e["input_ids"], use_cache=False).logits[:, :-1, :].float()
                    loss = F.kl_div((s_lg / 2.0).log_softmax(-1), t_p, reduction="batchmean") * 4.0 + 0.5 * F.cross_entropy(s_lg.reshape(-1, s_lg.size(-1)), e["input_ids"][:, 1:].reshape(-1))
                elif rname in ("rl_reinforce", "rl_grpo"):
                    item = tasks[s % len(tasks)]
                    G = 4
                    model.eval()
                    ep = tok([item["prompt"]] * G, return_tensors="pt").to(DEVICE)
                    plen = ep["input_ids"].shape[1]
                    with torch.no_grad():
                        gen = model.generate(**ep, max_new_tokens=20, do_sample=True, temperature=0.85, pad_token_id=tok.eos_token_id)
                    comps = tok.batch_decode(gen[:, plen:], skip_special_tokens=True)
                    R = torch.tensor([score_rollout(c, item["mid"], item["ans"]) for c in comps], dtype=torch.float32, device=DEVICE)
                    model.train()
                    lg = model(input_ids=gen, use_cache=False).logits[:, plen - 1 : -1, :].float()
                    lp = lg.log_softmax(-1).gather(-1, gen[:, plen:].unsqueeze(-1)).squeeze(-1).mean(-1)
                    if rname == "rl_grpo":
                        adv = ((R - R.mean()) / (R.std() + 1e-4)).detach()
                        loss = -(adv * (lp - lp.detach()).exp()).mean()
                    else:
                        adv = (R - R.mean()).detach()
                        if adv.abs().max() < 1e-6:
                            adv = R - 0.5
                        loss = -(adv * lp).mean()
                else:
                    item = tasks[s % len(tasks)]
                    model.train()
                    e = tok(item["prompt"] + item["target"], return_tensors="pt").to(DEVICE)
                    loss = model(input_ids=e["input_ids"], labels=e["input_ids"], use_cache=False).loss

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            del opt; torch.cuda.empty_cache()
            dz = measure_qwen_z(model, tok, probe_tasks, ref_probs) - z0
            records.append(dict(run=run_i, split="dev" if run_i < 2 else "test", regime=rname, family=fam, dz=dz))
        print(f"[OpenSysID Qwen1.5B] Finished run {run_i}/3 in {time.time()-t0:.1f}s", flush=True)

    dev_r = [r for r in records if r["split"] == "dev"]
    te_r = [r for r in records if r["split"] == "test"]
    Z_dev_raw = np.stack([r["dz"] for r in dev_r], axis=1)
    mu, sd = Z_dev_raw.mean(1, keepdims=True), Z_dev_raw.std(1, keepdims=True) + 1e-6
    norm = lambda rs: (np.stack([r["dz"] for r in rs], axis=1) - mu) / sd

    Z_te = norm(te_r)
    fam_te = np.array([FAMILIES.index(r["family"]) for r in te_r])
    dr, rall, rc = mcr2_delta_r(Z_te, fam_te, eps2=0.25)
    rng_p = np.random.default_rng(77)
    pdrs = [mcr2_delta_r(Z_te, rng_p.permutation(fam_te), eps2=0.25)[0] for _ in range(100)]

    lofo = {}
    for hf in FAMILIES:
        ri, ro, auroc = learn_dict_and_res(
            norm([r for r in dev_r if r["family"] != hf]),
            norm([r for r in te_r if r["family"] != hf]),
            norm([r for r in te_r if r["family"] == hf]),
        )
        lofo[hf] = {"res_in": round(ri, 4), "res_out": round(ro, 4), "auroc": round(auroc, 4)}

    # Same-CE data selection separability (data_uniform_ce vs data_hard_curriculum_ce)
    du_tr = norm([r for r in dev_r if r["regime"] == "data_uniform_ce"]).mean(1)
    dh_tr = norm([r for r in dev_r if r["regime"] == "data_hard_curriculum_ce"]).mean(1)
    d_hits = 0
    d_tot = 0
    for r in te_r:
        if r["regime"] in ("data_uniform_ce", "data_hard_curriculum_ce"):
            v = (r["dz"] - mu[:, 0]) / sd[:, 0]
            pred = "data_uniform_ce" if np.linalg.norm(v - du_tr) < np.linalg.norm(v - dh_tr) else "data_hard_curriculum_ce"
            d_hits += int(pred == r["regime"]); d_tot += 1

    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    out = {
        "elapsed_s": round(time.time() - t0, 1),
        "peak_vram_gb": round(peak_gb, 2),
        "mcr2_subspace_4fam": {
            "delta_R": round(dr, 4), "perm_null_mean": round(float(np.mean(pdrs)), 4),
            "z_score": round((dr - float(np.mean(pdrs))) / max(1e-6, float(np.std(pdrs))), 2),
        },
        "lofo_dictionary_auroc": lofo,
        "same_ce_uniform_vs_hard_curriculum": f"{d_hits}/{d_tot}",
    }
    (OUT_DIR / "opensysid_gpu1_qwen.json").write_text(json.dumps(out, indent=2))
    print(f"[OpenSysID Qwen1.5B] {json.dumps(out)}", flush=True)
    print("OPENSYSID_GPU1_COMPLETE", flush=True)


if __name__ == "__main__":
    main()

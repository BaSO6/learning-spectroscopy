"""S-Spec (Fish): Learning Dynamics Spectroscopy on Full-Parameter 4-Loop Shared vs Equal-Init 4-Layer Untied.
Tests:
  1. Exact analytical Response Matrix M_r[j, k] = grad(mu_{r,j})^T grad(E[f_k]) for r=1..4
     - 5 in-basis continuous objectives f_1..f_5 (outcome, process_path, entropy, kl_ref, depth_consistency)
     - 10 distribution/representation statistics mu_1..mu_10 (5 in-basis + 5 held-out validation stats)
  2. Spectroscopy Audit: Singular values, effective rank, condition number, Frobenius norm
     comparing single-depth M_4 vs stacked [M_1; M_2; M_3; M_4] for Shared Loop vs Equal-Init Untied.
  3. Continuous Composition Inversion: beta_hat = (1/eta) M^+ delta_mu on 32 unseen random continuous beta mixtures.
  4. Out-of-Basis Residual Detection: norm-matched unmodeled cross-sample coupled objectives
     (paired inner-product, GRPO group-relative, InfoNCE, MCR2) vs in-basis random mixtures -> AUROC on held-out residual!
"""
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.func import functional_call
from torch.nn import functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = [9101, 9109, 9127, 9133, 9137, 9151, 9157, 9161]
N_DEPTH = 4
D_MODEL = 64
N_HEAD = 4
VOCAB = 16
SEQ_LEN = 8


class TransformerBlock(nn.Module):
    def __init__(self, d=D_MODEL, h=N_HEAD):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.h = h
        self.dh = d // h

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        q = q.view(B, T, self.h, self.dh).transpose(1, 2)
        k = k.view(B, T, self.h, self.dh).transpose(1, 2)
        v = v.view(B, T, self.h, self.dh).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.dh)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask, float("-inf")).softmax(-1)
        out = (att @ v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj(out)
        x = x + self.ffn(self.ln2(x))
        return x


class FishSpecModel(nn.Module):
    def __init__(self, shared=True):
        super().__init__()
        self.shared = shared
        self.emb = nn.Embedding(VOCAB, D_MODEL)
        self.pos = nn.Embedding(SEQ_LEN, D_MODEL)
        if shared:
            self.block = TransformerBlock()
        else:
            self.blocks = nn.ModuleList([TransformerBlock() for _ in range(N_DEPTH)])
        self.ln_f = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, VOCAB, bias=False)

    def forward_all_depths(self, x):
        B, T = x.shape
        h = self.emb(x) + self.pos(torch.arange(T, device=x.device)[None, :])
        logits_all, h_all = [], []
        for r in range(N_DEPTH):
            h = self.block(h) if self.shared else self.blocks[r](h)
            h_all.append(h)
            logits_all.append(self.head(self.ln_f(h)))
        return logits_all, h_all


def make_equal_init_pair(seed):
    torch.manual_seed(seed)
    m_loop = FishSpecModel(shared=True).to(DEVICE)
    m_untied = FishSpecModel(shared=False).to(DEVICE)
    with torch.no_grad():
        m_untied.emb.weight.copy_(m_loop.emb.weight)
        m_untied.pos.weight.copy_(m_loop.pos.weight)
        m_untied.ln_f.load_state_dict(m_loop.ln_f.state_dict())
        m_untied.head.weight.copy_(m_loop.head.weight)
        sd = m_loop.block.state_dict()
        for blk in m_untied.blocks:
            blk.load_state_dict(copy.deepcopy(sd))
    return m_loop, m_untied


def make_probe_data(seed, n=48):
    """Structured symbolic reasoning task:
    tokens 0..3: input symbols; token 4..5: intermediate reasoning path (path A=4, path B=5);
    token 6..7: final answer class (0 or 1, encoded at vocab ids 8..9).
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 8, (n, SEQ_LEN), generator=g, device="cpu").to(DEVICE)
    # Pair structure: adjacent rows share latent class y_ans in {8, 9}
    y_ans = ((torch.arange(n, device=DEVICE) // 2) % 2) + 8  # vocab 8 or 9
    y_path = torch.randint(4, 6, (n,), generator=g, device="cpu").to(DEVICE)  # vocab 4 or 5
    return dict(x=x, y_ans=y_ans, y_path=y_path)


def compute_basis_objectives(model, params, data, ref_probs_final):
    """5 differentiable continuous basis objectives f_1..f_5."""
    logits_all, _ = functional_call(model, params, (), {"x": data["x"]}, strict=False)
    #Wait: functional_call calls forward(), so let's expose forward = forward_all_depths
    raise NotImplementedError


# Patch forward to return all depths directly
FishSpecModel.forward = FishSpecModel.forward_all_depths


def get_basis_objectives(model, params, data, ref_probs_final):
    logits_all, h_all = functional_call(model, params, (data["x"],))
    lf = logits_all[-1]  # [B, T, V]
    l0 = logits_all[0]
    p_ans = lf[:, -1, :].softmax(-1)
    logp_ans = lf[:, -1, :].log_softmax(-1)
    p_path = lf[:, 4, :].softmax(-1)
    logp_path = lf[:, 4, :].log_softmax(-1)

    # f1: final outcome log-likelihood (outcome reward proxy)
    f1 = logp_ans[torch.arange(len(data["y_ans"]), device=DEVICE), data["y_ans"]].mean()
    # f2: intermediate reasoning path preference (path 4 vs path 5)
    f2 = (logp_path[:, 4] - logp_path[:, 5]).mean()
    # f3: output entropy (diversity objective)
    f3 = -(p_ans * logp_ans).sum(-1).mean()
    # f4: negative KL from reference policy
    f4 = -(p_ans * (logp_ans - ref_probs_final.clamp_min(1e-8).log())).sum(-1).mean()
    # f5: early-to-final depth consistency (negative KL between depth 0 and depth 3)
    p0 = l0[:, -1, :].softmax(-1)
    f5 = -(p0 * (l0[:, -1, :].log_softmax(-1) - logp_ans)).sum(-1).mean()
    return [f1, f2, f3, f4, f5]


def get_depth_stats(logits_r, h_r, data, ref_probs_r):
    """10 distribution/representation statistics at a given depth r:
    First 5 align with in-basis directions; last 5 are held-out validation statistics.
    """
    p_ans = logits_r[:, -1, :].softmax(-1)
    logp_ans = logits_r[:, -1, :].log_softmax(-1)
    logp_path = logits_r[:, 4, :].log_softmax(-1)
    idx = torch.arange(len(data["y_ans"]), device=DEVICE)

    # 5 primary statistics
    s0 = p_ans[idx, data["y_ans"]].mean()  # outcome prob
    s1 = (logp_path[:, 4] - logp_path[:, 5]).mean()  # path log-odds
    s2 = -(p_ans * logp_ans).sum(-1).mean()  # entropy
    s3 = (p_ans * (logp_ans - ref_probs_r.clamp_min(1e-8).log())).sum(-1).mean()  # KL to ref
    s4 = (logits_r[:, -1, 8] - logits_r[:, -1, 9]).mean()  # class-balance logit margin

    # 5 held-out validation statistics (distribution geometry & cross-sample structure)
    s5 = p_ans.topk(3, dim=-1).values[:, -1].mean()  # 3rd-rank tail mass
    s6 = (logp_ans[:, 8:10].logsumexp(-1)).mean()  # answer-subspace mass
    h_pool = h_r[:, -1, :]  # [B, D]
    h_c = h_pool - h_pool.mean(0, keepdim=True)
    cov = (h_c.T @ h_c) / max(1, h_pool.shape[0] - 1)
    # Coding rate: 0.5 * log det(I + (D/eps^2) * cov)
    I_d = torch.eye(cov.shape[0], device=DEVICE)
    s7 = 0.5 * torch.slogdet(I_d + 4.0 * cov)[1] / D_MODEL
    # Pairwise cross-sample cosine similarity (adjacent pairs)
    h_n = F.normalize(h_pool, dim=-1)
    s8 = (h_n[0::2] * h_n[1::2]).sum(-1).mean()
    # Non-pair cross-sample cosine similarity
    s9 = (h_n[0::2] * h_n[1::2].roll(1, dims=0)).sum(-1).mean()
    return torch.stack([s0, s1, s2, s3, s4, s5, s6, s7, s8, s9])


def flat_grad(scalar, params_tuple):
    gs = torch.autograd.grad(scalar, params_tuple, retain_graph=True, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p, g in zip(params_tuple, gs)])


def compute_response_matrices(model, params, data, ref_probs_all):
    """Returns M_all of shape [N_DEPTH, J=10, K=5] and G of shape [K=5, P]."""
    active = {k: v.detach().requires_grad_() for k, v in params.items()}
    pt = tuple(active.values())

    # Basis gradients g_k (K=5)
    objs = get_basis_objectives(model, active, data, ref_probs_all[-1])
    G = torch.stack([flat_grad(obj, pt).detach() for obj in objs])  # [K, P]
    # Normalize each g_k to unit norm so beta is dimensionless and well-scaled
    g_norms = G.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    G_unit = G / g_norms

    # Stat gradients at every depth r=0..3
    logits_all, h_all = functional_call(model, active, (data["x"],))
    M_all = torch.zeros(N_DEPTH, 10, 5, device=DEVICE)
    for r in range(N_DEPTH):
        stats_r = get_depth_stats(logits_all[r], h_all[r], data, ref_probs_all[r])
        for j in range(10):
            grad_mu = flat_grad(stats_r[j], pt).detach()
            M_all[r, j, :] = G_unit @ grad_mu
    return M_all, G_unit, g_norms.squeeze(-1)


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


def apply_update(params, delta_flat):
    out = {}
    idx = 0
    for k, v in params.items():
        n = v.numel()
        out[k] = v.detach() + delta_flat[idx : idx + n].view_as(v)
        idx += n
    return out


@torch.no_grad()
def eval_all_stats(model, params, data, ref_probs_all):
    logits_all, h_all = functional_call(model, params, (data["x"],))
    return torch.stack([get_depth_stats(logits_all[r], h_all[r], data, ref_probs_all[r]) for r in range(N_DEPTH)])


def out_of_basis_grad(model, params, data, kind: str):
    """4 genuine cross-sample coupled objectives NOT in {f1..f5}."""
    active = {k: v.detach().requires_grad_() for k, v in params.items()}
    pt = tuple(active.values())
    logits_all, h_all = functional_call(model, active, (data["x"],))
    h = h_all[-1][:, -1, :]  # [B, D]
    lf = logits_all[-1][:, -1, :]
    if kind == "pair_inner":
        loss = -(h[0::2] * h[1::2]).sum(-1).mean()
    elif kind == "infonce":
        hn = F.normalize(h, dim=-1)
        sim = (hn[0::2] @ hn[1::2].T) / 0.2
        labels = torch.arange(sim.shape[0], device=DEVICE)
        loss = F.cross_entropy(sim, labels)
    elif kind == "mcr2":
        hc = h - h.mean(0, keepdim=True)
        cov = (hc.T @ hc) / max(1, h.shape[0] - 1)
        I_d = torch.eye(D_MODEL, device=DEVICE)
        rate_all = 0.5 * torch.slogdet(I_d + 4.0 * cov)[1]
        # Within-class rate
        r_cls = 0.0
        for c in (8, 9):
            sub = h[data["y_ans"] == c]
            sc = sub - sub.mean(0, keepdim=True)
            cc = (sc.T @ sc) / max(1, sub.shape[0] - 1)
            r_cls = r_cls + 0.5 * (0.5 * torch.slogdet(I_d + 4.0 * cc)[1])
        loss = -(rate_all - r_cls)
    elif kind == "grpo_group":
        # Group-relative advantage across groups of 4 samples
        logp = lf.log_softmax(-1)
        idx = torch.arange(len(data["y_ans"]), device=DEVICE)
        r = (lf.argmax(-1) == data["y_ans"]).float()
        rg = r.view(-1, 4)
        adv = ((rg - rg.mean(dim=-1, keepdim=True)) / (rg.std(dim=-1, keepdim=True) + 1e-4)).view(-1)
        loss = -(adv.detach() * logp[idx, data["y_ans"]]).mean()
    else:
        raise ValueError(kind)
    g = flat_grad(-loss, pt).detach()  # ascent direction
    return g / g.norm().clamp_min(1e-12)


def compute_auroc(scores_pos, scores_neg):
    # Higher score = out-of-basis
    hits = 0.0
    for p in scores_pos:
        for n in scores_neg:
            hits += 1.0 if p > n else (0.5 if p == n else 0.0)
    return hits / max(1, len(scores_pos) * len(scores_neg))


def main():
    t0 = time.time()
    out_dir = Path("/home/ma-user/e2_sspec/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[S-Spec Fish] Running on {DEVICE} across {len(SEEDS)} seeds", flush=True)

    eta = 0.03
    agg = {arch: {"spec_fin": [], "spec_stack": [], "inv_fin_cos": [], "inv_stack_cos": [],
                  "inv_fin_r2": [], "inv_stack_r2": [], "oob_auroc_fin": [], "oob_auroc_stack": [],
                  "res_in_stack": [], "res_oob_stack": []} for arch in ("shared_loop", "untied_4layer")}
    fwd_diffs = []

    for seed in SEEDS:
        m_loop, m_untied = make_equal_init_pair(seed)
        data = make_probe_data(seed + 500, n=48)
        with torch.no_grad():
            l_a, _ = m_loop(data["x"])
            l_b, _ = m_untied(data["x"])
            fwd_diffs.append(float((l_a[-1] - l_b[-1]).abs().max()))

        for arch, model in (("shared_loop", m_loop), ("untied_4layer", m_untied)):
            params = {k: v.detach().clone() for k, v in model.named_parameters()}
            with torch.no_grad():
                logits0, _ = model(data["x"])
                ref_probs = [lr[:, -1, :].softmax(-1).detach() for lr in logits0]
            mu0 = eval_all_stats(model, params, data, ref_probs)  # [4, 10]
            M_all, G_unit, _ = compute_response_matrices(model, params, data, ref_probs)  # [4, 10, 5]

            M_fin = M_all[-1]                      # [10, 5]
            M_stack = M_all.reshape(-1, 5)         # [40, 5]
            agg[arch]["spec_fin"].append(spectral_metrics(M_fin))
            agg[arch]["spec_stack"].append(spectral_metrics(M_stack))

            # Fit rows: first 5 stats per depth; Val rows: last 5 stats per depth
            M_fin_fit, M_fin_val = M_fin[:5], M_fin[5:]
            M_st_fit = M_all[:, :5, :].reshape(-1, 5)   # [20, 5]
            M_st_val = M_all[:, 5:, :].reshape(-1, 5)   # [20, 5]

            pinv_fin_all = torch.linalg.pinv(M_fin.double())
            pinv_st_all = torch.linalg.pinv(M_stack.double())
            pinv_fin_fit = torch.linalg.pinv(M_fin_fit.double())
            pinv_st_fit = torch.linalg.pinv(M_st_fit.double())

            # 1. Continuous inversion on 32 unseen random beta mixtures
            rng = np.random.default_rng(seed + 1000)
            res_in_fin, res_in_st = [], []
            cos_fin_l, cos_st_l, r2_fin_l, r2_st_l = [], [], [], []
            for _ in range(32):
                beta = torch.tensor(rng.normal(size=5), dtype=torch.float32, device=DEVICE)
                beta = beta / beta.norm().clamp_min(1e-8)
                delta_theta = eta * (beta @ G_unit)
                p1 = apply_update(params, delta_theta)
                dmu = (eval_all_stats(model, p1, data, ref_probs) - mu0).double()  # [4, 10]

                b_hat_fin = (pinv_fin_all @ dmu[-1]) / eta
                b_hat_st = (pinv_st_all @ dmu.reshape(-1)) / eta
                b_true = beta.double()

                cos_fin_l.append(float(F.cosine_similarity(b_hat_fin[None], b_true[None])))
                cos_st_l.append(float(F.cosine_similarity(b_hat_st[None], b_true[None])))
                r2_fin_l.append(float(1.0 - (b_hat_fin - b_true).square().sum() / b_true.square().sum()))
                r2_st_l.append(float(1.0 - (b_hat_st - b_true).square().sum() / b_true.square().sum()))

                # Out-of-basis residual on held-out val stats (fit beta on fit stats only!)
                bf_fin = (pinv_fin_fit @ dmu[-1, :5]) / eta
                r_fin = (dmu[-1, 5:] - eta * (M_fin_val.double() @ bf_fin)).norm() / dmu[-1, 5:].norm().clamp_min(1e-12)
                bf_st = (pinv_st_fit @ dmu[:, :5].reshape(-1)) / eta
                r_st = (dmu[:, 5:].reshape(-1) - eta * (M_st_val.double() @ bf_st)).norm() / dmu[:, 5:].reshape(-1).norm().clamp_min(1e-12)
                res_in_fin.append(float(r_fin))
                res_in_st.append(float(r_st))

            # 2. Out-of-basis cross-sample coupled objectives (norm-matched to eta)
            res_oob_fin, res_oob_st = [], []
            for kind in ("pair_inner", "infonce", "mcr2", "grpo_group"):
                g_oob = out_of_basis_grad(model, params, data, kind)
                p1 = apply_update(params, eta * g_oob)
                dmu = (eval_all_stats(model, p1, data, ref_probs) - mu0).double()
                bf_fin = (pinv_fin_fit @ dmu[-1, :5]) / eta
                r_fin = (dmu[-1, 5:] - eta * (M_fin_val.double() @ bf_fin)).norm() / dmu[-1, 5:].norm().clamp_min(1e-12)
                bf_st = (pinv_st_fit @ dmu[:, :5].reshape(-1)) / eta
                r_st = (dmu[:, 5:].reshape(-1) - eta * (M_st_val.double() @ bf_st)).norm() / dmu[:, 5:].reshape(-1).norm().clamp_min(1e-12)
                res_oob_fin.append(float(r_fin))
                res_oob_st.append(float(r_st))

            agg[arch]["inv_fin_cos"].append(float(np.mean(cos_fin_l)))
            agg[arch]["inv_stack_cos"].append(float(np.mean(cos_st_l)))
            agg[arch]["inv_fin_r2"].append(float(np.mean(r2_fin_l)))
            agg[arch]["inv_stack_r2"].append(float(np.mean(r2_st_l)))
            agg[arch]["oob_auroc_fin"].append(compute_auroc(res_oob_fin, res_in_fin))
            agg[arch]["oob_auroc_stack"].append(compute_auroc(res_oob_st, res_in_st))
            agg[arch]["res_in_stack"].append(float(np.mean(res_in_st)))
            agg[arch]["res_oob_stack"].append(float(np.mean(res_oob_st)))

    summary = {"fwd_diff_max": max(fwd_diffs)}
    for arch in ("shared_loop", "untied_4layer"):
        a = agg[arch]
        summary[arch] = {
            "fin_eff_rank": round(float(np.mean([x["eff_rank"] for x in a["spec_fin"]])), 4),
            "stack_eff_rank": round(float(np.mean([x["eff_rank"] for x in a["spec_stack"]])), 4),
            "fin_cond": round(float(np.mean([x["cond_number"] for x in a["spec_fin"]])), 3),
            "stack_cond": round(float(np.mean([x["cond_number"] for x in a["spec_stack"]])), 3),
            "fin_frob": round(float(np.mean([x["frob_norm"] for x in a["spec_fin"]])), 5),
            "stack_frob": round(float(np.mean([x["frob_norm"] for x in a["spec_stack"]])), 5),
            "inv_fin_cos": round(float(np.mean(a["inv_fin_cos"])), 4),
            "inv_stack_cos": round(float(np.mean(a["inv_stack_cos"])), 4),
            "inv_fin_r2": round(float(np.mean(a["inv_fin_r2"])), 4),
            "inv_stack_r2": round(float(np.mean(a["inv_stack_r2"])), 4),
            "res_in_stack": round(float(np.mean(a["res_in_stack"])), 4),
            "res_oob_stack": round(float(np.mean(a["res_oob_stack"])), 4),
            "oob_auroc_fin": round(float(np.mean(a["oob_auroc_fin"])), 4),
            "oob_auroc_stack": round(float(np.mean(a["oob_auroc_stack"])), 4),
        }
        s = summary[arch]
        print(
            f"[S-Spec Fish {arch:13s}] eff_rank(fin->stack)={s['fin_eff_rank']:.3f}->{s['stack_eff_rank']:.3f} | "
            f"cond={s['fin_cond']:.1f}->{s['stack_cond']:.1f} | frob={s['fin_frob']:.4f}->{s['stack_frob']:.4f} | "
            f"inv_cos={s['inv_fin_cos']:.4f}->{s['inv_stack_cos']:.4f} (R2={s['inv_stack_r2']:.4f}) | "
            f"OOB_res(in/oob)={s['res_in_stack']:.3f}/{s['res_oob_stack']:.3f} AUROC={s['oob_auroc_stack']:.4f}",
            flush=True,
        )

    res = {"elapsed_s": time.time() - t0, "seeds": SEEDS, "summary": summary, "raw": agg}
    (out_dir / "sspec_fish.json").write_text(json.dumps(res, indent=2))
    print(f"SSPEC_FISH_COMPLETE elapsed={res['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

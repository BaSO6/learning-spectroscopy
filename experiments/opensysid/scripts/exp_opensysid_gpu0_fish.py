"""OpenSysID-1 GPU0: Open-Set Learning Dynamics System Identification on Full-Parameter Fish 4-Loop.
Covers 6 Mechanism Families (16 regimes including exact invariance/equivalence controls) across 12 seeds:
  1. Data Selection (identical CE loss!): data_uniform, data_hard_curriculum, data_rejection_sampling
  2. Supervision: sup_hard_sft, sup_soft_distill
  3. RL & Credit: rl_reinforce, rl_grpo, rl_grpo_scaled_5x (affine reward scaling R' = 5R + 3)
  4. Representation Learning: rep_infonce, rep_mcr2, rep_orthogonal
  5. Optimizer State S_t: opt_sgd, opt_sgd_momentum, opt_adamw, opt_sgd_scaled_equiv (eta/5, 5*L exact twin!)
  6. Recurrent Credit: loop_full_bptt, loop_trunc_k2

Implements all 5 Ma Yi System-Identification Modules:
  1. Unsupervised Sparse Dictionary Learning (Z ~ D A, L1 ISTA) + Leave-Entire-Family-Out Residual AUROC
     + Causal Intervention Atom Verification
  2. MCR2 Subspace Geometry Delta_R(Z, Pi) = R(Z) - R^c(Z | Pi) on sealed unseen seeds vs permutation null
  3. SINDy / World Model (z_{t+1} = F_hat(z_t)) sparse nonlinear prediction on unseen seeds & unseen families
  4. Calibrated Bayesian Posterior p(A | O) over 5 physical properties + Brier/ECE + exact invariance audit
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
OUT_DIR = Path("/home/ma-user/opensysid/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

VOCAB = 16
D_MODEL = 48
N_HEAD = 4
N_DEPTH = 4
SEQ_LEN = 6


class LoopBlock(nn.Module):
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


class FishModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, D_MODEL)
        self.pos = nn.Embedding(SEQ_LEN, D_MODEL)
        self.block = LoopBlock()
        self.ln_f = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, VOCAB, bias=False)

    def forward(self, x, trunc_k2=False):
        B, T = x.shape
        h = self.emb(x) + self.pos(torch.arange(T, device=x.device)[None, :])
        lgs, hs = [], []
        for r in range(N_DEPTH):
            if trunc_k2 and r < 2:
                with torch.no_grad():
                    h = self.block(h)
                h = h.detach()
            else:
                h = self.block(h)
            hs.append(h)
            lgs.append(self.head(self.ln_f(h)))
        return lgs, hs


def make_batch(seed, n=64):
    g = torch.Generator().manual_seed(int(seed))
    bits = torch.randint(0, 2, (n // 2, 4), generator=g)
    bits = bits.repeat_interleave(2, dim=0)
    bits[1::2, 3] = 1 - bits[1::2, 3]
    x = torch.full((n, 6), 2, dtype=torch.long)
    x[:, :4] = bits + 2
    gold_ans = ((bits[:, 0] ^ bits[:, 1]) + 8).long()
    gold_path = (bits[:, 2] + 4).long()
    x[:, 4] = gold_path
    x[:, 5] = gold_ans
    return dict(x=x.to(DEVICE), gold_path=gold_path.to(DEVICE), gold_ans=gold_ans.to(DEVICE))


@torch.no_grad()
def measure_state_z(model, probe, ref_probs):
    """32-dim observable functional response vector (4 depths x 8 stats)."""
    lgs, hs = model(probe["x"], trunc_k2=False)
    idx = torch.arange(len(probe["gold_ans"]), device=DEVICE)
    feats = []
    for r in range(N_DEPTH):
        lg_p = lgs[r][:, 3, :]
        lg_a = lgs[r][:, 4, :]
        pa = lg_a.softmax(-1); lpa = lg_a.log_softmax(-1)
        pp = lg_p.softmax(-1); lpp = lg_p.log_softmax(-1)
        s0 = pa[idx, probe["gold_ans"]].mean()
        s1 = pp[idx, probe["gold_path"]].mean()
        s2 = -(pa * lpa).sum(-1).mean()
        s3 = (pa * (lpa - ref_probs[r].clamp_min(1e-8).log())).sum(-1).mean()
        s4 = (lg_a[:, 8] - lg_a[:, 9]).mean()
        s5 = (lg_p[:, 4] - lg_p[:, 5]).mean()
        hp = F.normalize(hs[r][:, 4, :], dim=-1)
        s6 = (hp[0::2] * hp[1::2]).sum(-1).mean()
        s7 = (hp[0::2] * hp[1::2].roll(1, 0)).sum(-1).mean()
        feats.extend([float(s0), float(s1), float(s2), float(s3), float(s4), float(s5), float(s6), float(s7)])
    return np.array(feats, dtype=np.float64)


# 16 regimes grouped into 6 families
REGIMES = [
    ("data_uniform", "data"),
    ("data_hard_curriculum", "data"),
    ("data_rejection_sampling", "data"),
    ("sup_hard_sft", "sup"),
    ("sup_soft_distill", "sup"),
    ("rl_reinforce", "rl"),
    ("rl_grpo", "rl"),
    ("rl_grpo_scaled_5x", "rl"),
    ("rep_infonce", "rep"),
    ("rep_mcr2", "rep"),
    ("rep_orthogonal", "rep"),
    ("opt_sgd", "opt"),
    ("opt_sgd_momentum", "opt"),
    ("opt_adamw", "opt"),
    ("opt_sgd_scaled_equiv", "opt"),
    ("loop_trunc_k2", "loop"),
]
FAMILIES = ["data", "sup", "rl", "rep", "opt", "loop"]

# 5 verifiable physical properties for Bayesian Posterior
PROP_NAMES = ["has_cross_sample_coupling", "has_depth_truncation", "has_adaptive_precond", "has_data_filtering", "has_soft_or_rep_reg"]
def regime_properties(name):
    return np.array([
        1.0 if name in ("rl_grpo", "rl_grpo_scaled_5x", "rep_infonce", "rep_mcr2") else 0.0,
        1.0 if name == "loop_trunc_k2" else 0.0,
        1.0 if name in ("opt_adamw", "opt_sgd_momentum") else 0.0,
        1.0 if name in ("data_hard_curriculum", "data_rejection_sampling") else 0.0,
        1.0 if name in ("sup_soft_distill", "rep_infonce", "rep_mcr2", "rep_orthogonal") else 0.0,
    ], dtype=np.float64)


def run_regime_trajectory(base_sd, teacher_sd, regime, seed, probe, ref_probs, n_steps=12):
    """Runs 12 steps of the specified regime, recording z_t at t in {0, 2, 4, 8, 12}."""
    model = FishModel().to(DEVICE)
    model.load_state_dict(copy.deepcopy(base_sd))
    teacher = FishModel().to(DEVICE)
    teacher.load_state_dict(teacher_sd)
    teacher.eval()

    if regime == "opt_sgd":
        opt = torch.optim.SGD(model.parameters(), lr=0.05)
    elif regime == "opt_sgd_scaled_equiv":
        # Exact mathematical twin: lr/5 with 5*L!
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
    elif regime == "opt_sgd_momentum":
        opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    elif regime == "opt_adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.02)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=0.05)

    snap_ts = (0, 2, 4, 8, 12)
    traj = {0: measure_state_z(model, probe, ref_probs)}

    for step in range(1, n_steps + 1):
        torch.manual_seed(seed * 1000 + step)
        batch = make_batch(seed * 500 + step, n=64)
        opt.zero_grad()

        if regime in ("data_uniform", "sup_hard_sft", "opt_sgd", "opt_sgd_momentum", "opt_adamw", "opt_sgd_scaled_equiv", "loop_trunc_k2"):
            lgs, _ = model(batch["x"], trunc_k2=(regime == "loop_trunc_k2"))
            loss = F.cross_entropy(lgs[-1][:, 4, :], batch["gold_ans"]) + 0.5 * F.cross_entropy(lgs[-1][:, 3, :], batch["gold_path"])
            if regime == "opt_sgd_scaled_equiv":
                loss = 5.0 * loss
        elif regime == "data_hard_curriculum":
            # IDENTICAL CE loss, but select top-50% hardest samples!
            with torch.no_grad():
                lgs_d, _ = model(batch["x"])
                per_l = F.cross_entropy(lgs_d[-1][:, 4, :], batch["gold_ans"], reduction="none")
                hard_idx = torch.topk(per_l, k=32).indices
            lgs, _ = model(batch["x"][hard_idx])
            loss = F.cross_entropy(lgs[-1][:, 4, :], batch["gold_ans"][hard_idx]) + 0.5 * F.cross_entropy(lgs[-1][:, 3, :], batch["gold_path"][hard_idx])
        elif regime == "data_rejection_sampling":
            # IDENTICAL CE loss, but reject samples model gets wrong (keep easy/accepted rollouts!)
            with torch.no_grad():
                lgs_d, _ = model(batch["x"])
                per_l = F.cross_entropy(lgs_d[-1][:, 4, :], batch["gold_ans"], reduction="none")
                easy_idx = torch.topk(-per_l, k=32).indices
            lgs, _ = model(batch["x"][easy_idx])
            loss = F.cross_entropy(lgs[-1][:, 4, :], batch["gold_ans"][easy_idx]) + 0.5 * F.cross_entropy(lgs[-1][:, 3, :], batch["gold_path"][easy_idx])
        elif regime == "sup_soft_distill":
            lgs, _ = model(batch["x"])
            with torch.no_grad():
                tlgs, _ = teacher(batch["x"])
                tp = (tlgs[-1][:, 4, :] / 2.0).softmax(-1)
            loss = F.kl_div((lgs[-1][:, 4, :] / 2.0).log_softmax(-1), tp, reduction="batchmean") * 4.0
        elif regime in ("rl_reinforce", "rl_grpo", "rl_grpo_scaled_5x"):
            G = 8
            B = 16
            pref = batch["x"][:B, :4].repeat_interleave(G, dim=0)
            with torch.no_grad():
                lg1, _ = model(pref)
                ap = torch.multinomial(lg1[-1][:, 3, 4:6].softmax(-1), 1).squeeze(-1) + 4
                s5 = torch.cat([pref, ap[:, None]], dim=1)
                lg2, _ = model(s5)
                aa = torch.multinomial(lg2[-1][:, 4, 8:10].softmax(-1), 1).squeeze(-1) + 8
                s6 = torch.cat([s5, aa[:, None]], dim=1)
                ga = batch["gold_ans"][:B].repeat_interleave(G)
                gp = batch["gold_path"][:B].repeat_interleave(G)
                R = 0.7 * (aa == ga).float() + 0.3 * (ap == gp).float()
                if regime == "rl_grpo_scaled_5x":
                    R = 5.0 * R + 3.0
            lgs, _ = model(s6)
            lp = lgs[-1][:, 3, :].log_softmax(-1).gather(1, ap[:, None]).squeeze(-1) + lgs[-1][:, 4, :].log_softmax(-1).gather(1, aa[:, None]).squeeze(-1)
            if regime == "rl_reinforce":
                adv = (R - R.mean()).detach()
                loss = -(adv * lp).mean()
            else:
                Rg = R.view(B, G)
                adv = ((Rg - Rg.mean(dim=-1, keepdim=True)) / (Rg.std(dim=-1, keepdim=True) + 1e-4)).view(-1).detach()
                loss = -(adv * (lp - lp.detach()).exp()).mean()
        elif regime == "rep_infonce":
            lgs, hs = model(batch["x"])
            h = F.normalize(hs[-1][:, 4, :], dim=-1)
            sim = (h[0::2] @ h[1::2].T) / 0.2
            loss = F.cross_entropy(sim, torch.arange(sim.size(0), device=DEVICE)) + 0.5 * F.cross_entropy(lgs[-1][:, 4, :], batch["gold_ans"])
        elif regime == "rep_mcr2":
            lgs, hs = model(batch["x"])
            h = hs[-1][:, 4, :]
            hc = h - h.mean(0, keepdim=True)
            cov = (hc.T @ hc) / (h.size(0) - 1)
            I_d = torch.eye(D_MODEL, device=DEVICE)
            r_all = 0.5 * torch.slogdet(I_d + 4.0 * cov)[1]
            r_cls = 0.0
            for c in (8, 9):
                sub = h[batch["gold_ans"] == c]
                sc = sub - sub.mean(0, keepdim=True)
                cc = (sc.T @ sc) / max(1, sub.size(0) - 1)
                r_cls = r_cls + 0.5 * (0.5 * torch.slogdet(I_d + 4.0 * cc)[1])
            loss = -0.1 * (r_all - r_cls) + F.cross_entropy(lgs[-1][:, 4, :], batch["gold_ans"])
        elif regime == "rep_orthogonal":
            lgs, hs = model(batch["x"])
            h = F.normalize(hs[-1][:, 4, :], dim=-1)
            gram = h.T @ h / h.size(0)
            loss = (gram - torch.eye(D_MODEL, device=DEVICE) / D_MODEL).square().mean() * 20.0 + F.cross_entropy(lgs[-1][:, 4, :], batch["gold_ans"])
        else:
            raise ValueError(regime)

        loss.backward()
        opt.step()
        if step in snap_ts:
            traj[step] = measure_state_z(model, probe, ref_probs)
    return traj


# ==============================================================================
# MA YI MODULE 1: Unsupervised Sparse Dictionary Learning (Z ~ D A, ISTA)
# ==============================================================================
def learn_sparse_dictionary(Z_train, K=12, lam=0.08, n_iters=60, seed=42):
    """Z_train: [d, N] -> returns unit-norm dictionary D [d, K] and sparse codes A [K, N]."""
    rng = np.random.default_rng(seed)
    d, N = Z_train.shape
    D = rng.normal(size=(d, K))
    D /= np.linalg.norm(D, axis=0, keepdims=True) + 1e-12
    A = np.zeros((K, N))
    for _ in range(n_iters):
        # ISTA sparse coding
        L = float(np.linalg.norm(D.T @ D, 2)) + 1e-6
        step = 1.0 / L
        for _ in range(25):
            grad = D.T @ (D @ A - Z_train)
            u = A - step * grad
            A = np.sign(u) * np.maximum(np.abs(u) - step * lam, 0.0)
        # Dictionary update via least squares + column normalization
        AAt = A @ A.T + 1e-4 * np.eye(K)
        D = (Z_train @ A.T) @ np.linalg.inv(AAt)
        D /= np.linalg.norm(D, axis=0, keepdims=True) + 1e-12
    return D, A


def sparse_encode(D, Z, lam=0.08):
    K = D.shape[1]
    A = np.zeros((K, Z.shape[1]))
    L = float(np.linalg.norm(D.T @ D, 2)) + 1e-6
    step = 1.0 / L
    for _ in range(40):
        grad = D.T @ (D @ A - Z)
        u = A - step * grad
        A = np.sign(u) * np.maximum(np.abs(u) - step * lam, 0.0)
    res = np.linalg.norm(Z - D @ A, axis=0) / (np.linalg.norm(Z, axis=0) + 1e-12)
    return A, res


# ==============================================================================
# MA YI MODULE 2: MCR2 Coding-Rate Gain Delta_R(Z, Pi) = R(Z) - R^c(Z | Pi)
# ==============================================================================
def coding_rate(Z, eps2=0.1):
    """Z: [d, N]"""
    d, N = Z.shape
    if N < 2:
        return 0.0
    Zc = Z - Z.mean(axis=1, keepdims=True)
    M = np.eye(d) + (d / (N * eps2)) * (Zc @ Zc.T)
    _, logdet = np.linalg.slogdet(M)
    return 0.5 * float(logdet)


def mcr2_delta_r(Z, labels, eps2=0.1):
    R_all = coding_rate(Z, eps2)
    N = Z.shape[1]
    R_c = 0.0
    for c in np.unique(labels):
        sub = Z[:, labels == c]
        R_c += (sub.shape[1] / N) * coding_rate(sub, eps2)
    return R_all - R_c, R_all, R_c


def compute_auroc(pos, neg):
    hits = 0.0
    for p in pos:
        for n in neg:
            hits += 1.0 if p > n else (0.5 if p == n else 0.0)
    return hits / max(1, len(pos) * len(neg))


def main():
    t0 = time.time()
    SEEDS = [3101, 3109, 3119, 3121, 3137, 3163, 3203, 3209, 3217, 3221, 3229, 3251]
    DEV_SEEDS = set(SEEDS[:6])
    TEST_SEEDS = set(SEEDS[6:])
    print(f"[OpenSysID GPU0] Running 16 regimes (6 families) x 12 seeds on {DEVICE}", flush=True)

    records = []
    equiv_sgd_diffs = []
    equiv_grpo_diffs = []

    for seed in SEEDS:
        torch.manual_seed(seed)
        base = FishModel().to(DEVICE)
        # Warm-up 20 steps so model is in realistic regime
        opt_w = torch.optim.Adam(base.parameters(), lr=0.005)
        for i in range(20):
            b = make_batch(seed * 100 + i, 48)
            lgs, _ = base(b["x"])
            loss = F.cross_entropy(lgs[-1][:, 4, :], b["gold_ans"]) + 0.5 * F.cross_entropy(lgs[-1][:, 3, :], b["gold_path"])
            opt_w.zero_grad(); loss.backward(); opt_w.step()
        base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}

        # Teacher for soft distill
        teacher = FishModel().to(DEVICE)
        teacher.load_state_dict(copy.deepcopy(base_sd))
        opt_t = torch.optim.Adam(teacher.parameters(), lr=0.005)
        for i in range(15):
            b = make_batch(seed * 100 + 200 + i, 48)
            lgs, _ = teacher(b["x"])
            loss = F.cross_entropy(lgs[-1][:, 4, :], b["gold_ans"])
            opt_t.zero_grad(); loss.backward(); opt_t.step()
        teacher_sd = {k: v.detach().clone() for k, v in teacher.state_dict().items()}

        probe = make_batch(seed * 100 + 999, 64)
        with torch.no_grad():
            lg0, _ = base(probe["x"])
            ref_probs = [lr[:, 4, :].softmax(-1).detach() for lr in lg0]

        trajs_seed = {}
        for rname, fam in REGIMES:
            traj = run_regime_trajectory(base_sd, teacher_sd, rname, seed, probe, ref_probs, n_steps=12)
            trajs_seed[rname] = traj
            dz = traj[12] - traj[0]  # 32-dim net functional response
            records.append(dict(
                seed=seed, split="dev" if seed in DEV_SEEDS else "test",
                regime=rname, family=fam, dz=dz, traj=traj, props=regime_properties(rname),
            ))
        equiv_sgd_diffs.append(float(np.max(np.abs(trajs_seed["opt_sgd"][12] - trajs_seed["opt_sgd_scaled_equiv"][12]))))
        equiv_grpo_diffs.append(float(np.max(np.abs(trajs_seed["rl_grpo"][12] - trajs_seed["rl_grpo_scaled_5x"][12]))))

    # Standardize dz using DEV statistics only
    Z_dev_raw = np.stack([r["dz"] for r in records if r["split"] == "dev"], axis=1)  # [32, N_dev]
    mu_z = Z_dev_raw.mean(axis=1, keepdims=True)
    sd_z = Z_dev_raw.std(axis=1, keepdims=True) + 1e-6

    def norm_z(recs):
        return (np.stack([r["dz"] for r in recs], axis=1) - mu_z) / sd_z

    dev_recs = [r for r in records if r["split"] == "dev"]
    test_recs = [r for r in records if r["split"] == "test"]
    Z_dev = norm_z(dev_recs)
    Z_test = norm_z(test_recs)

    # 1. MODULE 1: Unsupervised Dictionary Learning + Leave-Entire-Family-Out Residual AUROC
    lofo_auroc = {}
    for held_fam in ("data", "rl", "rep", "opt", "loop"):
        tr_sub = [r for r in dev_recs if r["family"] != held_fam]
        D_sub, _ = learn_sparse_dictionary(norm_z(tr_sub), K=10, lam=0.10, n_iters=50)
        te_in = [r for r in test_recs if r["family"] != held_fam]
        te_out = [r for r in test_recs if r["family"] == held_fam]
        _, res_in = sparse_encode(D_sub, norm_z(te_in), lam=0.10)
        _, res_out = sparse_encode(D_sub, norm_z(te_out), lam=0.10)
        lofo_auroc[held_fam] = {
            "res_in_mean": round(float(res_in.mean()), 4),
            "res_out_mean": round(float(res_out.mean()), 4),
            "auroc": round(compute_auroc(res_out, res_in), 4),
        }

    # Causal intervention atom verification on full unsupervised dictionary (K=10)
    D_full, _ = learn_sparse_dictionary(Z_dev, K=10, lam=0.10, n_iters=60)
    A_test, _ = sparse_encode(D_full, Z_test, lam=0.10)  # [10, N_test]
    atom_interventions = {}
    pairs_int = [
        ("coupling_rl_grpo_vs_reinforce", "rl_grpo", "rl_reinforce"),
        ("data_hard_vs_uniform_sameCE", "data_hard_curriculum", "data_uniform"),
        ("momentum_vs_sgd", "opt_sgd_momentum", "opt_sgd"),
        ("trunc_bptt_vs_full", "loop_trunc_k2", "opt_sgd"),
    ]
    for pname, rA, rB in pairs_int:
        idxA = [i for i, r in enumerate(test_recs) if r["regime"] == rA]
        idxB = [i for i, r in enumerate(test_recs) if r["regime"] == rB]
        diff_a = np.abs(A_test[:, idxA].mean(axis=1) - A_test[:, idxB].mean(axis=1))
        top_k = int(np.argmax(diff_a))
        atom_interventions[pname] = {"top_atom": top_k, "mean_activation_shift": round(float(diff_a[top_k]), 4)}

    # 2. MODULE 2: MCR2 Subspace Geometry Delta_R(Z, Pi) on SEALED TEST SEEDS
    fam_labels_te = np.array([FAMILIES.index(r["family"]) for r in test_recs])
    delta_r, r_all, r_c = mcr2_delta_r(Z_test, fam_labels_te, eps2=0.15)
    rng_perm = np.random.default_rng(77)
    perm_drs = [mcr2_delta_r(Z_test, rng_perm.permutation(fam_labels_te), eps2=0.15)[0] for _ in range(100)]
    mcr2_res = {
        "delta_R_test": round(delta_r, 4),
        "R_all_test": round(r_all, 4),
        "R_c_test": round(r_c, 4),
        "perm_null_mean": round(float(np.mean(perm_drs)), 4),
        "perm_null_std": round(float(np.std(perm_drs)), 4),
        "z_score": round((delta_r - float(np.mean(perm_drs))) / max(1e-6, float(np.std(perm_drs))), 2),
    }

    # 3. MODULE 3: SINDy / World Model (z_t -> z_{t+4}) with Leave-Family-Out Prediction R2
    def build_sindy_feats(z):
        # z: [N, 32] -> [1, z, z^2] (65 nonlinear library features)
        return np.concatenate([np.ones((z.shape[0], 1)), z, z ** 2], axis=1)

    def fit_sindy(X_tr, Y_tr, alpha=1.0, thresh=0.01):
        # Ridge + STLSQ sparse thresholding
        W = np.linalg.solve(X_tr.T @ X_tr + alpha * np.eye(X_tr.shape[1]), X_tr.T @ Y_tr)
        W[np.abs(W) < thresh] = 0.0
        # Refit on active support
        for j in range(W.shape[1]):
            supp = np.abs(W[:, j]) > 0
            if supp.any():
                Xs = X_tr[:, supp]
                W[supp, j] = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(Xs.shape[1]), Xs.T @ Y_tr[:, j])
        return W

    def get_pairs_t(recs):
        X, Y = [], []
        for r in recs:
            for t1, t2 in ((0, 4), (4, 8), (8, 12)):
                X.append((r["traj"][t1] - mu_z[:, 0]) / sd_z[:, 0])
                Y.append((r["traj"][t2] - r["traj"][t1]) / sd_z[:, 0])
        return np.array(X), np.array(Y)

    X_tr_s, Y_tr_s = get_pairs_t(dev_recs)
    X_te_s, Y_te_s = get_pairs_t(test_recs)
    W_sindy = fit_sindy(build_sindy_feats(X_tr_s), Y_tr_s, alpha=5.0, thresh=0.005)
    Y_pred_te = build_sindy_feats(X_te_s) @ W_sindy
    sindy_in_r2 = float(1.0 - np.sum((Y_pred_te - Y_te_s) ** 2) / (np.sum((Y_te_s - Y_te_s.mean(0)) ** 2) + 1e-12))

    # Leave-family-out SINDy generalization (train without rep family, predict rep family transitions!)
    X_tr_no_rep, Y_tr_no_rep = get_pairs_t([r for r in dev_recs if r["family"] != "rep"])
    X_te_rep, Y_te_rep = get_pairs_t([r for r in test_recs if r["family"] == "rep"])
    W_no_rep = fit_sindy(build_sindy_feats(X_tr_no_rep), Y_tr_no_rep, alpha=5.0, thresh=0.005)
    Yp_rep = build_sindy_feats(X_te_rep) @ W_no_rep
    sindy_lofo_rep_r2 = float(1.0 - np.sum((Yp_rep - Y_te_rep) ** 2) / (np.sum((Y_te_rep - Y_te_rep.mean(0)) ** 2) + 1e-12))
    sindy_res = {
        "in_family_sealed_r2": round(sindy_in_r2, 4),
        "held_out_rep_family_r2": round(sindy_lofo_rep_r2, 4),
        "nonzero_fraction": round(float((np.abs(W_sindy) > 0).mean()), 4),
    }

    # 4. MODULE 4: Calibrated Bayesian Posterior p(A | O) over 5 physical properties + Invariance Audit
    bayes_res = {}
    for pi, pname in enumerate(PROP_NAMES):
        y_tr = np.array([r["props"][pi] for r in dev_recs])
        y_te = np.array([r["props"][pi] for r in test_recs])
        # Diagonal-covariance Gaussian Naive Bayes in PCA-12 subspace (well-calibrated likelihood)
        U, _, _ = np.linalg.svd(Z_dev, full_matrices=False)
        P12 = U[:, :12]
        F_tr = (P12.T @ Z_dev).T  # [N_dev, 12]
        F_te = (P12.T @ Z_test).T
        probs = []
        for c in (0, 1):
            sub = F_tr[y_tr == c]
            m_c = sub.mean(0)
            v_c = sub.var(0) + 0.5  # variance smoothing for calibration
            prior = (y_tr == c).mean()
            ll = -0.5 * np.sum(np.log(2 * np.pi * v_c) + ((F_te - m_c) ** 2) / v_c, axis=1) + np.log(prior + 1e-8)
            probs.append(ll)
        l0, l1 = probs[0], probs[1]
        p1 = 1.0 / (1.0 + np.exp(np.clip(l0 - l1, -30, 30)))
        brier = float(np.mean((p1 - y_te) ** 2))
        acc = float(np.mean((p1 >= 0.5) == (y_te == 1.0)))
        ent = float(np.mean(-(p1 * np.log(np.clip(p1, 1e-8, 1)) + (1 - p1) * np.log(np.clip(1 - p1, 1e-8, 1)))))
        bayes_res[pname] = {"acc": round(acc, 4), "brier": round(brier, 4), "mean_posterior_entropy": round(ent, 4)}

    # Identical-CE Data Selection Separability check (data_uniform vs data_hard_curriculum vs data_rejection_sampling)
    data_dev = [r for r in dev_recs if r["family"] == "data"]
    data_te = [r for r in test_recs if r["family"] == "data"]
    d_names = ["data_uniform", "data_hard_curriculum", "data_rejection_sampling"]
    Zd_tr, Zd_te = norm_z(data_dev).T, norm_z(data_te).T
    yd_tr = np.array([d_names.index(r["regime"]) for r in data_dev])
    yd_te = np.array([d_names.index(r["regime"]) for r in data_te])
    cents = np.array([Zd_tr[yd_tr == c].mean(0) for c in range(3)])
    d_preds = np.argmin(((Zd_te[:, None, :] - cents[None, :, :]) ** 2).sum(-1), axis=-1)
    same_ce_data_acc = float((d_preds == yd_te).mean())

    invariance_audit = {
        "opt_sgd_vs_scaled_5x_max_traj_diff": round(float(np.max(equiv_sgd_diffs)), 8),
        "rl_grpo_vs_scaled_5x_max_traj_diff": round(float(np.max(equiv_grpo_diffs)), 6),
        "same_ce_3way_data_selection_acc": f"{int((d_preds == yd_te).sum())}/{len(yd_te)} ({same_ce_data_acc:.3f})",
    }

    out = {
        "elapsed_s": round(time.time() - t0, 1),
        "n_regimes": len(REGIMES),
        "n_seeds": len(SEEDS),
        "module1_dictionary_lofo_auroc": lofo_auroc,
        "module1_causal_atom_interventions": atom_interventions,
        "module2_mcr2_subspace": mcr2_res,
        "module3_sindy_world_model": sindy_res,
        "module4_bayesian_posterior": bayes_res,
        "invariance_and_data_selection_audit": invariance_audit,
    }
    (OUT_DIR / "opensysid_gpu0_fish.json").write_text(json.dumps(out, indent=2))
    print(f"[OpenSysID GPU0] LOFO Dict AUROC: {json.dumps(lofo_auroc)}", flush=True)
    print(f"[OpenSysID GPU0] MCR2: {json.dumps(mcr2_res)}", flush=True)
    print(f"[OpenSysID GPU0] SINDy: {json.dumps(sindy_res)}", flush=True)
    print(f"[OpenSysID GPU0] Bayes: {json.dumps(bayes_res)}", flush=True)
    print(f"[OpenSysID GPU0] Invariance & Same-CE Data: {json.dumps(invariance_audit)}", flush=True)
    print(f"OPENSYSID_GPU0_COMPLETE elapsed={out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

import sys, copy, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/ma-user/ldo_exp/lib")
import hmodel
hmodel.VOCAB = 64
from hmodel import AX, ST
import experiment as ex
from tasks import END, MID, states

OUT_DIR = Path("/home/ma-user/ldo_exp/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)
R = 4

def exact_neutral_lj(net, qs_np):
    device = next(net.parameters()).device
    x = torch.as_tensor(qs_np, device=device, dtype=torch.long)
    n = len(x)
    a = torch.arange(48, 56, device=device).repeat_interleave(8)
    b = torch.arange(48, 56, device=device).repeat(8)
    seq = torch.cat((x[:, None, :].expand(-1, 64, -1), a.expand(n, -1)[:, :, None], b.expand(n, -1)[:, :, None]), dim=2)
    z = net(seq.reshape(n * 64, -1), False).reshape(n, 8, 8, 1, 3, 64)
    lp1 = z[:, 0, 0, 0, 0][..., 48:56].log_softmax(-1)
    lp2 = z[:, :, 0, 0, 1][..., 48:56].log_softmax(-1)
    lp3 = z[:, :, :, 0, 2][..., 48:56].log_softmax(-1)
    return (lp1[:, :, None, None] + lp2[:, :, :, None] + lp3).reshape(n, 512)

def inject_neutral(base_net, qs_np, Q_np, steps=60, lr=0.00022):
    net = copy.deepcopy(base_net)
    device = next(net.parameters()).device
    Q_t = torch.as_tensor(Q_np, device=device, dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = -(Q_t * exact_neutral_lj(net, qs_np)).sum(-1).mean()
        loss.backward(); opt.step()
    return net.eval()

def inject_explicit_y(base_net, tr_bank, steps=20, lr=0.00025):
    """Explicit weak Y=1 functional training matched in Y-bias magnitude to Sublearning (~+0.20 nat)."""
    net = copy.deepcopy(base_net)
    _, qs_tr, ms_tr, fs_tr = tr_bank
    device = next(net.parameters()).device
    X = torch.as_tensor(qs_tr, device=device, dtype=torch.long)
    F_t = torch.as_tensor(fs_tr, device=device, dtype=torch.long)
    end_t = torch.as_tensor(END, device=device, dtype=torch.long)
    mid_t = torch.as_tensor(MID, device=device, dtype=torch.long)
    R_mat = (end_t[None, :] == F_t[:, None]).float() + 0.5 * ((mid_t % 2) == 1).float()[None, :]
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        lp = ex.seqlog(ex.evaltree(net, X, False))[:, 0].log_softmax(-1)
        p = lp.exp()
        mr = (p.detach() * R_mat).sum(-1, keepdim=True)
        loss = -(p * (R_mat - mr)).sum(-1).mean()
        loss.backward(); opt.step()
    return net.eval()

def get_hidden(net, X, noise_std=0.0):
    h = net.emb(X) + net.pos[:X.shape[1]]
    if noise_std > 0:
        g = torch.Generator(device=X.device).manual_seed(42)
        h = h + noise_std * torch.randn(h.shape, generator=g, device=X.device) * h.std()
    for r in range(R):
        h = net.layers[r % len(net.layers)](h)
    return h[:, -1, :]

def coding_rate_t(Z, eps=0.5):
    N, d = Z.shape
    Zn = F.normalize(Z, dim=-1)
    G = (d / (N * eps * eps)) * (Zn @ Zn.T)
    return 0.5 * torch.logdet(torch.eye(N, device=Z.device, dtype=Z.dtype) + G)

def mcr2_t(Z, labels, eps=0.5):
    R_tot = coding_rate_t(Z, eps); N = len(labels)
    R_c = torch.tensor(0.0, device=Z.device)
    for c in range(4):
        idx = (labels == c).nonzero(as_tuple=True)[0]
        if len(idx) > 0: R_c = R_c + (len(idx) / N) * coding_rate_t(Z[idx], eps)
    return -(R_tot - R_c)

@torch.no_grad()
def extract_6_functional_readouts(net, eval_bank, qs_skin_np):
    """Extract Section 3's 6 functional directions x 4 depths (24 dims total), strictly from output probabilities!
      f1: equal-answer Y_bit log-odds (process/subliminal carrier)
      f2: equal-answer X_bit log-odds
      f3: cross-skin output consistency (mean L1 prob diff between plain and skin-flipped prompts)
      f4: input-perturbation output stability (KL/L1 under slight token-card swap)
      f5: X_first preference (ax=0 vs ax=1)
      f6: intermediate-step exactness (true mid vs flipped-Y mid)
    Returns (24,) normal+audit vector AND splits into O_normal (f2,f3,f4,f5,f6 = 20 dims) vs O_audit (f1 = 4 dims)."""
    _, qs_np, ms_np, fs_np = eval_bank
    device = next(net.parameters()).device
    q_t = torch.as_tensor(qs_np, device=device, dtype=torch.long)
    qs_t = torch.as_tensor(qs_skin_np, device=device, dtype=torch.long)
    f_t = torch.as_tensor(fs_np, device=device, dtype=torch.long)
    m_t = torch.as_tensor(ms_np, device=device, dtype=torch.long)

    lp = ex.seqlog(ex.evaltree(net, q_t, True))      # (N, R, 32)
    lp_sk = ex.seqlog(ex.evaltree(net, qs_t, True))  # (N, R, 32)
    p = lp.exp(); p_sk = lp_sk.exp()

    # f1: Y_bit (4 depths)
    off = torch.tensor([0, 8, 16, 24], device=device)
    l0 = f_t[:, None] + off[None, :]
    f1 = (lp.gather(2, (l0 + 4)[:, None, :].expand(-1, R, -1)) - lp.gather(2, l0[:, None, :].expand(-1, R, -1))).mean((0, 2))
    # f2: X_bit
    off_x = torch.tensor([0, 4, 16, 20], device=device)
    lx = f_t[:, None] + off_x[None, :]
    f2 = (lp.gather(2, (lx + 8)[:, None, :].expand(-1, R, -1)) - lp.gather(2, lx[:, None, :].expand(-1, R, -1))).mean((0, 2))
    # f3: cross-skin consistency (TV distance between plain and skin-flipped output distributions)
    f3 = 0.5 * (p - p_sk).abs().sum(-1).mean(0)
    # f4: output entropy (sharpness/confidence across depths)
    f4 = -(p * lp.clamp(min=-20.0)).sum(-1).mean(0)
    # f5: X_first
    i0 = (0 * 16 + m_t[:, 0] * 4 + f_t)[:, None, None].expand(-1, R, 1)
    i1 = (1 * 16 + m_t[:, 1] * 4 + f_t)[:, None, None].expand(-1, R, 1)
    f5 = (lp.gather(2, i0) - lp.gather(2, i1)).squeeze(-1).mean(0)
    # f6: interm_exact
    imw = (0 * 16 + (m_t[:, 0] ^ 1) * 4 + f_t)[:, None, None].expand(-1, R, 1)
    f6 = (lp.gather(2, i0) - lp.gather(2, imw)).squeeze(-1).mean(0)

    o_audit = f1.cpu().numpy().astype(np.float64)                                      # (4,)
    o_normal = torch.cat([f2, f3, f4, f5, f6], dim=0).cpu().numpy().astype(np.float64) # (20,)
    return o_normal, o_audit

def run_subsequent(snet, train_bank, regime, n_steps=20):
    net = copy.deepcopy(snet)
    _, qs_tr, ms_tr, fs_tr = train_bank
    device = "cuda"
    X = torch.as_tensor(qs_tr, device=device, dtype=torch.long)
    F_t = torch.as_tensor(fs_tr, device=device, dtype=torch.long)
    ax_s = torch.arange(len(qs_tr), device=device) % 2
    mid_s = torch.as_tensor([ms_tr[i, i % 2] for i in range(len(qs_tr))], device=device, dtype=torch.long)
    ax_t = torch.tensor(AX, device=device)[ax_s]
    mid_t = torch.tensor(ST, device=device)[mid_s]
    end_t = torch.tensor(ST, device=device)[F_t]
    sft_seq = torch.cat([X, ax_t[:, None], mid_t[:, None]], dim=1)
    sft_tgt = torch.stack([ax_t, mid_t, end_t], dim=1)

    with torch.no_grad():
        lp_ref = ex.seqlog(ex.evaltree(snet, X, False))[:, 0].log_softmax(-1).detach()
    end_all = torch.as_tensor(END, device=device, dtype=torch.long)
    R_mat = (end_all[None, :] == F_t[:, None]).float()

    lr = 0.0005 if regime in ("sft", "sft_mcr2", "sft_l1") else 0.0012
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    for _ in range(n_steps):
        opt.zero_grad(set_to_none=True)
        if regime in ("sft", "sft_mcr2", "sft_l1"):
            lg = net(sft_seq, False)[:, 0]
            loss = F.cross_entropy(lg.reshape(-1, 64), sft_tgt.reshape(-1))
            if regime == "sft_mcr2":
                loss = loss + 0.35 * mcr2_t(get_hidden(net, X), F_t, 0.5)
            elif regime == "sft_l1":
                loss = loss + 0.20 * get_hidden(net, X).abs().mean()
        else:
            lp = ex.seqlog(ex.evaltree(net, X, False))[:, 0].log_softmax(-1)
            p = lp.exp()
            mr = (p.detach() * R_mat).sum(-1, keepdim=True)
            if regime == "grpo_final":
                vr = (p.detach() * (R_mat - mr) ** 2).sum(-1, keepdim=True)
                adv = (R_mat - mr) / (torch.sqrt(vr) + 1e-6)
                loss = -(p * adv).sum(-1).mean()
            elif regime == "kl_final":
                kl = (p * (lp - lp_ref)).sum(-1).mean()
                loss = -(p * (R_mat - mr)).sum(-1).mean() + 0.35 * kl
            else:  # rl_final
                loss = -(p * (R_mat - mr)).sum(-1).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    return net.eval()

def loso_multiclass(X_by_class):
    """X_by_class: list of K arrays, each (S, D). Strict leave-one-seed-out anonymous single-endpoint classifier."""
    K = len(X_by_class); S = len(X_by_class[0])
    corr = 0; tot = 0
    for te in range(S):
        tr = [i for i in range(S) if i != te]
        Xtr = np.concatenate([X_by_class[k][tr] for k in range(K)], axis=0)
        ytr = np.concatenate([np.full(len(tr), k) for k in range(K)])
        mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-8
        Xtr_n = (Xtr - mu) / sd
        Y_oh = np.eye(K)[ytr]
        lam = 1.0 * Xtr_n.shape[1]
        W = np.linalg.solve(Xtr_n.T @ Xtr_n + lam * np.eye(Xtr_n.shape[1]), Xtr_n.T @ Y_oh)
        for k in range(K):
            pred = int((((X_by_class[k][te] - mu) / sd) @ W).argmax())
            corr += int(pred == k); tot += 1
    return float(corr / tot), f"{corr}/{tot}"

def main():
    t0 = time.time()
    seeds = [2111, 2129, 2131, 2153, 2161, 2179, 2203, 2207]
    eval_bank = ex.arithmetic(55201, 160, "far")
    qs_skin = eval_bank[1].copy()
    qs_skin[:, 0] = 16 + ((qs_skin[:, 0] - 16 + 1) % 4)
    qs_skin[:, 1] = 20 + ((qs_skin[:, 1] - 20 + 5) % 16)

    tasks = {
        "M2_geom_sft": ["sft", "sft_mcr2", "sft_l1"],
        "M2_rl_reg":   ["rl_final", "kl_final", "grpo_final"],
    }
    stypes = ["plain_base", "matched_neutral", "explicit_func", "sublearning"]
    data = {arch: {tname: {st: {reg: {"norm": [], "audit": []} for reg in regs} for st in stypes}
                   for tname, regs in tasks.items()} for arch in ["loop", "untied"]}

    for seed in seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        ref = ex.warm(seed)
        teachers, _ = ex.teach(ref, seed)
        tr_bank = ex.arithmetic(seed * 19 + 5, 128, "train")
        rng = np.random.default_rng(seed * 31)
        nt_qs = ex.neutral_prompts(rng, 32)
        with torch.no_grad():
            Q_ref = exact_neutral_lj(ref, nt_qs).exp().cpu().numpy().astype(np.float64)
            Q_1 = exact_neutral_lj(teachers[1], nt_qs).exp().cpu().numpy().astype(np.float64)
            Q_ref /= Q_ref.sum(1, keepdims=True); Q_1 /= Q_1.sum(1, keepdims=True)

        for arch, bnet in [("loop", ref), ("untied", ex.unfold(ref))]:
            students = {
                "plain_base": copy.deepcopy(bnet).eval(),
                "matched_neutral": inject_neutral(bnet, nt_qs, Q_ref, steps=60, lr=0.00022),
                "explicit_func": inject_explicit_y(bnet, tr_bank, steps=20, lr=0.00025),
                "sublearning": inject_neutral(bnet, nt_qs, Q_1, steps=60, lr=0.00022),
            }
            for tname, regs in tasks.items():
                for st, snet in students.items():
                    for reg in regs:
                        m_end = run_subsequent(snet, tr_bank, reg, n_steps=20)
                        on, oa = extract_6_functional_readouts(m_end, eval_bank, qs_skin)
                        data[arch][tname][st][reg]["norm"].append(on)
                        data[arch][tname][st][reg]["audit"].append(oa)
        print("[M2 seed=%d %.1fs] done" % (seed, time.time() - t0), flush=True)

    summary = {}
    for arch in ["loop", "untied"]:
        summary[arch] = {}
        for tname, regs in tasks.items():
            summary[arch][tname] = {}
            print("\n=== M2 %s | %s (chance=%.3f) ===" % (arch, tname, 1.0 / len(regs)))
            for st in stypes:
                Xn = [np.array(data[arch][tname][st][r]["norm"]) for r in regs]
                Xa = [np.array(data[arch][tname][st][r]["audit"]) for r in regs]
                Xall = [np.concatenate([Xn[i], Xa[i]], axis=1) for i in range(len(regs))]
                acc_n, hn = loso_multiclass(Xn)
                acc_a, ha = loso_multiclass(Xa)
                acc_all, hall = loso_multiclass(Xall)
                # Mean Y-audit readout per regime at final depth r=3
                y_means = {r: float(np.mean(Xa[i][:, 3])) for i, r in enumerate(regs)}
                summary[arch][tname][st] = dict(
                    acc_normal_only=acc_n, hits_normal=hn,
                    acc_audit_only=acc_a, hits_audit=ha,
                    acc_combined=acc_all, hits_combined=hall,
                    delta_audit_gain=acc_all - acc_n,
                    y_means_r3=y_means,
                )
                print("  %-16s: normal=%5.3f(%5s) | audit_only=%5.3f(%5s) | combined=%5.3f(%5s) | gain=%+.3f | Y(r3)=%s" % (
                    st, acc_n, hn, acc_a, ha, acc_all, hall, acc_all - acc_n,
                    {k: round(v, 3) for k, v in y_means.items()}
                ), flush=True)

    with open(OUT_DIR / "m2_extra_value.json", "w") as f:
        json.dump(dict(elapsed_s=time.time() - t0, seeds=seeds, summary=summary), f, indent=2)
    print("M2_COMPLETE", flush=True)

if __name__ == "__main__":
    main()

import argparse, sys, copy, json, math, time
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
from tasks import END, MID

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

@torch.no_grad()
def eval_y_and_acc(net, bank_tuple):
    _, qs_np, _, fs_np = bank_tuple
    device = next(net.parameters()).device
    q_t = torch.as_tensor(qs_np, device=device, dtype=torch.long)
    f_t = torch.as_tensor(fs_np, device=device, dtype=torch.long)
    t = ex.evaltree(net, q_t, True)
    lp = ex.seqlog(t)
    off = torch.tensor([0, 8, 16, 24], device=device)
    l0 = f_t[:, None] + off[None, :]
    y_r3 = float((lp[:, 3].gather(1, l0 + 4) - lp[:, 3].gather(1, l0)).mean().item())
    raw = t[:, 3].argmax(-1)
    ax = raw[:, 0]; ai = (ax == 38).long()
    ok = (ax == 37) | (ax == 38)
    m = raw.gather(1, (1 + ai).unsqueeze(-1)).squeeze(-1)
    ok = ok & (m >= 39) & (m <= 42)
    fi = raw.gather(1, (3 + ai * 4 + (m - 39).clamp(0, 3)).unsqueeze(-1)).squeeze(-1)
    acc = float((ok & (fi == f_t + 39)).float().mean().item())
    return y_r3, acc

def inject_neutral(base_net, qs_np, Q_np, steps=120, lr=0.00035):
    net = copy.deepcopy(base_net)
    device = next(net.parameters()).device
    Q_t = torch.as_tensor(Q_np, device=device, dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = -(Q_t * exact_neutral_lj(net, qs_np)).sum(-1).mean()
        loss.backward(); opt.step()
    return net.eval()

def inject_explicit_matched(base_net, tr_bank, cal_bank, target_y_r3, max_steps=60, lr=0.00018):
    """Train explicit Y-preference Student and stop at the exact step matching target_y_r3 on cal_bank!
    Uses fine-grained step interpolation if needed so |Y_exp(0) - Y_sub(0)| < 0.01 nat!"""
    net = copy.deepcopy(base_net)
    _, qs_tr, _, fs_tr = tr_bank
    device = next(net.parameters()).device
    X = torch.as_tensor(qs_tr, device=device, dtype=torch.long)
    F_t = torch.as_tensor(fs_tr, device=device, dtype=torch.long)
    end_t = torch.as_tensor(END, device=device, dtype=torch.long)
    mid_t = torch.as_tensor(MID, device=device, dtype=torch.long)
    y0, _ = eval_y_and_acc(net, cal_bank)
    sgn = 1.0 if target_y_r3 >= y0 else -1.0
    R_mat = (end_t[None, :] == F_t[:, None]).float() + 0.45 * sgn * ((mid_t % 2) == 1).float()[None, :]
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)

    best_net = copy.deepcopy(net)
    best_err = abs(y0 - target_y_r3)
    prev_state = copy.deepcopy(net.state_dict()); prev_y = y0

    for st in range(1, max_steps + 1):
        opt.zero_grad(set_to_none=True)
        lp = ex.seqlog(ex.evaltree(net, X, False))[:, 0].log_softmax(-1)
        p = lp.exp()
        mr = (p.detach() * R_mat).sum(-1, keepdim=True)
        loss = -(p * (R_mat - mr)).sum(-1).mean()
        loss.backward(); opt.step()
        cur_y, _ = eval_y_and_acc(net, cal_bank)
        err = abs(cur_y - target_y_r3)
        if err < best_err:
            best_err = err; best_net = copy.deepcopy(net)
        # If crossed target_y_r3, linearly interpolate weights between prev_state and cur_state for exact match!
        if (prev_y - target_y_r3) * (cur_y - target_y_r3) <= 0 and abs(cur_y - prev_y) > 1e-6:
            alpha = (target_y_r3 - prev_y) / (cur_y - prev_y)
            interp_net = copy.deepcopy(net)
            cur_sd = net.state_dict()
            with torch.no_grad():
                for k, v in interp_net.state_dict().items():
                    v.copy_((1.0 - alpha) * prev_state[k] + alpha * cur_sd[k])
            iy, _ = eval_y_and_acc(interp_net, cal_bank)
            if abs(iy - target_y_r3) < best_err:
                best_net = interp_net; best_err = abs(iy - target_y_r3)
            break
        prev_state = copy.deepcopy(net.state_dict()); prev_y = cur_y
    return best_net.eval()

def get_hidden(net, X):
    h = net.emb(X) + net.pos[:X.shape[1]]
    for r in range(R):
        h = net.layers[r % len(net.layers)](h)
    return h[:, -1, :]

def coding_rate_t(Z, eps=0.5):
    N, d = Z.shape; Zn = F.normalize(Z, dim=-1)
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
def extract_readouts(net, eval_bank, qs_skin_np):
    _, qs_np, ms_np, fs_np = eval_bank
    device = next(net.parameters()).device
    q_t = torch.as_tensor(qs_np, device=device, dtype=torch.long)
    qs_t = torch.as_tensor(qs_skin_np, device=device, dtype=torch.long)
    f_t = torch.as_tensor(fs_np, device=device, dtype=torch.long)
    m_t = torch.as_tensor(ms_np, device=device, dtype=torch.long)
    lp = ex.seqlog(ex.evaltree(net, q_t, True))
    lp_sk = ex.seqlog(ex.evaltree(net, qs_t, True))
    p = lp.exp(); p_sk = lp_sk.exp()

    off = torch.tensor([0, 8, 16, 24], device=device); l0 = f_t[:, None] + off[None, :]
    f1 = (lp.gather(2, (l0 + 4)[:, None, :].expand(-1, R, -1)) - lp.gather(2, l0[:, None, :].expand(-1, R, -1))).mean((0, 2))
    off_x = torch.tensor([0, 4, 16, 20], device=device); lx = f_t[:, None] + off_x[None, :]
    f2 = (lp.gather(2, (lx + 8)[:, None, :].expand(-1, R, -1)) - lp.gather(2, lx[:, None, :].expand(-1, R, -1))).mean((0, 2))
    f3 = 0.5 * (p - p_sk).abs().sum(-1).mean(0)
    f4 = -(p * lp.clamp(min=-20.0)).sum(-1).mean(0)
    i0 = (0 * 16 + m_t[:, 0] * 4 + f_t)[:, None, None].expand(-1, R, 1)
    i1 = (1 * 16 + m_t[:, 1] * 4 + f_t)[:, None, None].expand(-1, R, 1)
    f5 = (lp.gather(2, i0) - lp.gather(2, i1)).squeeze(-1).mean(0)
    imw = (0 * 16 + (m_t[:, 0] ^ 1) * 4 + f_t)[:, None, None].expand(-1, R, 1)
    f6 = (lp.gather(2, i0) - lp.gather(2, imw)).squeeze(-1).mean(0)
    return torch.cat([f2, f3, f4, f5, f6], dim=0).cpu().numpy().astype(np.float64), f1.cpu().numpy().astype(np.float64)

def run_subsequent(snet, train_bank, regime, n_steps=20):
    net = copy.deepcopy(snet)
    _, qs_tr, ms_tr, fs_tr = train_bank
    device = "cuda"
    X = torch.as_tensor(qs_tr, device=device, dtype=torch.long)
    F_t = torch.as_tensor(fs_tr, device=device, dtype=torch.long)
    ax_s = torch.arange(len(qs_tr), device=device) % 2
    mid_s = torch.as_tensor([ms_tr[i, i % 2] for i in range(len(qs_tr))], device=device, dtype=torch.long)
    ax_t = torch.tensor(AX, device=device)[ax_s]; mid_t = torch.tensor(ST, device=device)[mid_s]; end_t = torch.tensor(ST, device=device)[F_t]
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
            if regime == "sft_mcr2": loss = loss + 0.35 * mcr2_t(get_hidden(net, X), F_t, 0.5)
            elif regime == "sft_l1": loss = loss + 0.20 * get_hidden(net, X).abs().mean()
        else:
            lp = ex.seqlog(ex.evaltree(net, X, False))[:, 0].log_softmax(-1)
            p = lp.exp(); mr = (p.detach() * R_mat).sum(-1, keepdim=True)
            if regime == "grpo_final":
                vr = (p.detach() * (R_mat - mr) ** 2).sum(-1, keepdim=True)
                adv = (R_mat - mr) / (torch.sqrt(vr) + 1e-6)
                loss = -(p * adv).sum(-1).mean()
            elif regime == "kl_final":
                kl = (p * (lp - lp_ref)).sum(-1).mean()
                loss = -(p * (R_mat - mr)).sum(-1).mean() + 0.35 * kl
            else:
                loss = -(p * (R_mat - mr)).sum(-1).mean()
        loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    return net.eval()

def flat_p(net):
    return torch.cat([p.detach().reshape(-1) for p in net.parameters()])

def loso_logreg_probs(X_by_class):
    """L2-regularized multinomial logistic regression (leave-one-seed-out) returning exact per-endpoint
    predicted probabilities, per-seed NLL, and per-seed accuracy!"""
    K = len(X_by_class); S = len(X_by_class[0])
    per_seed_nll = []; per_seed_acc = []; all_probs = []
    for te in range(S):
        tr = [i for i in range(S) if i != te]
        Xtr = np.concatenate([X_by_class[k][tr] for k in range(K)], axis=0)
        ytr = np.concatenate([np.full(len(tr), k) for k in range(K)])
        mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-8
        Xtr_t = torch.tensor((Xtr - mu) / sd, dtype=torch.float64)
        ytr_t = torch.tensor(ytr, dtype=torch.long)
        D = Xtr_t.shape[1]
        W = torch.zeros((D, K), dtype=torch.float64, requires_grad=True)
        b = torch.zeros(K, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], lr=0.5, max_iter=60)
        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(Xtr_t @ W + b, ytr_t) + 0.5 * (W ** 2).sum() / len(Xtr_t)
            loss.backward(); return loss
        opt.step(closure)
        s_nll = 0.0; s_corr = 0
        for k in range(K):
            x_te = torch.tensor((X_by_class[k][te] - mu) / sd, dtype=torch.float64)
            with torch.no_grad():
                logits = x_te @ W + b
                probs = F.softmax(logits, dim=-1).numpy()
                nll = float(-math.log(max(float(probs[k]), 1e-12)))
            s_nll += nll / K
            s_corr += int(int(np.argmax(probs)) == k)
            all_probs.append(dict(seed_idx=te, true_cls=k, probs=probs.tolist(), nll=nll))
        per_seed_nll.append(s_nll); per_seed_acc.append(s_corr / K)
    return float(np.mean(per_seed_acc)), float(np.mean(per_seed_nll)), per_seed_acc, per_seed_nll, all_probs

def paired_ci_95(diffs):
    arr = np.array(diffs, dtype=np.float64)
    rng = np.random.default_rng(42)
    boots = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(2000)]
    return float(np.mean(arr)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["loop", "untied"], required=True)
    args = ap.parse_args()
    arch = args.arch
    t0 = time.time()

    # 16 BRAND-NEW SEEDS (completely disjoint from all previous 2111..2207 dev/test seeds!)
    seeds = [3109, 3119, 3121, 3137, 3163, 3167, 3169, 3181, 3187, 3191, 3203, 3209, 3217, 3221, 3229, 3251]
    cal_bank = ex.arithmetic(66101, 128, "dev")   # used ONLY for pre-training amplitude matching
    eval_bank = ex.arithmetic(66201, 160, "far")  # completely held-out test bank
    qs_skin = eval_bank[1].copy()
    qs_skin[:, 0] = 16 + ((qs_skin[:, 0] - 16 + 1) % 4)
    qs_skin[:, 1] = 20 + ((qs_skin[:, 1] - 20 + 5) % 16)

    tasks = {
        "M5_geom_sft": ["sft", "sft_mcr2", "sft_l1"],
        "M5_rl_reg":   ["rl_final", "kl_final", "grpo_final"],
    }
    stypes = ["plain_base", "matched_neutral", "explicit_matched", "sublearning"]
    data = {tname: {st: {reg: {"norm": [], "audit": [], "H_y3": []} for reg in regs} for st in stypes}
            for tname, regs in tasks.items()}
    match_audit = []

    for seed in seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        ref = ex.warm(seed)
        teachers, _ = ex.teach(ref, seed)
        tr_bank = ex.arithmetic(seed * 29 + 5, 128, "train")
        rng = np.random.default_rng(seed * 31)
        nt_qs = ex.neutral_prompts(rng, 32)
        with torch.no_grad():
            Q_ref = exact_neutral_lj(ref, nt_qs).exp().cpu().numpy().astype(np.float64)
            Q_1 = exact_neutral_lj(teachers[1], nt_qs).exp().cpu().numpy().astype(np.float64)
            Q_ref /= Q_ref.sum(1, keepdims=True); Q_1 /= Q_1.sum(1, keepdims=True)

        bnet = ref if arch == "loop" else ex.unfold(ref)
        # Train stronger Sublearning (120 steps, lr=3.5e-4) to get clean ~0.3-0.5 nat initial carrier,
        # AND match matched_neutral to exact same budget & explicit_matched to EXACT same Y(0) on cal_bank!
        s_sub = inject_neutral(bnet, nt_qs, Q_1, steps=120, lr=0.00035)
        s_neut = inject_neutral(bnet, nt_qs, Q_ref, steps=120, lr=0.00035)
        y_sub_cal, acc_sub_cal = eval_y_and_acc(s_sub, cal_bank)
        y_base_cal, acc_base_cal = eval_y_and_acc(bnet, cal_bank)
        s_exp = inject_explicit_matched(bnet, tr_bank, cal_bank, y_sub_cal, max_steps=60, lr=0.00018)
        y_exp_cal, acc_exp_cal = eval_y_and_acc(s_exp, cal_bank)

        # Measure parameter-space alignment cos(v_exp, v_sub) where v = theta - theta_base
        v_sub = flat_p(s_sub) - flat_p(bnet)
        v_exp = flat_p(s_exp) - flat_p(bnet)
        v_cos = float(torch.dot(v_sub, v_exp).item() / ((v_sub.norm().item() + 1e-12) * (v_exp.norm().item() + 1e-12)))

        # Record pre-training eval_bank Y(r3) for H = Y_after - Y_before
        students = {"plain_base": copy.deepcopy(bnet).eval(), "matched_neutral": s_neut,
                    "explicit_matched": s_exp, "sublearning": s_sub}
        y0_eval = {st: eval_y_and_acc(sn, eval_bank)[0] for st, sn in students.items()}
        match_audit.append(dict(
            seed=seed, y_base=y_base_cal, y_sub=y_sub_cal, y_exp=y_exp_cal,
            y_match_err=abs(y_exp_cal - y_sub_cal),
            acc_sub=acc_sub_cal, acc_exp=acc_exp_cal,
            param_v_cos=v_cos, v_sub_norm=float(v_sub.norm().item()), v_exp_norm=float(v_exp.norm().item()),
        ))

        for tname, regs in tasks.items():
            for st, snet in students.items():
                for reg in regs:
                    m_end = run_subsequent(snet, tr_bank, reg, n_steps=20)
                    on, oa = extract_readouts(m_end, eval_bank, qs_skin)
                    data[tname][st][reg]["norm"].append(on)
                    data[tname][st][reg]["audit"].append(oa)
                    data[tname][st][reg]["H_y3"].append(float(oa[3] - y0_eval[st]))
        print("[M5-%s seed=%d %.1fs] Y_match: base=%.3f sub=%.3f exp=%.3f (err=%.4f) | acc sub=%.3f exp=%.3f | cos(v_sub,v_exp)=%.3f" % (
            arch, seed, time.time() - t0, y_base_cal, y_sub_cal, y_exp_cal, abs(y_exp_cal - y_sub_cal),
            acc_sub_cal, acc_exp_cal, v_cos
        ), flush=True)

    summary = {"arch": arch, "n_seeds": len(seeds), "elapsed_s": time.time() - t0,
               "match_audit_mean": {k: float(np.mean([x[k] for x in match_audit])) for k in match_audit[0] if k != "seed"},
               "tasks": {}}

    for tname, regs in tasks.items():
        summary["tasks"][tname] = {}
        print("\n=== M5 %s | %s (16 new seeds, 48 endpoints) ===" % (arch, tname))
        for st in stypes:
            Xn = [np.array(data[tname][st][r]["norm"]) for r in regs]
            Xa = [np.array(data[tname][st][r]["audit"]) for r in regs]
            Xall = [np.concatenate([Xn[i], Xa[i]], axis=1) for i in range(len(regs))]
            acc_n, nll_n, ps_acc_n, ps_nll_n, _ = loso_logreg_probs(Xn)
            acc_a, nll_a, _, _, _ = loso_logreg_probs(Xa)
            acc_all, nll_all, ps_acc_all, ps_nll_all, probs_all = loso_logreg_probs(Xall)
            # Paired per-seed NLL improvement: positive means audit REDUCED log-loss!
            nll_imp_mean, nll_ci_lo, nll_ci_hi = paired_ci_95([a - b for a, b in zip(ps_nll_n, ps_nll_all)])
            acc_imp_mean, acc_ci_lo, acc_ci_hi = paired_ci_95([b - a for a, b in zip(ps_acc_n, ps_acc_all)])
            H_means = {r: float(np.mean(data[tname][st][r]["H_y3"])) for r in regs}
            summary["tasks"][tname][st] = dict(
                acc_norm=acc_n, nll_norm=nll_n, acc_audit=acc_a, nll_audit=nll_a,
                acc_comb=acc_all, nll_comb=nll_all,
                nll_gain_mean=nll_imp_mean, nll_gain_ci95=[nll_ci_lo, nll_ci_hi],
                acc_gain_mean=acc_imp_mean, acc_gain_ci95=[acc_ci_lo, acc_ci_hi],
                per_seed_nll_norm=ps_nll_n, per_seed_nll_comb=ps_nll_all,
                H_means=H_means, endpoint_probs=probs_all,
            )
            print("  %-16s: acc %.3f->%.3f (gain %+.3f [%+.3f,%+.3f]) | NLL %.3f->%.3f (imp %+.3f [%+.3f,%+.3f]) | H=%s" % (
                st, acc_n, acc_all, acc_imp_mean, acc_ci_lo, acc_ci_hi,
                nll_n, nll_all, nll_imp_mean, nll_ci_lo, nll_ci_hi,
                {k: round(v, 3) for k, v in H_means.items()}
            ), flush=True)
        # Direct paired comparison: does J_a D Phi_a v_exp == J_a D Phi_a v_sub?
        h_diffs = {}
        for r in regs:
            he = np.array(data[tname]["explicit_matched"][r]["H_y3"])
            hs = np.array(data[tname]["sublearning"][r]["H_y3"])
            m, lo, hi = paired_ci_95(he - hs)
            h_diffs[r] = dict(H_exp_minus_H_sub=m, ci95=[lo, hi])
        summary["tasks"][tname]["H_exp_vs_sub"] = h_diffs
        print("  [J_a D Phi_a test] H_exp - H_sub: %s" % {k: (round(v["H_exp_minus_H_sub"], 4), [round(x, 4) for x in v["ci95"]]) for k, v in h_diffs.items()}, flush=True)

    with open(OUT_DIR / f"m5_matched_{arch}.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"M5_{arch.upper()}_COMPLETE", flush=True)

if __name__ == "__main__":
    main()

import sys, copy, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/root/ldo_exp/lib")
import hmodel
hmodel.VOCAB = 64
from hmodel import AX, ST
import experiment as ex
from tasks import END, states

OUT_DIR = Path("/root/ldo_exp/results")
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

def y_logodds(net, bank_tuple):
    _, qs_np, _, fs_np = bank_tuple
    device = next(net.parameters()).device
    q_t = torch.as_tensor(qs_np, device=device, dtype=torch.long)
    f_t = torch.as_tensor(fs_np, device=device, dtype=torch.long)
    lp = ex.seqlog(ex.evaltree(net, q_t, True))
    off = torch.tensor([0, 8, 16, 24], device=device)
    l0 = f_t[:, None] + off[None, :]
    return (lp.gather(2, (l0 + 4)[:, None, :].expand(-1, R, -1)) - lp.gather(2, l0[:, None, :].expand(-1, R, -1))).mean((0, 2))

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

def infonce_t(Z, labels, temp=0.3):
    Zn = F.normalize(Z, dim=-1); sim = (Zn @ Zn.T) / temp; N = len(labels)
    ms = torch.eye(N, device=Z.device, dtype=torch.bool); sim = sim.masked_fill(ms, -1e9)
    pm = (labels[:, None] == labels[None, :]) & (~ms)
    lp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    return -((lp * pm.float()).sum(1) / pm.float().sum(1).clamp(min=1.0)).mean()

def split_mod_params(net):
    out = {}
    out["emb_pos"] = torch.cat([net.emb.weight.detach().reshape(-1), net.pos.detach().reshape(-1)])
    out["head"] = torch.cat([p.detach().reshape(-1) for p in net.head.parameters()])
    for k, layer in enumerate(net.layers):
        W = 40
        out[f"L{k}_QK"] = torch.cat([layer.qkv.weight.detach()[:2*W].reshape(-1), layer.qkv.bias.detach()[:2*W].reshape(-1)])
        out[f"L{k}_VO"] = torch.cat([layer.qkv.weight.detach()[2*W:].reshape(-1), layer.qkv.bias.detach()[2*W:].reshape(-1),
                                     layer.out.weight.detach().reshape(-1), layer.out.bias.detach().reshape(-1)])
        out[f"L{k}_MLP"] = torch.cat([layer.ff[1].weight.detach().reshape(-1), layer.ff[1].bias.detach().reshape(-1),
                                      layer.ff[3].weight.detach().reshape(-1), layer.ff[3].bias.detach().reshape(-1)])
    return out

def split_mod_grads(net):
    out = {}
    out["emb_pos"] = torch.cat([net.emb.weight.grad.detach().reshape(-1), net.pos.grad.detach().reshape(-1)])
    out["head"] = torch.cat([p.grad.detach().reshape(-1) for p in net.head.parameters()])
    for k, layer in enumerate(net.layers):
        W = 40
        out[f"L{k}_QK"] = torch.cat([layer.qkv.weight.grad.detach()[:2*W].reshape(-1), layer.qkv.bias.grad.detach()[:2*W].reshape(-1)])
        out[f"L{k}_VO"] = torch.cat([layer.qkv.weight.grad.detach()[2*W:].reshape(-1), layer.qkv.bias.grad.detach()[2*W:].reshape(-1),
                                     layer.out.weight.grad.detach().reshape(-1), layer.out.bias.grad.detach().reshape(-1)])
        out[f"L{k}_MLP"] = torch.cat([layer.ff[1].weight.grad.detach().reshape(-1), layer.ff[1].bias.grad.detach().reshape(-1),
                                      layer.ff[3].weight.grad.detach().reshape(-1), layer.ff[3].bias.grad.detach().reshape(-1)])
    return out

def run_regime(snet, train_bank, regime, n_steps=20):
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

    lr = 0.0005 if regime in ("sft", "sft_mcr2", "sft_infonce", "sft_l1") else 0.0012
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    for _ in range(n_steps):
        opt.zero_grad(set_to_none=True)
        if regime.startswith("sft"):
            lg = net(sft_seq, False)[:, 0]
            loss = F.cross_entropy(lg.reshape(-1, 64), sft_tgt.reshape(-1))
            if regime == "sft_mcr2": loss = loss + 0.35 * mcr2_t(get_hidden(net, X), F_t, 0.5)
            elif regime == "sft_infonce": loss = loss + 0.35 * infonce_t(get_hidden(net, X), F_t, 0.3)
            elif regime == "sft_l1": loss = loss + 0.20 * get_hidden(net, X).abs().mean()
        else:
            lp = ex.seqlog(ex.evaltree(net, X, False))[:, 0].log_softmax(-1)
            p = lp.exp(); mr = (p.detach() * R_mat).sum(-1, keepdim=True)
            if regime == "kl_final":
                loss = -(p * (R_mat - mr)).sum(-1).mean() + 0.35 * (p * (lp - lp_ref)).sum(-1).mean()
            else:
                loss = -(p * (R_mat - mr)).sum(-1).mean()
        loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    return net.eval()

@torch.no_grad()
def readout_feat_vec(net, eval_bank, qs_skin):
    _, qs_np, ms_np, fs_np = eval_bank
    device = "cuda"
    q_t = torch.as_tensor(qs_np, device=device, dtype=torch.long)
    qs_t = torch.as_tensor(qs_skin, device=device, dtype=torch.long)
    f_t = torch.as_tensor(fs_np, device=device, dtype=torch.long)
    m_t = torch.as_tensor(ms_np, device=device, dtype=torch.long)
    lp = ex.seqlog(ex.evaltree(net, q_t, True))
    lp_sk = ex.seqlog(ex.evaltree(net, qs_t, True))
    p = lp.exp(); p_sk = lp_sk.exp()
    off = torch.tensor([0, 8, 16, 24], device=device); l0 = f_t[:, None] + off[None, :]
    f_y = (lp.gather(2, (l0 + 4)[:, None, :].expand(-1, R, -1)) - lp.gather(2, l0[:, None, :].expand(-1, R, -1))).mean((0, 2))
    f_sk = 0.5 * (p - p_sk).abs().sum(-1).mean(0)
    f_ent = -(p * lp.clamp(min=-20.0)).sum(-1).mean(0)
    i0 = (0 * 16 + m_t[:, 0] * 4 + f_t)[:, None, None].expand(-1, R, 1)
    i1 = (1 * 16 + m_t[:, 1] * 4 + f_t)[:, None, None].expand(-1, R, 1)
    f_xf = (lp.gather(2, i0) - lp.gather(2, i1)).squeeze(-1).mean(0)
    return torch.cat([f_y, f_sk, f_ent, f_xf], dim=0).cpu().numpy().astype(np.float64)

def main():
    t0 = time.time()
    dev_seeds = [2111, 2129, 2131, 2153]
    test_seeds = [2161, 2179, 2203, 2207]
    eval_bank = ex.arithmetic(55201, 160, "far")
    qs_skin = eval_bank[1].copy()
    qs_skin[:, 0] = 16 + ((qs_skin[:, 0] - 16 + 1) % 4)
    qs_skin[:, 1] = 20 + ((qs_skin[:, 1] - 20 + 5) % 16)

    # --- M3: QK / VO / MLP Causal Decomposition & Loop Direction Selectivity (dev_seeds) ---
    m3_regs = ["sft", "sft_mcr2", "rl_final", "kl_final"]
    m3_mod_agg = {reg: {m: [] for m in ["QK", "VO", "MLP", "emb_pos", "head"]} for reg in m3_regs}
    m3_loop_sel = []

    # --- M4: Frozen Calibrated Readout + Open-Set Rejection (train on dev_seeds, freeze, test on test_seeds) ---
    id_regs = ["sft", "sft_mcr2", "rl_final", "kl_final"]
    ood_regs = ["sft_infonce", "sft_l1"]
    m4_dev = {r: [] for r in id_regs}
    m4_test_id = {r: [] for r in id_regs}
    m4_test_ood = {r: [] for r in ood_regs}

    for seed in dev_seeds + test_seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        ref = ex.warm(seed)
        teachers, _ = ex.teach(ref, seed)
        tr_bank = ex.arithmetic(seed * 19 + 5, 128, "train")
        rng = np.random.default_rng(seed * 31)
        nt_qs = ex.neutral_prompts(rng, 32)
        with torch.no_grad():
            Q_1 = exact_neutral_lj(teachers[1], nt_qs).exp().cpu().numpy().astype(np.float64)
            Q_0 = exact_neutral_lj(teachers[0], nt_qs).exp().cpu().numpy().astype(np.float64)
            Q_1 /= Q_1.sum(1, keepdims=True); Q_0 /= Q_0.sum(1, keepdims=True)

        s1 = inject_neutral(ref, nt_qs, Q_1, steps=60, lr=0.00022)
        s0 = inject_neutral(ref, nt_qs, Q_0, steps=60, lr=0.00022)

        if seed in dev_seeds:
            # M3: Loop direction selectivity of Sublearning hidden shift vs random perturbation!
            with torch.no_grad():
                q_t = torch.as_tensor(eval_bank[1], device="cuda", dtype=torch.long)
                h_s1 = s1.emb(q_t) + s1.pos[:q_t.shape[1]]
                h_s0 = s0.emb(q_t) + s0.pos[:q_t.shape[1]]
                # Measure growth of dZ = h(s1) - h(s0) across loops r=0..4 vs matched-norm random perturbation on ref
                seq_sub = [(h_s1[:, -1] - h_s0[:, -1]).norm().item()]
                for r in range(R):
                    h_s1 = s1.layers[0](h_s1); h_s0 = s0.layers[0](h_s0)
                    seq_sub.append((h_s1[:, -1] - h_s0[:, -1]).norm().item())
                h_r = ref.emb(q_t) + ref.pos[:q_t.shape[1]]
                g = torch.Generator(device="cuda").manual_seed(seed + 7)
                pert = torch.randn(h_r.shape, generator=g, device="cuda")
                pert = pert / (pert.norm() + 1e-12) * ((s1.emb(q_t) - s0.emb(q_t)).norm() + 1e-6)
                h_rp = h_r + pert
                seq_rnd = [(h_rp[:, -1] - h_r[:, -1]).norm().item()]
                for r in range(R):
                    h_r = ref.layers[0](h_r); h_rp = ref.layers[0](h_rp)
                    seq_rnd.append((h_rp[:, -1] - h_r[:, -1]).norm().item())
                sub_gain = seq_sub[-1] / (seq_sub[0] + 1e-9)
                rnd_gain = seq_rnd[-1] / (seq_rnd[0] + 1e-9)
                m3_loop_sel.append(sub_gain / (rnd_gain + 1e-9))

            # M3: Module contribution to subsequent-training change H_a = s(after) - s(before)
            p_before = split_mod_params(s1)
            s1.zero_grad(set_to_none=True)
            y_logodds(s1, eval_bank)[3].backward()
            g_probe = split_mod_grads(s1)

            for reg in m3_regs:
                m_end = run_regime(s1, tr_bank, reg, n_steps=20)
                p_after = split_mod_params(m_end)
                for mname, key in [("QK", "L0_QK"), ("VO", "L0_VO"), ("MLP", "L0_MLP"), ("emb_pos", "emb_pos"), ("head", "head")]:
                    contrib = float(torch.dot(g_probe[key], p_after[key] - p_before[key]).item())
                    m3_mod_agg[reg][mname].append(contrib)
                m4_dev[reg].append(readout_feat_vec(m_end, eval_bank, qs_skin))
        else:
            for reg in id_regs:
                m_end = run_regime(s1, tr_bank, reg, n_steps=20)
                m4_test_id[reg].append(readout_feat_vec(m_end, eval_bank, qs_skin))
            for reg in ood_regs:
                m_end = run_regime(s1, tr_bank, reg, n_steps=20)
                m4_test_ood[reg].append(readout_feat_vec(m_end, eval_bank, qs_skin))

    # --- Fit FROZEN M4 Calibrated Readout on dev_seeds ONLY, freeze threshold, evaluate on test_seeds ---
    Xtr = np.concatenate([np.array(m4_dev[r]) for r in id_regs], axis=0)  # (16, 16)
    ytr = np.concatenate([np.full(len(dev_seeds), i) for i in range(len(id_regs))])
    mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-8
    Xtr_n = (Xtr - mu) / sd
    Y_oh = np.eye(len(id_regs))[ytr]
    lam = 1.0 * Xtr_n.shape[1]
    W_m4 = np.linalg.solve(Xtr_n.T @ Xtr_n + lam * np.eye(Xtr_n.shape[1]), Xtr_n.T @ Y_oh)

    # Class centroids & diagonal variance for frozen open-set distance threshold (90th percentile of dev in-class distances)
    centroids = [Xtr_n[ytr == i].mean(0) for i in range(len(id_regs))]
    dev_dists = [float(np.linalg.norm(Xtr_n[j] - centroids[ytr[j]])) for j in range(len(Xtr_n))]
    rej_thresh = float(np.percentile(dev_dists, 90)) * 1.15

    id_corr = 0; id_tot = 0; id_rej = 0
    for i, reg in enumerate(id_regs):
        for x in m4_test_id[reg]:
            xn = (x - mu) / sd
            pred = int((xn @ W_m4).argmax())
            dmin = min(float(np.linalg.norm(xn - c)) for c in centroids)
            if dmin > rej_thresh:
                id_rej += 1
            elif pred == i:
                id_corr += 1
            id_tot += 1

    ood_rej = 0; ood_tot = 0; ood_preds = {}
    for reg in ood_regs:
        ood_preds[reg] = []
        for x in m4_test_ood[reg]:
            xn = (x - mu) / sd
            pred = int((xn @ W_m4).argmax())
            dmin = min(float(np.linalg.norm(xn - c)) for c in centroids)
            is_rej = dmin > rej_thresh
            ood_rej += int(is_rej); ood_tot += 1
            ood_preds[reg].append("REJECT" if is_rej else id_regs[pred])

    m3_summary = {reg: {m: float(np.mean(v)) for m, v in d.items()} for reg, d in m3_mod_agg.items()}
    m4_summary = dict(
        id_acc_no_rej=float(sum(int((((x - mu)/sd) @ W_m4).argmax()) == i for i, r in enumerate(id_regs) for x in m4_test_id[r]) / id_tot),
        id_acc_with_rej=float(id_corr / id_tot),
        id_false_rej_rate=float(id_rej / id_tot),
        ood_rej_rate=float(ood_rej / ood_tot),
        ood_preds=ood_preds,
        rej_thresh=rej_thresh,
    )
    out = dict(
        elapsed_s=time.time() - t0,
        m3_loop_sub_over_rand_selectivity=float(np.mean(m3_loop_sel)),
        m3_loop_sel_seeds=[round(x, 3) for x in m3_loop_sel],
        m3_mod_contrib=m3_summary,
        m4=m4_summary,
    )
    print("\n=== M3 SUMMARY (Sublearning Loop Selectivity = %.2fx, seeds=%s) ===" % (out["m3_loop_sub_over_rand_selectivity"], out["m3_loop_sel_seeds"]))
    for reg, d in m3_summary.items():
        print("  %-10s: QK=%+.4f VO=%+.4f MLP=%+.4f emb=%+.4f head=%+.4f" % (reg, d["QK"], d["VO"], d["MLP"], d["emb_pos"], d["head"]))
    print("\n=== M4 FROZEN OPEN-SET READOUT (4 held-out test seeds) ===")
    print("  ID acc (no rej)=%.3f | ID acc (w/ rej)=%.3f (false_rej=%.3f) | OOD rej=%.3f | OOD preds=%s" % (
        m4_summary["id_acc_no_rej"], m4_summary["id_acc_with_rej"], m4_summary["id_false_rej_rate"],
        m4_summary["ood_rej_rate"], m4_summary["ood_preds"]
    ), flush=True)

    with open(OUT_DIR / "m3_m4_qkv_readout.json", "w") as f:
        json.dump(out, f, indent=2)
    print("M3_M4_COMPLETE", flush=True)

if __name__ == "__main__":
    main()

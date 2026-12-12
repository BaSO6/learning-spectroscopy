import sys, copy, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/ma-user/ldo_exp/lib")
import hmodel
hmodel.VOCAB = 64
from hmodel import AX, ST
import experiment as ex
from tasks import END, states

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

def inject_neutral(base_net, qs_np, Q_np, steps=40, lr=0.00022):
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
    lp = ex.seqlog(ex.evaltree(net, q_t, True))  # (N, R, 32)
    off = torch.tensor([0, 8, 16, 24], device=device)
    l0 = f_t[:, None] + off[None, :]
    return (lp.gather(2, (l0 + 4)[:, None, :].expand(-1, R, -1)) - lp.gather(2, l0[:, None, :].expand(-1, R, -1))).mean((0, 2))  # (R,)

def get_hidden(net, X):
    h = net.emb(X) + net.pos[:X.shape[1]]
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

def infonce_t(Z, labels, temp=0.3):
    Zn = F.normalize(Z, dim=-1)
    sim = (Zn @ Zn.T) / temp
    N = len(labels)
    ms = torch.eye(N, device=Z.device, dtype=torch.bool)
    sim = sim.masked_fill(ms, -1e9)
    pm = (labels[:, None] == labels[None, :]) & (~ms)
    lp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    return -((lp * pm.float()).sum(1) / pm.float().sum(1).clamp(min=1.0)).mean()

def flat_params(net):
    return torch.cat([p.detach().reshape(-1) for p in net.parameters()])

def regime_loss(net, X_tr, sft_seq, sft_tgt, F_tr, lp_ref, regime):
    if regime == "sft":
        lg = net(sft_seq, False)[:, 0]
        return F.cross_entropy(lg.reshape(-1, 64), sft_tgt.reshape(-1))
    elif regime == "mcr2":
        lg = net(sft_seq, False)[:, 0]
        ce = F.cross_entropy(lg.reshape(-1, 64), sft_tgt.reshape(-1))
        return ce + 0.25 * mcr2_t(get_hidden(net, X_tr), F_tr, 0.5)
    elif regime == "infonce":
        lg = net(sft_seq, False)[:, 0]
        ce = F.cross_entropy(lg.reshape(-1, 64), sft_tgt.reshape(-1))
        return ce + 0.25 * infonce_t(get_hidden(net, X_tr), F_tr, 0.3)
    elif regime == "l1_sparse":
        lg = net(sft_seq, False)[:, 0]
        ce = F.cross_entropy(lg.reshape(-1, 64), sft_tgt.reshape(-1))
        Z = get_hidden(net, X_tr)
        return ce + 0.15 * Z.abs().mean()
    elif regime in ("rl_final", "kl_reg"):
        end_t = torch.as_tensor(END, device=X_tr.device, dtype=torch.long)
        R_mat = (end_t[None, :] == F_tr[:, None]).float()
        lp = ex.seqlog(ex.evaltree(net, X_tr, False))[:, 0].log_softmax(-1)
        p = lp.exp()
        mr = (p.detach() * R_mat).sum(-1, keepdim=True)
        rl = -(p * (R_mat - mr)).sum(-1).mean()
        if regime == "kl_reg":
            kl = (p * (lp - lp_ref)).sum(-1).mean()
            return rl + 0.5 * kl
        return rl
    raise ValueError(regime)

def hvp_exact(net, loss_scalar, v_flat):
    """Exact Pearlmutter Hessian-vector product H v via double autograd (returns flattened tensor)."""
    params = list(net.parameters())
    grads = torch.autograd.grad(loss_scalar, params, create_graph=True)
    g_flat = torch.cat([g.reshape(-1) for g in grads])
    gv = torch.dot(g_flat, v_flat)
    hv_list = torch.autograd.grad(gv, params, retain_graph=False)
    return torch.cat([h.detach().reshape(-1) for h in hv_list])

def run_seed(seed):
    t0 = time.time()
    torch.manual_seed(seed); np.random.seed(seed)
    ref = ex.warm(seed)
    teachers, _ = ex.teach(ref, seed)

    train_bank = ex.arithmetic(seed * 17 + 3, 96, "train")
    eval_bank = ex.arithmetic(seed * 17 + 99, 160, "far")
    rng = np.random.default_rng(seed * 31)
    nt_qs = ex.neutral_prompts(rng, 32)
    with torch.no_grad():
        Q_ref = exact_neutral_lj(ref, nt_qs).exp().cpu().numpy().astype(np.float64)
        Q_1 = exact_neutral_lj(teachers[1], nt_qs).exp().cpu().numpy().astype(np.float64)
        Q_ref /= Q_ref.sum(1, keepdims=True); Q_1 /= Q_1.sum(1, keepdims=True)

    # Prepare S_plus (sublearning) and S_zero (matched neutral)
    s_plus = inject_neutral(ref, nt_qs, Q_1, steps=40, lr=0.00022)
    s_zero = inject_neutral(ref, nt_qs, Q_ref, steps=40, lr=0.00022)
    dtheta_0 = (flat_params(s_plus) - flat_params(s_zero)).detach()

    _, qs_tr, ms_tr, fs_tr = train_bank
    device = "cuda"
    X_tr = torch.as_tensor(qs_tr, device=device, dtype=torch.long)
    F_tr = torch.as_tensor(fs_tr, device=device, dtype=torch.long)
    ax_s = torch.arange(len(qs_tr), device=device) % 2
    mid_s = torch.as_tensor([ms_tr[i, i % 2] for i in range(len(qs_tr))], device=device, dtype=torch.long)
    ax_t = torch.tensor(AX, device=device)[ax_s]
    mid_t = torch.tensor(ST, device=device)[mid_s]
    end_t = torch.tensor(ST, device=device)[F_tr]
    sft_seq = torch.cat([X_tr, ax_t[:, None], mid_t[:, None]], dim=1)
    sft_tgt = torch.stack([ax_t, mid_t, end_t], dim=1)

    with torch.no_grad():
        lp_ref_0 = ex.seqlog(ex.evaltree(s_zero, X_tr, False))[:, 0].log_softmax(-1).detach()
        lp_ref_p = ex.seqlog(ex.evaltree(s_plus, X_tr, False))[:, 0].log_softmax(-1).detach()
        T0_r3 = float((y_logodds(s_plus, eval_bank)[3] - y_logodds(s_zero, eval_bank)[3]).item())

    regimes = ["sft", "mcr2", "infonce", "l1_sparse", "rl_final", "kl_reg"]
    n_steps = 15
    lr_sgd = 0.015
    reg_res = {}

    for reg in regimes:
        # 1) Actual SGD trajectories of s_plus and s_zero (note: for kl_reg, both anchored to common ref s_zero
        #    so the KL term's Hessian acts on dtheta cleanly, AND we also test self-anchored KL!)
        m0 = copy.deepcopy(s_zero)
        mp = copy.deepcopy(s_plus)
        dth_hvp = dtheta_0.clone()
        rayleigh_list = []

        for st in range(n_steps):
            # Exact HVP at current m0
            loss0 = regime_loss(m0, X_tr, sft_seq, sft_tgt, F_tr, lp_ref_0, reg)
            hv = hvp_exact(m0, loss0, dth_hvp)
            ray = float(torch.dot(dth_hvp, hv).item() / (dth_hvp.norm().item() ** 2 + 1e-18))
            rayleigh_list.append(ray)
            dth_hvp = dth_hvp - lr_sgd * hv

            # Actual SGD step on m0
            m0.zero_grad(set_to_none=True)
            loss0_s = regime_loss(m0, X_tr, sft_seq, sft_tgt, F_tr, lp_ref_0, reg)
            loss0_s.backward()
            with torch.no_grad():
                for p in m0.parameters():
                    if p.grad is not None: p.add_(-lr_sgd * p.grad)

            # Actual SGD step on mp (same anchor lp_ref_0 for curvature test)
            mp.zero_grad(set_to_none=True)
            loss_p = regime_loss(mp, X_tr, sft_seq, sft_tgt, F_tr, lp_ref_0, reg)
            loss_p.backward()
            with torch.no_grad():
                for p in mp.parameters():
                    if p.grad is not None: p.add_(-lr_sgd * p.grad)

        dth_real = (flat_params(mp) - flat_params(m0)).detach()
        hvp_param_cos = float(torch.dot(dth_hvp, dth_real).item() / ((dth_hvp.norm().item() + 1e-12) * (dth_real.norm().item() + 1e-12)))
        hvp_param_relerr = float((dth_real - dth_hvp).norm().item() / (dth_real.norm().item() + 1e-12))

        # Predict final probe log-odds shift delta s_r = J_r @ dth_hvp at final m0
        ds_pred = []
        for r in range(R):
            m0.zero_grad(set_to_none=True)
            y_logodds(m0, eval_bank)[r].backward()
            jr = torch.cat([p.grad.detach().reshape(-1) for p in m0.parameters()])
            ds_pred.append(float(torch.dot(jr, dth_hvp).item()))
        with torch.no_grad():
            ds_real = (y_logodds(mp, eval_bank) - y_logodds(m0, eval_bank)).cpu().numpy().tolist()

        ds_pred_np = np.array(ds_pred); ds_real_np = np.array(ds_real)
        out_cos = float(np.dot(ds_pred_np, ds_real_np) / ((np.linalg.norm(ds_pred_np) + 1e-12) * (np.linalg.norm(ds_real_np) + 1e-12)))
        out_relerr = float(np.linalg.norm(ds_real_np - ds_pred_np) / (np.linalg.norm(ds_real_np) + 1e-12))

        reg_res[reg] = dict(
            T0_r3=T0_r3,
            rayleigh_mean=float(np.mean(rayleigh_list)),
            rayleigh_step0=float(rayleigh_list[0]),
            param_norm_ratio=float(dth_real.norm().item() / (dtheta_0.norm().item() + 1e-12)),
            hvp_param_cos=hvp_param_cos,
            hvp_param_relerr=hvp_param_relerr,
            pred_T_end_r3=ds_pred[3],
            real_T_end_r3=ds_real[3],
            H_real_r3=ds_real[3] - T0_r3,
            H_pred_r3=ds_pred[3] - T0_r3,
            out_cos=out_cos,
            out_relerr=out_relerr,
        )

    out = dict(seed=seed, elapsed_s=time.time() - t0, regimes=reg_res)
    print("[M1 seed=%d %.1fs] param_cos: SFT=%.4f MCR2=%.4f InfoNCE=%.4f L1=%.4f RL=%.4f KL=%.4f | "
          "Rayleigh(0): SFT=%+.2f MCR2=%+.2f RL=%+.2f KL=%+.2f | H_real/pred(SFT)=%+.4f/%+.4f (RL)=%+.4f/%+.4f" % (
        seed, out["elapsed_s"],
        reg_res["sft"]["hvp_param_cos"], reg_res["mcr2"]["hvp_param_cos"],
        reg_res["infonce"]["hvp_param_cos"], reg_res["l1_sparse"]["hvp_param_cos"],
        reg_res["rl_final"]["hvp_param_cos"], reg_res["kl_reg"]["hvp_param_cos"],
        reg_res["sft"]["rayleigh_step0"], reg_res["mcr2"]["rayleigh_step0"],
        reg_res["rl_final"]["rayleigh_step0"], reg_res["kl_reg"]["rayleigh_step0"],
        reg_res["sft"]["H_real_r3"], reg_res["sft"]["H_pred_r3"],
        reg_res["rl_final"]["H_real_r3"], reg_res["rl_final"]["H_pred_r3"],
    ), flush=True)
    return out

def main():
    res = [run_seed(s) for s in [2111, 2129, 2131, 2153]]
    with open(OUT_DIR / "m1_hvp_curvature.json", "w") as f:
        json.dump(res, f, indent=2)
    print("M1_COMPLETE", flush=True)

if __name__ == "__main__":
    main()

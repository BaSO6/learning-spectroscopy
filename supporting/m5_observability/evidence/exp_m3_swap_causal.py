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
from tasks import END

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

@torch.no_grad()
def y_r3(net, bank_tuple):
    _, qs_np, _, fs_np = bank_tuple
    q_t = torch.as_tensor(qs_np, device="cuda", dtype=torch.long)
    f_t = torch.as_tensor(fs_np, device="cuda", dtype=torch.long)
    lp = ex.seqlog(ex.evaltree(net, q_t, False))[:, 0]
    off = torch.tensor([0, 8, 16, 24], device="cuda")
    l0 = f_t[:, None] + off[None, :]
    return float((lp.gather(1, l0 + 4) - lp.gather(1, l0)).mean().item())

def get_hidden(net, X):
    h = net.emb(X) + net.pos[:X.shape[1]]
    for r in range(R): h = net.layers[r % len(net.layers)](h)
    return h[:, -1, :]

def coding_rate_t(Z, eps=0.5):
    N, d = Z.shape; Zn = F.normalize(Z, dim=-1)
    return 0.5 * torch.logdet(torch.eye(N, device=Z.device, dtype=Z.dtype) + (d / (N * eps * eps)) * (Zn @ Zn.T))

def mcr2_t(Z, labels, eps=0.5):
    R_tot = coding_rate_t(Z, eps); N = len(labels)
    R_c = sum((len((labels == c).nonzero(as_tuple=True)[0]) / N) * coding_rate_t(Z[(labels == c).nonzero(as_tuple=True)[0]], eps)
              for c in range(4) if (labels == c).any())
    return -(R_tot - R_c)

def run_regime(snet, train_bank, regime, n_steps=20):
    net = copy.deepcopy(snet)
    _, qs_tr, ms_tr, fs_tr = train_bank
    X = torch.as_tensor(qs_tr, device="cuda", dtype=torch.long)
    F_t = torch.as_tensor(fs_tr, device="cuda", dtype=torch.long)
    ax_s = torch.arange(len(qs_tr), device="cuda") % 2
    mid_s = torch.as_tensor([ms_tr[i, i % 2] for i in range(len(qs_tr))], device="cuda", dtype=torch.long)
    ax_t = torch.tensor(AX, device="cuda")[ax_s]; mid_t = torch.tensor(ST, device="cuda")[mid_s]; end_t = torch.tensor(ST, device="cuda")[F_t]
    sft_seq = torch.cat([X, ax_t[:, None], mid_t[:, None]], dim=1)
    sft_tgt = torch.stack([ax_t, mid_t, end_t], dim=1)
    with torch.no_grad(): lp_ref = ex.seqlog(ex.evaltree(snet, X, False))[:, 0].log_softmax(-1).detach()
    end_all = torch.as_tensor(END, device="cuda", dtype=torch.long)
    R_mat = (end_all[None, :] == F_t[:, None]).float()
    lr = 0.0005 if regime.startswith("sft") else 0.0012
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    for _ in range(n_steps):
        opt.zero_grad(set_to_none=True)
        if regime.startswith("sft"):
            lg = net(sft_seq, False)[:, 0]
            loss = F.cross_entropy(lg.reshape(-1, 64), sft_tgt.reshape(-1))
            if regime == "sft_mcr2": loss = loss + 0.35 * mcr2_t(get_hidden(net, X), F_t, 0.5)
        else:
            lp = ex.seqlog(ex.evaltree(net, X, False))[:, 0].log_softmax(-1)
            p = lp.exp(); mr = (p.detach() * R_mat).sum(-1, keepdim=True)
            loss = -(p * (R_mat - mr)).sum(-1).mean()
            if regime == "kl_final": loss = loss + 0.35 * (p * (lp - lp_ref)).sum(-1).mean()
        loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    return net.eval()

def restore_module(post_net, pre_net, mod_name):
    """True causal intervention: restore ONLY mod_name from pre_net into post_net!"""
    m = copy.deepcopy(post_net)
    W = 40
    with torch.no_grad():
        if mod_name == "QK":
            m.layers[0].qkv.weight[:2*W].copy_(pre_net.layers[0].qkv.weight[:2*W])
            m.layers[0].qkv.bias[:2*W].copy_(pre_net.layers[0].qkv.bias[:2*W])
        elif mod_name == "VO":
            m.layers[0].qkv.weight[2*W:].copy_(pre_net.layers[0].qkv.weight[2*W:])
            m.layers[0].qkv.bias[2*W:].copy_(pre_net.layers[0].qkv.bias[2*W:])
            m.layers[0].out.weight.copy_(pre_net.layers[0].out.weight)
            m.layers[0].out.bias.copy_(pre_net.layers[0].out.bias)
        elif mod_name == "MLP":
            for i in (1, 3):
                m.layers[0].ff[i].weight.copy_(pre_net.layers[0].ff[i].weight)
                m.layers[0].ff[i].bias.copy_(pre_net.layers[0].ff[i].bias)
        elif mod_name == "emb_pos":
            m.emb.weight.copy_(pre_net.emb.weight)
            m.pos.copy_(pre_net.pos)
        elif mod_name == "head":
            for p1, p2 in zip(m.head.parameters(), pre_net.head.parameters()):
                p1.copy_(p2)
    return m

def main():
    t0 = time.time()
    seeds = [2111, 2129, 2131, 2153, 2161, 2179, 2203, 2207]
    eval_bank = ex.arithmetic(55201, 160, "far")
    regs = ["sft", "sft_mcr2", "rl_final", "kl_final"]
    mods = ["QK", "VO", "MLP", "emb_pos", "head"]

    # Measure TRUE causal restoration of paired B1 signal T_pm = Y(S1) - Y(S0) when restoring each module
    # (automatically deducts matched neutral/S0 contemporaneous drift!)
    res = {reg: {"H_total": [], **{m: [] for m in mods}} for reg in regs}
    for seed in seeds:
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
        s1 = inject_neutral(ref, nt_qs, Q_1); s0 = inject_neutral(ref, nt_qs, Q_0)
        T0 = y_r3(s1, eval_bank) - y_r3(s0, eval_bank)

        for reg in regs:
            m1 = run_regime(s1, tr_bank, reg, n_steps=20)
            m0 = run_regime(s0, tr_bank, reg, n_steps=20)
            T_post = y_r3(m1, eval_bank) - y_r3(m0, eval_bank)
            res[reg]["H_total"].append(T_post - T0)
            for mod in mods:
                # Causal effect of module mod on the paired signal: T_post - T(restored mod)
                # (i.e. how much of H_total was CAUSED by updating module mod!)
                T_rest = y_r3(restore_module(m1, s1, mod), eval_bank) - y_r3(restore_module(m0, s0, mod), eval_bank)
                res[reg][mod].append(T_post - T_rest)

    summary = {}
    print("\n=== M3-SWAP TRUE CAUSAL MODULE ATTRIBUTION OF PAIRED H_pm (8 seeds, drift-subtracted) ===")
    for reg in regs:
        summary[reg] = {k: float(np.mean(v)) for k, v in res[reg].items()}
        d = summary[reg]
        print("  %-10s: H_total=%+.4f | causal: QK=%+.4f VO=%+.4f MLP=%+.4f emb=%+.4f head=%+.4f (sum=%+.4f)" % (
            reg, d["H_total"], d["QK"], d["VO"], d["MLP"], d["emb_pos"], d["head"],
            d["QK"] + d["VO"] + d["MLP"] + d["emb_pos"] + d["head"]
        ), flush=True)
    with open(OUT_DIR / "m3_swap_causal.json", "w") as f:
        json.dump(dict(elapsed_s=time.time() - t0, seeds=seeds, summary=summary), f, indent=2)
    print("M3_SWAP_COMPLETE", flush=True)

if __name__ == "__main__":
    main()

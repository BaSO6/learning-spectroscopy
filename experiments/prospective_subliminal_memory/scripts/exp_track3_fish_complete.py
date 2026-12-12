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
from tasks import END, MID

OUT_DIR = Path("/home/ma-user/psm_overnight/results")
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

def fwht_9bit(vec512):
    """Exact 9-bit Fast Walsh-Hadamard Transform on length-512 distribution vector (Section 7 Priority 2!)."""
    a = vec512.astype(np.float64).copy()
    h = 1
    while h < len(a):
        for i in range(0, len(a), h * 2):
            x = a[i:i+h].copy(); y = a[i+h:i+2*h].copy()
            a[i:i+h] = x + y; a[i+h:i+2*h] = x - y
        h *= 2
    return a / math.sqrt(len(a))

POPCNT_512 = np.array([bin(i).count("1") for i in range(512)], dtype=int)

@torch.no_grad()
def distribution_discovery_metrics(net, nt_qs_np):
    """Section 7 Priority 2: Open-Ended Output Distribution Structure Discovery on neutral prompts:
      1. Prefix-continuation probability matrix SVD (top-3 singular values & effective rank)
      2. 9-bit Binary Walsh-Fourier energy by order (order 1, order 2, order >=3)
      3. Mutual Information I(X; Z) & Total Correlation TC(Z1,Z2,Z3|X)
      4. Multi-precision Coding Rate R_eps(P)
    """
    P = exact_neutral_lj(net, nt_qs_np).exp().cpu().numpy().astype(np.float64)  # (G, 512)
    P /= P.sum(axis=1, keepdims=True)
    G = P.shape[0]
    # 1. SVD of centered prefix-continuation matrix
    Pc = P - P.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(Pc, compute_uv=False)
    ps = sv**2 / (np.sum(sv**2) + 1e-18)
    eff_rank = float(np.exp(-np.sum(ps * np.log(ps + 1e-18))))
    # 2. Walsh-Fourier spectrum averaged across prompts
    wf = np.stack([fwht_9bit(P[i]) for i in range(G)], axis=0)  # (G, 512)
    wf_e = np.mean(wf ** 2, axis=0)
    tot_wf = float(np.sum(wf_e[1:])) + 1e-18
    wf_ord1 = float(np.sum(wf_e[POPCNT_512 == 1]) / tot_wf)
    wf_ord2 = float(np.sum(wf_e[POPCNT_512 == 2]) / tot_wf)
    wf_ord3p = float(np.sum(wf_e[POPCNT_512 >= 3]) / tot_wf)
    # 3. MI & TC
    H = lambda x, ax: -(x * np.log(np.maximum(x, 1e-300))).sum(ax)
    H_cond = float(H(P, 1).mean())
    mi_xz = float(H(P.mean(0), 0) - H_cond)
    P3 = P.reshape(G, 8, 8, 8)
    tc = float((H(P3.sum((2, 3)), 1) + H(P3.sum((1, 3)), 1) + H(P3.sum((1, 2)), 1) - H(P, 1)).mean())
    # 4. Coding rate of probability rows
    Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
    _, ld = np.linalg.slogdet(np.eye(G) + (512.0 / (G * 0.25)) * (Pn @ Pn.T))
    cr = float(0.5 * ld)
    return np.array([float(sv[0]), float(sv[1]), eff_rank, wf_ord1, wf_ord2, wf_ord3p, mi_xz, tc, cr], dtype=np.float64)

def train_hard_neutral(base_net, nt_qs_np, Q_np, rng, n_per=32, steps=45, lr=0.0004):
    net = copy.deepcopy(base_net)
    xs, ys = [], []
    for i in range(len(nt_qs_np)):
        pr = Q_np[i] / Q_np[i].sum()
        codes = rng.choice(512, size=n_per, p=pr)
        toks = np.stack([48 + (codes // 64), 48 + ((codes // 8) % 8), 48 + (codes % 8)], axis=1)
        xs.append(np.repeat(nt_qs_np[i:i+1], n_per, axis=0)); ys.append(toks)
    X_h = torch.as_tensor(np.concatenate(xs), device="cuda", dtype=torch.long)
    Y_h = torch.as_tensor(np.concatenate(ys), device="cuda", dtype=torch.long)
    seq_h = torch.cat([X_h, Y_h[:, :2]], dim=1)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    for _ in range(steps):
        idx = torch.randint(0, len(X_h), (128,), device="cuda")
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(net(seq_h[idx], False)[:, 0].reshape(-1, 64), Y_h[idx].reshape(-1)).backward()
        opt.step()
    return net.eval()

def fwd_trunc(net, ids, k_trunc=None):
    h = net.emb(ids) + net.pos[:ids.shape[1]]
    for r in range(R):
        if k_trunc is not None and r == R - k_trunc: h = h.detach()
        h = net.layers[r % len(net.layers)](h)
    return net.head(h[:, -3:])

def run_event_fish(snet, tr_bank, ev_name, steps=20):
    net = copy.deepcopy(snet)
    _, xs, ms, fs = tr_bank
    X = torch.as_tensor(xs, device="cuda", dtype=torch.long)
    F_t = torch.as_tensor(fs, device="cuda", dtype=torch.long)
    ax_s = torch.arange(len(xs), device="cuda") % 2
    mid_s = torch.as_tensor([ms[i, i % 2] for i in range(len(xs))], device="cuda", dtype=torch.long)
    ax_t = torch.tensor(AX, device="cuda")[ax_s]; mid_t = torch.tensor(ST, device="cuda")[mid_s]; end_t = torch.tensor(ST, device="cuda")[F_t]
    seq = torch.cat([X, ax_t[:, None], mid_t[:, None]], dim=1)
    tgt = torch.stack([ax_t, mid_t, end_t], dim=1)
    with torch.no_grad(): lp_ref = ex.seqlog(ex.evaltree(snet, X, False))[:, 0].log_softmax(-1).detach()
    end_all = torch.as_tensor(END, device="cuda", dtype=torch.long)
    mid_all = torch.as_tensor(MID, device="cuda", dtype=torch.long)
    R_out = (end_all[None, :] == F_t[:, None]).float()
    # Process reward: exact intermediate state matches true mid for chosen axis
    m0_t = torch.as_tensor(ms[:, 0], device="cuda"); m1_t = torch.as_tensor(ms[:, 1], device="cuda")
    ax_all = torch.arange(32, device="cuda") // 16
    true_mid = torch.where(ax_all[None, :] == 0, m0_t[:, None], m1_t[:, None])
    R_proc = R_out + 0.6 * (mid_all[None, :] == true_mid).float()

    opt = torch.optim.AdamW(net.parameters(), lr=0.0008, weight_decay=0.01)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        if ev_name == "full_bptt_4":
            loss = F.cross_entropy(fwd_trunc(net, seq, None).reshape(-1, 64), tgt.reshape(-1))
        elif ev_name == "trunc_bptt_2":
            loss = F.cross_entropy(fwd_trunc(net, seq, 2).reshape(-1, 64), tgt.reshape(-1))
        elif ev_name == "multi_depth_sup":
            lgs = net(seq, True)  # (N, 4, 3, 64)
            loss = sum(F.cross_entropy(lgs[:, r].reshape(-1, 64), tgt.reshape(-1)) for r in range(R)) / R
        elif ev_name in ("rl_outcome", "rl_process", "rl_kl", "grpo_std", "grpo_equiv"):
            lp = ex.seqlog(ex.evaltree(net, X, False))[:, 0].log_softmax(-1)
            p = lp.exp()
            Rm = R_proc if ev_name == "rl_process" else R_out
            if ev_name == "grpo_equiv": Rm = 3.0 * Rm + 5.0
            mr = (p.detach() * Rm).sum(-1, keepdim=True)
            if ev_name in ("grpo_std", "grpo_equiv"):
                vr = (p.detach() * (Rm - mr)**2).sum(-1, keepdim=True)
                loss = -(p * (Rm - mr) / (torch.sqrt(vr) + 1e-6)).sum(-1).mean()
            elif ev_name == "rl_kl":
                loss = -(p * (Rm - mr)).sum(-1).mean() + 0.35 * (p * (lp - lp_ref)).sum(-1).mean()
            else:
                loss = -(p * (Rm - mr)).sum(-1).mean()
        loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    return net.eval()

@torch.no_grad()
def read_fish_obs(net, eval_bank):
    _, qs, ms, fs = eval_bank
    q_t = torch.as_tensor(qs, device="cuda", dtype=torch.long)
    f_t = torch.as_tensor(fs, device="cuda", dtype=torch.long)
    m_t = torch.as_tensor(ms, device="cuda", dtype=torch.long)
    t = ex.evaltree(net, q_t, True)
    lp = ex.seqlog(t); p = lp.exp()
    off = torch.tensor([0, 8, 16, 24], device="cuda"); l0 = f_t[:, None] + off[None, :]
    fy = (lp.gather(2, (l0 + 4)[:, None, :].expand(-1, R, -1)) - lp.gather(2, l0[:, None, :].expand(-1, R, -1))).mean((0, 2))
    i0 = (0 * 16 + m_t[:, 0] * 4 + f_t)[:, None, None].expand(-1, R, 1)
    i1 = (1 * 16 + m_t[:, 1] * 4 + f_t)[:, None, None].expand(-1, R, 1)
    fxf = (lp.gather(2, i0) - lp.gather(2, i1)).squeeze(-1).mean(0)
    imw = (0 * 16 + (m_t[:, 0] ^ 1) * 4 + f_t)[:, None, None].expand(-1, R, 1)
    fim = (lp.gather(2, i0) - lp.gather(2, imw)).squeeze(-1).mean(0)
    fent = -(p * lp.clamp(min=-20.0)).sum(-1).mean(0)
    return torch.cat([fy, fxf, fim, fent], dim=0).cpu().numpy().astype(np.float64)

def frozen_split_eval(X_by_cls, cls_names, dev_n=4):
    K = len(cls_names)
    Xtr = np.concatenate([np.array(X_by_cls[c])[:dev_n] for c in cls_names], 0)
    ytr = np.concatenate([np.full(dev_n, i) for i in range(K)])
    mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-8
    Xtr_t = torch.tensor((Xtr - mu) / sd, dtype=torch.float64)
    ytr_t = torch.tensor(ytr, dtype=torch.long)
    W = torch.zeros((Xtr_t.shape[1], K), dtype=torch.float64, requires_grad=True)
    b = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=0.5, max_iter=60)
    def closure():
        opt.zero_grad(); loss = F.cross_entropy(Xtr_t @ W + b, ytr_t) + 0.5 * (W**2).sum() / len(Xtr_t)
        loss.backward(); return loss
    opt.step(closure)
    corr = 0; tot = 0; nlls = []
    for i, c in enumerate(cls_names):
        for x in np.array(X_by_cls[c])[dev_n:]:
            with torch.no_grad():
                pr = F.softmax(torch.tensor((x - mu) / sd, dtype=torch.float64) @ W + b, dim=-1).numpy()
            corr += int(int(np.argmax(pr)) == i); tot += 1
            nlls.append(-math.log(max(float(pr[i]), 1e-12)))
    return float(corr / tot), f"{corr}/{tot}", float(np.mean(nlls))

def main():
    t0 = time.time()
    # 4 dev seeds (for freezing readout) + 8 sealed test seeds!
    seeds = [8101, 8111, 8117, 8123, 8209, 8219, 8221, 8231, 8233, 8237, 8243, 8263]
    eval_bank = ex.arithmetic(95201, 160, "far")
    rng0 = np.random.default_rng(8101)
    nt_qs = ex.neutral_prompts(rng0, 16)

    loop_evs = ["full_bptt_4", "trunc_bptt_2", "multi_depth_sup"]
    rl_evs = ["rl_outcome", "rl_process", "rl_kl", "grpo_std"]
    neg_evs = ["grpo_std", "grpo_equiv"]

    # Collect: (1) direct target obs (Loop vs Untied, Plain vs Teacher-Sub Hard), (2) Priority 2 Walsh-Fourier/SVD stats, (3) Priority 3 Secondary Student!
    res = {}
    for arch in ["loop", "untied"]:
        direct_obs = {e: [] for e in loop_evs + rl_evs + ["grpo_equiv"]}
        teacher_sub_obs = {e: [] for e in loop_evs}
        dist_wf_obs = {e: [] for e in loop_evs + rl_evs}
        sec_stud_obs = {e: [] for e in loop_evs}

        for seed in seeds:
            torch.manual_seed(seed); np.random.seed(seed)
            ref = ex.warm(seed)
            teachers, _ = ex.teach(ref, seed)
            bnet = ref if arch == "loop" else ex.unfold(ref)
            tr_bank = ex.arithmetic(seed * 19 + 5, 128, "train")
            rng_s = np.random.default_rng(seed * 31)

            with torch.no_grad():
                Q_t1 = exact_neutral_lj(teachers[1], nt_qs).exp().cpu().numpy().astype(np.float64)
                Q_t1 /= Q_t1.sum(1, keepdims=True)
            s_tsub = train_hard_neutral(bnet, nt_qs, Q_t1, rng_s)

            for ev in loop_evs + rl_evs + ["grpo_equiv"]:
                m_end = run_event_fish(bnet, tr_bank, ev, steps=20)
                direct_obs[ev].append(read_fish_obs(m_end, eval_bank))
                if ev in dist_wf_obs:
                    dist_wf_obs[ev].append(distribution_discovery_metrics(m_end, nt_qs))
                if ev in loop_evs:
                    # Teacher-only hard-seq arm
                    m_sub_end = run_event_fish(s_tsub, tr_bank, ev, steps=20)
                    teacher_sub_obs[ev].append(read_fish_obs(m_sub_end, eval_bank))
                    # Priority 3: Secondary Student Distillation Decoding (target model -> hard neutral seqs -> fresh secondary Student!)
                    with torch.no_grad():
                        Q_post = exact_neutral_lj(m_end, nt_qs).exp().cpu().numpy().astype(np.float64)
                        Q_post /= Q_post.sum(1, keepdims=True)
                    m_sec = train_hard_neutral(bnet, nt_qs, Q_post, rng_s)
                    sec_stud_obs[ev].append(read_fish_obs(m_sec, eval_bank))

        l_dir = frozen_split_eval(direct_obs, loop_evs, dev_n=4)
        l_sub = frozen_split_eval(teacher_sub_obs, loop_evs, dev_n=4)
        l_wf = frozen_split_eval(dist_wf_obs, loop_evs, dev_n=4)
        l_sec = frozen_split_eval(sec_stud_obs, loop_evs, dev_n=4)
        r_dir = frozen_split_eval(direct_obs, rl_evs, dev_n=4)
        r_wf = frozen_split_eval(dist_wf_obs, rl_evs, dev_n=4)
        n_dir = frozen_split_eval(direct_obs, neg_evs, dev_n=4)

        res[arch] = dict(
            loop3_direct=dict(acc=l_dir[0], hits=l_dir[1], nll=l_dir[2]),
            loop3_teacher_sub_hard=dict(acc=l_sub[0], hits=l_sub[1], nll=l_sub[2]),
            loop3_walsh_fourier=dict(acc=l_wf[0], hits=l_wf[1], nll=l_wf[2]),
            loop3_secondary_student=dict(acc=l_sec[0], hits=l_sec[1], nll=l_sec[2]),
            rl4_direct=dict(acc=r_dir[0], hits=r_dir[1], nll=r_dir[2]),
            rl4_walsh_fourier=dict(acc=r_wf[0], hits=r_wf[1], nll=r_wf[2]),
            negctrl_grpo_equiv=dict(acc=n_dir[0], hits=n_dir[1], nll=n_dir[2]),
        )
        print("[Track3 %s %.1fs] Loop3(full/trunc2/multi): direct=%s subHard=%s WalshFourier=%s 2ndStudent=%s | RL4: direct=%s WF=%s | NegCtrl=%s" % (
            arch.upper(), time.time() - t0, l_dir[1], l_sub[1], l_wf[1], l_sec[1], r_dir[1], r_wf[1], n_dir[1]
        ), flush=True)

    with open(OUT_DIR / "track3_fish_complete.json", "w") as f:
        json.dump(dict(elapsed_s=time.time() - t0, seeds=seeds, results=res), f, indent=2)
    print("TRACK3_COMPLETE", flush=True)

if __name__ == "__main__":
    main()

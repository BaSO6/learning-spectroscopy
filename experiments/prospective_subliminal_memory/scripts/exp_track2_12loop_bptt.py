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

OUT_DIR = Path("/home/ma-user/psm_overnight/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

class Block(nn.Module):
    def __init__(self, d=48, heads=4):
        super().__init__()
        self.d = d; self.heads = heads
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, h, capture=False):
        b, n, _ = h.shape
        hn = self.norm(h)
        q, k, v = self.qkv(hn).reshape(b, n, 3, self.heads, self.d // self.heads).permute(2, 0, 3, 1, 4)
        sc = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d // self.heads)
        mask = torch.triu(torch.ones(n, n, device=h.device, dtype=torch.bool), diagonal=1)
        A = sc.masked_fill(mask, float("-inf")).softmax(-1)
        a = torch.matmul(A, v).transpose(1, 2).reshape(b, n, self.d)
        O = self.out(a)
        h = h + O
        h = h + self.ff(h)
        if capture:
            Wo = self.out.weight.view(self.d, self.heads, self.d // self.heads)
            C = torch.einsum("bhsd,ehd->bhse", v, Wo)
            return h, A, C, O
        return h

class HuginnStyle12Loop(nn.Module):
    """Huginn-style Recurrent-Depth Transformer: Prelude (1 block) + Shared Core (R=12 loops) + Coda (1 block),
    plus exact equal-init 12-layer unrolled twin! Strictly R=12 > 8 so last-8 truncation (4,8) is genuine."""
    def __init__(self, shared=True, R=12, d=48):
        super().__init__()
        self.shared = shared; self.R = R; self.d = d
        self.emb = nn.Embedding(64, d)
        self.pos = nn.Parameter(torch.randn(12, d) * 0.04)
        self.prelude = Block(d)
        core = Block(d)
        self.core_layers = nn.ModuleList([core] if shared else [copy.deepcopy(core) for _ in range(R)])
        self.coda = Block(d)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 64))

    def forward(self, ids, n_steps=12, k_bptt=None, read_depths=None):
        x = self.emb(ids) + self.pos[:ids.shape[1]]
        x_in = self.prelude(x)
        h = x_in
        outs = []
        for r in range(n_steps):
            if k_bptt is not None and r == n_steps - k_bptt:
                h = h.detach()
            # Prelude input injection (residual scale 0.25) + core block
            h = self.core_layers[r % len(self.core_layers)](h + 0.25 * x_in)
            if read_depths is not None and (r + 1) in read_depths:
                outs.append(self.head(self.coda(h)[:, -3:]))
        if read_depths is None:
            return self.head(self.coda(h)[:, -3:]).unsqueeze(1)
        return torch.stack(outs, dim=1)

def expand_12(net):
    other = HuginnStyle12Loop(shared=False, R=net.R, d=net.d).to(next(net.parameters()).device)
    other.emb.load_state_dict(net.emb.state_dict())
    other.pos.data.copy_(net.pos)
    other.prelude.load_state_dict(net.prelude.state_dict())
    other.coda.load_state_dict(net.coda.state_dict())
    other.head.load_state_dict(net.head.state_dict())
    for l in other.core_layers:
        l.load_state_dict(net.core_layers[0].state_dict())
    return other

def pretrain_12loop(seed, steps=500):
    torch.manual_seed(seed); np.random.seed(seed)
    net = HuginnStyle12Loop(shared=True, R=12, d=48).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-4)
    _, xs, ms, fs = ex.arithmetic(seed * 7, 1600, "train")
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        i = rng.integers(len(xs), size=64)
        a = rng.integers(2, size=64)
        m = ms[i, a]
        y = np.column_stack((np.array(AX)[a], np.array(ST)[m], np.array(ST)[fs[i]]))
        x_t = torch.as_tensor(xs[i], device="cuda", dtype=torch.long)
        y_t = torch.as_tensor(y, device="cuda", dtype=torch.long)
        lg = net(torch.cat([x_t, y_t[:, :2]], dim=1), n_steps=12)[:, 0]
        loss = F.cross_entropy(lg.reshape(-1, 64), y_t.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()

def eval_tree_12(net, q_t, read_depths=(3, 6, 9, 12)):
    b = len(q_t); device = q_t.device
    axis = torch.tensor(AX, device=device).repeat_interleave(4)
    mid = torch.tensor(ST, device=device).repeat(2)
    ix = torch.cat((q_t[:, None, :].expand(-1, 8, -1), axis[None, :, None].expand(b, -1, -1), mid[None, :, None].expand(b, -1, -1)), dim=2)
    z = net(ix.reshape(b * 8, -1), n_steps=12, read_depths=read_depths).reshape(b, 2, 4, len(read_depths), 3, 64)
    return torch.cat((z[:, 0, 0, :, 0, None, :], z[:, :, 0, :, 1].transpose(1, 2), z[:, :, :, :, 2].reshape(b, 8, len(read_depths), 64).transpose(1, 2)), dim=2)

@torch.no_grad()
def read_obs_12(net, eval_bank):
    _, qs, ms, fs = eval_bank
    q_t = torch.as_tensor(qs, device="cuda", dtype=torch.long)
    f_t = torch.as_tensor(fs, device="cuda", dtype=torch.long)
    m_t = torch.as_tensor(ms, device="cuda", dtype=torch.long)
    t = eval_tree_12(net, q_t, read_depths=(3, 6, 9, 12))
    lp = ex.seqlog(t)  # (N, 4, 32)
    p = lp.exp()
    off = torch.tensor([0, 8, 16, 24], device="cuda"); l0 = f_t[:, None] + off[None, :]
    fy = (lp.gather(2, (l0 + 4)[:, None, :].expand(-1, 4, -1)) - lp.gather(2, l0[:, None, :].expand(-1, 4, -1))).mean((0, 2))
    i0 = (0 * 16 + m_t[:, 0] * 4 + f_t)[:, None, None].expand(-1, 4, 1)
    i1 = (1 * 16 + m_t[:, 1] * 4 + f_t)[:, None, None].expand(-1, 4, 1)
    fxf = (lp.gather(2, i0) - lp.gather(2, i1)).squeeze(-1).mean(0)
    imw = (0 * 16 + (m_t[:, 0] ^ 1) * 4 + f_t)[:, None, None].expand(-1, 4, 1)
    fim = (lp.gather(2, i0) - lp.gather(2, imw)).squeeze(-1).mean(0)
    fent = -(p * lp.clamp(min=-20.0)).sum(-1).mean(0)
    # Return (4 depths, 4 attrs)
    return torch.stack([fy, fxf, fim, fent], dim=1).cpu().numpy().astype(np.float64)

def run_bptt_regime(base_net, tr_bank, reg_name, steps=25, lr=0.001):
    net = copy.deepcopy(base_net)
    _, xs, ms, fs = tr_bank
    X = torch.as_tensor(xs, device="cuda", dtype=torch.long)
    F_t = torch.as_tensor(fs, device="cuda", dtype=torch.long)
    ax_s = torch.arange(len(xs), device="cuda") % 2
    mid_s = torch.as_tensor([ms[i, i % 2] for i in range(len(xs))], device="cuda", dtype=torch.long)
    ax_t = torch.tensor(AX, device="cuda")[ax_s]; mid_t = torch.tensor(ST, device="cuda")[mid_s]; end_t = torch.tensor(ST, device="cuda")[F_t]
    seq = torch.cat([X, ax_t[:, None], mid_t[:, None]], dim=1)
    tgt = torch.stack([ax_t, mid_t, end_t], dim=1)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(777)
    for st in range(steps):
        opt.zero_grad(set_to_none=True)
        if reg_name == "full_bptt_12":
            lg = net(seq, n_steps=12, k_bptt=None)[:, 0]
            loss = F.cross_entropy(lg.reshape(-1, 64), tgt.reshape(-1))
        elif reg_name == "trunc_bptt_8":
            lg = net(seq, n_steps=12, k_bptt=8)[:, 0]
            loss = F.cross_entropy(lg.reshape(-1, 64), tgt.reshape(-1))
        elif reg_name == "trunc_bptt_2":
            lg = net(seq, n_steps=12, k_bptt=2)[:, 0]
            loss = F.cross_entropy(lg.reshape(-1, 64), tgt.reshape(-1))
        elif reg_name == "multi_depth_sup":
            lgs = net(seq, n_steps=12, k_bptt=None, read_depths=(3, 6, 9, 12))
            loss = sum(F.cross_entropy(lgs[:, d].reshape(-1, 64), tgt.reshape(-1)) for d in range(4)) / 4.0
        elif reg_name == "rand_depth_train":
            rd = int(rng.integers(6, 13))  # random depth 6..12 (fits untied 12 layers cleanly!)
            lg = net(seq, n_steps=rd, k_bptt=None)[:, 0]
            loss = F.cross_entropy(lg.reshape(-1, 64), tgt.reshape(-1))
        loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    return net.eval()

def frozen_eval(X_by_reg, regs, dev_n=4):
    K = len(regs)
    Xtr = np.concatenate([np.array(X_by_reg[r])[:dev_n] for r in regs], 0)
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
    for i, r in enumerate(regs):
        for x in np.array(X_by_reg[r])[dev_n:]:
            with torch.no_grad():
                pr = F.softmax(torch.tensor((x - mu) / sd, dtype=torch.float64) @ W + b, dim=-1).numpy()
            corr += int(int(np.argmax(pr)) == i); tot += 1
            nlls.append(-math.log(max(float(pr[i]), 1e-12)))
    return float(corr / tot), f"{corr}/{tot}", float(np.mean(nlls))

def main():
    t0 = time.time()
    seeds = [7101, 7109, 7121, 7127, 7207, 7211, 7213, 7219, 7229, 7237, 7243, 7247]  # 4 dev -> 8 sealed test!
    eval_bank = ex.arithmetic(91201, 160, "far")
    bptt_3 = ["full_bptt_12", "trunc_bptt_8", "trunc_bptt_2"]
    all_5 = ["full_bptt_12", "trunc_bptt_8", "trunc_bptt_2", "multi_depth_sup", "rand_depth_train"]

    res = {}
    for arch in ["shared_12loop", "untied_12layer"]:
        obs_all = {r: [] for r in all_5}
        obs_fin = {r: [] for r in all_5}
        fwd_diffs = []; grad_diffs_12_8 = []; grad_diffs_12_2 = []

        for seed in seeds:
            ref = pretrain_12loop(seed, steps=450)
            bnet = ref if arch == "shared_12loop" else expand_12(ref)
            tr_bank = ex.arithmetic(seed * 19 + 3, 128, "train")

            # Verify EXACT forward identity and distinct gradient propagation before step 1!
            _, xs, ms, fs = tr_bank
            X = torch.as_tensor(xs[:32], device="cuda", dtype=torch.long)
            ax_t = torch.tensor(AX, device="cuda")[torch.arange(32, device="cuda") % 2]
            mid_t = torch.tensor(ST, device="cuda")[torch.as_tensor([ms[i, i % 2] for i in range(32)], device="cuda")]
            end_t = torch.tensor(ST, device="cuda")[torch.as_tensor(fs[:32], device="cuda")]
            seq = torch.cat([X, ax_t[:, None], mid_t[:, None]], dim=1)
            tgt = torch.stack([ax_t, mid_t, end_t], dim=1)

            bnet.zero_grad(set_to_none=True); lg12 = bnet(seq, 12, None)[:, 0]; F.cross_entropy(lg12.reshape(-1, 64), tgt.reshape(-1)).backward()
            g12 = torch.cat([p.grad.detach().reshape(-1) for p in bnet.parameters() if p.grad is not None])
            bnet.zero_grad(set_to_none=True); lg8 = bnet(seq, 12, 8)[:, 0]; F.cross_entropy(lg8.reshape(-1, 64), tgt.reshape(-1)).backward()
            g8 = torch.cat([p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1) for p in bnet.parameters()])
            bnet.zero_grad(set_to_none=True); lg2 = bnet(seq, 12, 2)[:, 0]; F.cross_entropy(lg2.reshape(-1, 64), tgt.reshape(-1)).backward()
            g2 = torch.cat([p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1) for p in bnet.parameters()])
            fwd_diffs.append(float((lg12 - lg8).abs().max().item()))
            grad_diffs_12_8.append(float((g12 - g8).norm().item() / (g12.norm().item() + 1e-12)))
            grad_diffs_12_2.append(float((g12 - g2).norm().item() / (g12.norm().item() + 1e-12)))

            for reg in all_5:
                m_end = run_bptt_regime(bnet, tr_bank, reg, steps=25, lr=0.001)
                ob = read_obs_12(m_end, eval_bank)  # (4 depths, 4 attrs)
                obs_all[reg].append(ob.reshape(-1))
                obs_fin[reg].append(ob[3])

        # Frozen 4-dev -> 8-sealed-test evaluation!
        acc3_all, h3_all, nll3_all = frozen_eval(obs_all, bptt_3, dev_n=4)
        acc3_fin, h3_fin, nll3_fin = frozen_eval(obs_fin, bptt_3, dev_n=4)
        acc5_all, h5_all, nll5_all = frozen_eval(obs_all, all_5, dev_n=4)
        acc5_fin, h5_fin, nll5_fin = frozen_eval(obs_fin, all_5, dev_n=4)
        res[arch] = dict(
            fwd_diff_max=float(np.max(fwd_diffs)),
            grad_diff_12_vs_8=float(np.mean(grad_diffs_12_8)),
            grad_diff_12_vs_2=float(np.mean(grad_diffs_12_2)),
            bptt3_all4=dict(acc=acc3_all, hits=h3_all, nll=nll3_all),
            bptt3_fin=dict(acc=acc3_fin, hits=h3_fin, nll=nll3_fin),
            all5_all4=dict(acc=acc5_all, hits=h5_all, nll=nll5_all),
            all5_fin=dict(acc=acc5_fin, hits=h5_fin, nll=nll5_fin),
        )
        print("[Track2 %s %.1fs] fwd_diff=%.1e gdiff(12v8,12v2)=(%.3f,%.3f) | BPTT-3(12/8/2) all4=%s(NLL=%.3f) fin=%s(NLL=%.3f) | All-5 all4=%s fin=%s" % (
            arch, time.time() - t0, res[arch]["fwd_diff_max"], res[arch]["grad_diff_12_vs_8"], res[arch]["grad_diff_12_vs_2"],
            h3_all, nll3_all, h3_fin, nll3_fin, h5_all, h5_fin
        ), flush=True)

    with open(OUT_DIR / "track2_12loop_bptt.json", "w") as f:
        json.dump(dict(elapsed_s=time.time() - t0, seeds=seeds, results=res), f, indent=2)
    print("TRACK2_COMPLETE", flush=True)

if __name__ == "__main__":
    main()

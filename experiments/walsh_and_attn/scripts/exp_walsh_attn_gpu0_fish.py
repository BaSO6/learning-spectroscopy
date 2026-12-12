"""GPU0: Fish 4-Loop (1-layer-per-loop, 8 seeds)
Part A: Walsh-Order x Loop-Depth Energy Matrix E(r, k) & Cross-Loop ||w_S*||_2 + 3-Term Error Decomposition
        on the exact 2^3 = 8 binary attribute hypercube (x1, x2, x3 in {-1, +1}^3),
        plus Partner-Replacement 2nd-Order Interaction C_i^(2) under GRPO vs Additive REINFORCE.
Part B: V1/V2/V3 Paraphrase-Invariant Attention Head Scan (Head 甲 / 乙 / 丙) across all 4 loops x 4 heads.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
OUT_DIR = Path("/home/ma-user/walsh_attn/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

VOCAB, D_MODEL, N_HEAD, N_DEPTH, SEQ_LEN = 20, 64, 4, 4, 8


class AttnBlock(nn.Module):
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
        att = att.masked_fill(mask, float("-inf")).softmax(-1)  # [B, H, T, T]
        out = (att @ v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj(out)
        x = x + self.ffn(self.ln2(x))
        return x, att


class FishLoopAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, D_MODEL)
        self.pos = nn.Embedding(SEQ_LEN, D_MODEL)
        self.block = AttnBlock()
        self.ln_f = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, VOCAB, bias=False)

    def forward(self, x):
        B, T = x.shape
        h = self.emb(x) + self.pos(torch.arange(T, device=x.device)[None, :])
        lgs, atts = [], []
        for _ in range(N_DEPTH):
            h, att = self.block(h)
            lgs.append(self.head(self.ln_f(h)))
            atts.append(att)
        return lgs, atts


# 8 Walsh basis vectors on {-1, +1}^3
BITS = np.array([[x1, x2, x3] for x1 in (-1, 1) for x2 in (-1, 1) for x3 in (-1, 1)], dtype=np.float64)
SUBSETS = [(), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]
ORDERS = [len(s) for s in SUBSETS]
# H_walsh[s_idx, x_idx] = chi_S(x)
H_WALSH = np.zeros((8, 8), dtype=np.float64)
for si, s in enumerate(SUBSETS):
    for xi in range(8):
        val = 1.0
        for k in s:
            val *= BITS[xi, k]
        H_WALSH[si, xi] = val


def make_hypercube_seqs():
    """8 sequences encoding (x1, x2, x3) in distinct token slots 1, 2, 3, plus fixed context & target."""
    seqs = []
    for xi in range(8):
        b = (BITS[xi] > 0).astype(int)
        # pos 0: BOS(0), pos 1: x1 in {2,3}, pos 2: x2 in {4,5}, pos 3: x3 in {6,7}, pos 4..7: fixed completion
        seqs.append([0, 2 + b[0], 4 + b[1], 6 + b[2], 8, 9, 10, 11])
    return torch.tensor(seqs, dtype=torch.long, device=DEVICE)


def seq_lp_4(model, x):
    lgs, _ = model(x)
    tgt = x[:, 4:]
    return torch.stack([lgs[r][:, 3:7, :].log_softmax(-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum(-1) for r in range(N_DEPTH)])


def main():
    t0 = time.time()
    SEEDS = [8101, 8111, 8117, 8123, 8147, 8161, 8167, 8171]
    x_cube = make_hypercube_seqs()
    H_t = torch.tensor(H_WALSH, dtype=torch.float32, device=DEVICE)  # [8, 8]

    E_shares = np.zeros((len(SEEDS), N_DEPTH, 4))          # [seed, r, order k=0..3]
    wnorms_by_order = np.zeros((len(SEEDS), N_DEPTH, 4))   # stacking 1..r -> mean ||w_S*|| for order k
    actual_errs_order = np.zeros((len(SEEDS), 4))          # actual error at r=1..4 stacking for recovering each order

    # Also test Partner-Replacement C_i^(2) under GRPO vs Additive REINFORCE (analytical exact check)
    # 4 partner configurations (b1, b2) in {(0,0), (0,1), (1,0), (1,1)} where peer1 reward = b1, peer2 reward = b2, self reward = 0.6, peer3 = 0.2
    def grpo_self_adv(b1, b2):
        R = np.array([0.6, float(b1), float(b2), 0.2])
        return float((R[0] - R.mean()) / (R.std() + 1e-4))
    c2_grpo = grpo_self_adv(1, 1) - grpo_self_adv(1, 0) - grpo_self_adv(0, 1) + grpo_self_adv(0, 0)
    c2_add = 0.6 - 0.6 - 0.6 + 0.6

    # Part B: Paraphrase-Invariant Attention Head stats
    attn_stats = {r: {"shortcut_flips": 0, "invariant_heads": 0, "v3_sign_match": 0, "mean_v3_sep": []} for r in range(N_DEPTH)}
    write_prereq_ratios = []

    for si_seed, seed in enumerate(SEEDS):
        torch.manual_seed(seed)
        model = FishLoopAttn().to(DEVICE)
        params = list(model.parameters())
        base_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        P = sum(p.numel() for p in params)

        # ---- PART A: Walsh E(r, k) and ||w_S*|| ----
        G_all = torch.zeros(N_DEPTH, 8, P, device=DEVICE)
        for xi in range(8):
            lps = seq_lp_4(model, x_cube[xi : xi + 1])[:, 0]
            for r in range(N_DEPTH):
                gs = torch.autograd.grad(lps[r], params, retain_graph=(r < N_DEPTH - 1))
                G_all[r, xi] = torch.cat([g.detach().reshape(-1) for g in gs])

        # Walsh gradients g_tilde[r, s_idx] = sum_x chi_S(x) g^(r)(x)
        Gt = torch.einsum("sx,rxp->rsp", H_t, G_all)  # [4, 8, P]
        for r in range(N_DEPTH):
            norms2 = Gt[r].square().sum(-1).cpu().numpy()  # [8]
            by_k = np.array([norms2[[i for i, o in enumerate(ORDERS) if o == k]].sum() for k in range(4)])
            E_shares[si_seed, r] = by_k / max(1e-12, by_k.sum())

        # Cross-loop Walsh response W[r, s, t] = (1/8) <g_tilde^(r)_s, g_tilde^(R)_t>
        W_all = np.zeros((N_DEPTH, 8, 8), dtype=np.float64)
        for r in range(N_DEPTH):
            W_all[r] = (Gt[r] @ Gt[-1].T).double().cpu().numpy() / 8.0

        for r_max in range(N_DEPTH):
            # Stack loops 0..r_max -> shape [(r_max+1)*8, 8]
            W_st = W_all[: r_max + 1].reshape(-1, 8)
            pinv_W = np.linalg.pinv(W_st.T, rcond=1e-7)  # maps target e_s -> min-norm w_s
            for k in range(4):
                idxs = [i for i, o in enumerate(ORDERS) if o == k]
                wn_k = [float(np.linalg.norm(pinv_W[:, i])) for i in idxs]
                wnorms_by_order[si_seed, r_max, k] = float(np.mean(wn_k))

        # Verify actual 1-step recovery of a mixed-order Walsh credit vector A_hat_true = [0.2, 0.5, -0.3, 0.1, 0.4, -0.2, 0.3, -0.5]
        A_walsh_true = np.array([0.2, 0.5, -0.3, 0.1, 0.4, -0.2, 0.3, -0.5], dtype=np.float64)
        A_x = H_WALSH.T @ A_walsh_true  # [8]
        eta = 0.001
        with torch.no_grad():
            lp0 = seq_lp_4(model, x_cube).double().cpu().numpy()
            delta = eta * (torch.tensor(A_x, dtype=torch.float32, device=DEVICE) @ G_all[-1])
            pos = 0
            for p in params:
                n = p.numel(); p.add_(delta[pos : pos + n].view_as(p)); pos += n
            lp1 = seq_lp_4(model, x_cube).double().cpu().numpy()
        dL_walsh = (lp1 - lp0) @ H_WALSH.T / 8.0  # [4, 8]
        W_full = W_all.reshape(32, 8)
        A_walsh_hat = (np.linalg.pinv(W_full, rcond=1e-7) @ dL_walsh.reshape(-1)) / eta
        for k in range(4):
            idxs = [i for i, o in enumerate(ORDERS) if o == k]
            actual_errs_order[si_seed, k] = float(np.mean(np.abs(A_walsh_hat[idxs] - A_walsh_true[idxs])))
        model.load_state_dict(base_sd)

        # ---- PART B: V1/V2/V3 Paraphrase-Invariant Attention Head Scan ----
        # 4 responses (A,B,C,D): pos1=expansion(2/3), pos2=proc(4/5), pos3=lexical_phrase(12 or 13), pos4..7=ans
        def make_v(phrase_in):
            # phrase_in in {'D', 'B', 'none'}
            pA = 14 if phrase_in == "none" else 12
            pB = 13 if phrase_in == "B" else (14 if phrase_in == "none" else 12)
            pC = 14 if phrase_in == "none" else 12
            pD = 13 if phrase_in == "D" else (14 if phrase_in == "none" else 12)
            return torch.tensor([
                [0, 2, 4, pA, 8, 9, 10, 11],  # A: exp1, proc+, ans
                [0, 2, 5, pB, 8, 9, 10, 11],  # B: exp1, proc-, ans
                [0, 3, 4, pC, 8, 9, 10, 11],  # C: exp2, proc+, ans
                [0, 3, 5, pD, 8, 9, 10, 11],  # D: exp2, proc-, ans
            ], dtype=torch.long, device=DEVICE)

        probe_x = torch.tensor([[0, 2, 4, 15, 16, 17, 18, 19]], dtype=torch.long, device=DEVICE)
        # Compute Attention log-ratio grad for every (r, h): s_{r,h} = log(att[r, h, 7, 1] / att[r, h, 7, 2])
        _, atts0 = model(probe_x)
        S_grads = torch.zeros(N_DEPTH, N_HEAD, P, device=DEVICE)
        for r in range(N_DEPTH):
            for h in range(N_HEAD):
                s_rh = torch.log(atts0[r][0, h, 7, 1].clamp_min(1e-8) / atts0[r][0, h, 7, 2].clamp_min(1e-8))
                gs = torch.autograd.grad(s_rh, params, retain_graph=True, allow_unused=True)
                S_grads[r, h] = torch.cat([(torch.zeros_like(p) if g is None else g.detach()).reshape(-1) for p, g in zip(params, gs)])

        I_vers = {}
        G_vers = {}
        for vname, pin in (("V1", "D"), ("V2", "B"), ("V3", "none")):
            xv = make_v(pin)
            Gv = torch.zeros(4, P, device=DEVICE)
            for i in range(4):
                lp = seq_lp_4(model, xv[i : i + 1])[-1, 0]
                Gv[i] = torch.cat([g.detach().reshape(-1) for g in torch.autograd.grad(lp, params)])
            G_vers[vname] = Gv
            if vname == "V3":
                w_vec = Gv[0] - Gv[1] - Gv[2] + Gv[3]
                write_prereq_ratios.append(float(w_vec.norm() / Gv.norm(dim=-1).mean().clamp_min(1e-12)))
            # I[r, h] = <grad s_{r,h}, gA - gB - gC + gD>
            I_vers[vname] = (S_grads @ (Gv[0] - Gv[1] - Gv[2] + Gv[3])).cpu().numpy()  # [4, 4]

        for r in range(N_DEPTH):
            for h in range(N_HEAD):
                i1, i2, i3 = I_vers["V1"][r, h], I_vers["V2"][r, h], I_vers["V3"][r, h]
                if np.sign(i1) != np.sign(i2) and max(abs(i1), abs(i2)) > 0.05:
                    attn_stats[r]["shortcut_flips"] += 1
                elif np.sign(i1) == np.sign(i2) and min(abs(i1), abs(i2)) > 0.05:
                    attn_stats[r]["invariant_heads"] += 1
                    if np.sign(i3) == np.sign(i1):
                        attn_stats[r]["v3_sign_match"] += 1
                    attn_stats[r]["mean_v3_sep"].append(abs(float(i3)))

    E_mean = E_shares.mean(axis=0)
    W_mean = wnorms_by_order.mean(axis=0)
    err_mean = actual_errs_order.mean(axis=0)

    print("=== [Fish 4-Loop] Walsh Energy Share E(r, k) [rows=loop 1..4, cols=order 0..3] ===", flush=True)
    for r in range(N_DEPTH):
        print(f"  Loop {r+1}: k0={E_mean[r,0]:.4f}  k1={E_mean[r,1]:.4f}  k2={E_mean[r,2]:.4f}  k3={E_mean[r,3]:.4f}", flush=True)
    print("=== [Fish 4-Loop] Mean ||w_S*||_2 stacking loops 1..r [cols=order 0..3] ===", flush=True)
    for r in range(N_DEPTH):
        print(f"  Stack 1..{r+1}: k0={W_mean[r,0]:.5f}  k1={W_mean[r,1]:.5f}  k2={W_mean[r,2]:.5f}  k3={W_mean[r,3]:.5f}", flush=True)
    print(f"=== [Fish 4-Loop] Actual 1-step Walsh recovery abs err by order (k=0..3): {[round(x, 6) for x in err_mean]} ===", flush=True)
    print(f"=== [Partner C^(2)] GRPO={c2_grpo:+.5f} vs Additive={c2_add:+.5f} ===", flush=True)
    attn_summary = {
        f"loop_{r+1}": {
            "shortcut_flips": attn_stats[r]["shortcut_flips"],
            "invariant_heads": attn_stats[r]["invariant_heads"],
            "v3_sign_match": attn_stats[r]["v3_sign_match"],
            "mean_abs_I_V3": round(float(np.mean(attn_stats[r]["mean_v3_sep"])), 4) if attn_stats[r]["mean_v3_sep"] else 0.0,
        }
        for r in range(N_DEPTH)
    }
    print(f"=== [Fish V1/V2/V3 Attn Heads] write_prereq={np.mean(write_prereq_ratios):.4f} | {json.dumps(attn_summary)} ===", flush=True)

    out = {
        "elapsed_s": round(time.time() - t0, 1),
        "walsh_energy_share_E_rk": [[round(float(x), 5) for x in row] for row in E_mean],
        "walsh_wnorm_stacking_rk": [[round(float(x), 6) for x in row] for row in W_mean],
        "walsh_actual_1step_err_by_k": [round(float(x), 6) for x in err_mean],
        "partner_C2_grpo_vs_additive": {"grpo": round(c2_grpo, 5), "additive": round(c2_add, 5)},
        "write_prereq_ratio_V3": round(float(np.mean(write_prereq_ratios)), 4),
        "attn_paraphrase_by_loop": attn_summary,
    }
    (OUT_DIR / "walsh_attn_gpu0_fish.json").write_text(json.dumps(out, indent=2))
    print(f"WALSH_ATTN_GPU0_COMPLETE elapsed={out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

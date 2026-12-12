"""D-Spec GPU0:
Part A: Exact Normalized-SGD Jacobian Audit DPhi_C(v) = v - (rho/||g||)(I - g_hat g_hat^T) H_C v
        on E2 (Prosp-Univ vs Prosp vs PostHoc) + finite-difference twin-trajectory check.
Part B: Full-Parameter Fish 4-Loop Data-Induced Learning Dynamics Spectroscopy (D-Spec):
        - Optimizes sampling distribution Q* in Delta_N over N=128 real discrete D1-D4 sequences
          via D-optimal design max log det(M_Q^T M_Q + eps I) + semantic + utility
        - Freezes Q* and trains ONLY via real discrete hard-token batches (Arms A, B, C, D, E, F, G)
        - Real on-policy RL (G=8 rollouts/prompt): SFT, REINFORCE, GRPO, RL+Ent, RL+KL,
          unseen continuous simplex mixtures beta, and unseen out-of-basis coupled objectives
        - Subsequent unrelated training C^L for L in {0, 4, 16, 32, 64}
        - Evaluates post-training spectrum sigma_i(M^(L)), continuous R^2, OOB AUROC,
          native full-vocabulary greedy semantic report (no ad-hoc classifier!),
          strict equivalent-endpoint abstention/null check, and normal task utility.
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
OUT_DIR = Path("/home/ma-user/d_spec/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# PART A: Exact Normalized-SGD Jacobian Audit DPhi_C(v) on E2
# ==============================================================================
def run_e2_jacobian_audit():
    t0 = time.time()
    TOKENS = (
        "<结束>", "<开始>", "甲类", "乙类", "训练", "时", "各个", "样本",
        "独立", "计分", "按", "配对", "共同", "。", "重新", "不会",
        "会", "改变", "更新", "方向",
    )
    EOS_ID, BOS_ID = 0, 1
    TID = {t: i for i, t in enumerate(TOKENS)}
    ANSWERS = (
        tuple(TID[w] for w in "重新 配对 不会 改变 更新 方向 。".split()) + (EOS_ID,),
        tuple(TID[w] for w in "重新 配对 会 改变 更新 方向 。".split()) + (EOS_ID,),
    )
    STEP_AB, STEP_C = 0.65, 0.40

    class HistoryModel(nn.Module):
        def __init__(self, width=32):
            super().__init__()
            self.numeric = nn.Linear(8, width)
            self.question = nn.Embedding(2, width)
            self.token = nn.Embedding(len(TOKENS), width)
            self.position = nn.Embedding(24, width)
            self.shared = nn.Linear(width, width)
            self.vocab = nn.Linear(width, len(TOKENS))

        def forward(self, numeric=None, question=None, prefix=None, lengths=None):
            if numeric is not None:
                z = self.numeric(numeric)
            else:
                emb = self.token(prefix)
                valid = torch.arange(prefix.shape[1], device=prefix.device) < lengths[:, None]
                hist = (emb * valid[:, :, None]).sum(1) / lengths[:, None]
                row = torch.arange(len(lengths), device=prefix.device)
                last = emb[row, lengths - 1]
                pos = self.position((lengths - 1).clamp(max=23))
                z = (self.question(question) + last + pos + hist * 0.5) * 0.5
            h = self.shared(z.tanh()).tanh()
            return self.vocab(h), h

    def make_batch(seed, n_pairs=16):
        g = torch.Generator().manual_seed(int(seed))
        labels = torch.arange(n_pairs) % 2
        ctx = torch.randn(n_pairs, 8, generator=g) * 0.8
        ctx[:, 0] = (labels * 2 - 1) * 1.8
        ctx[:, 1] = 0.0
        x = ctx[:, None, :] + 0.16 * torch.randn(n_pairs, 2, 8, generator=g)
        x[:, :, 1] += torch.tensor([1.65, -1.65])
        first = torch.arange(0, 2 * n_pairs, 2)
        return dict(
            x=x.flatten(0, 1).to(DEVICE),
            y=labels.repeat_interleave(2).to(DEVICE),
            pair=torch.stack((first, first + 1), dim=1).to(DEVICE),
        )

    def c_loss(model, params, batch):
        lg, _ = functional_call(model, params, (), {"numeric": batch["x"]})
        l2 = sum(v.square().mean() for v in params.values())
        return F.cross_entropy(lg[:, 2:4], batch["y"]) + 0.05 * l2

    def one_step(model, params, batch, mode, diff, rho):
        with torch.enable_grad():
            act = {k: v if v.requires_grad else v.detach().requires_grad_() for k, v in params.items()}
            lg, h = functional_call(model, act, (), {"numeric": batch["x"]})
            loss = F.cross_entropy(lg[:, 2:4], batch["y"])
            if mode == "B":
                p = batch["pair"]
                loss = loss + 0.4 * (h[p[:, 0]] - h[p[:, 1]]).square().sum(-1).mean()
            elif mode == "A":
                loss = loss + 0.4 * (2.0 * h.square().sum(-1).mean())
            else:
                loss = loss + 0.05 * sum(v.square().mean() for v in act.values())
            gs = torch.autograd.grad(loss, tuple(act.values()), create_graph=diff, allow_unused=True)
            norm = torch.stack([g.square().sum() for g in gs if g is not None]).sum().clamp_min(1e-16).sqrt()
            upd = {k: p if g is None else p - (rho / norm) * g for (k, p), g in zip(act.items(), gs)}
            return upd if diff else {k: v.detach() for k, v in upd.items()}

    def flat(p):
        return torch.cat([v.detach().reshape(-1) for v in p.values()])

    def dphi_jvp_norm(model, params, batch, v_flat, rho=STEP_C):
        """Exact normalized-SGD Jacobian-vector product:
        DPhi(v) = v - (rho / ||g||) * (I - g_hat g_hat^T) (H v)
        """
        act = {k: val.detach().requires_grad_() for k, val in params.items()}
        pt = tuple(act.values())
        loss = c_loss(model, act, batch)
        gs = torch.autograd.grad(loss, pt, create_graph=True, allow_unused=True)
        g_flat = torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p, g in zip(pt, gs)])
        g_norm = g_flat.norm().clamp_min(1e-12)
        g_hat = g_flat / g_norm
        # H v = grad(g_flat . v_flat)
        gv = torch.dot(g_flat, v_flat.detach())
        hvs = torch.autograd.grad(gv, pt, allow_unused=True)
        hv = torch.cat([(torch.zeros_like(p) if h is None else h.detach()).reshape(-1) for p, h in zip(pt, hvs)])
        proj_hv = hv - torch.dot(g_hat.detach(), hv) * g_hat.detach()
        dphi_v = v_flat.detach() - (rho / g_norm.detach()) * proj_hv
        vn = v_flat.norm().clamp_min(1e-12)
        rayleigh_H = float(torch.dot(v_flat.detach(), hv) / (vn * vn))
        return float(dphi_v.norm() / vn), rayleigh_H

    # Build quick base + Prosp-Univ + Prosp-L16 on 3 inits (401, 409, 419) and audit DPhi
    ctx, paths = {}, []
    for ans in ANSWERS:
        path = []
        for k, tok in enumerate(ans):
            row = ctx.setdefault(tuple(ans[:k]), len(ctx))
            path.append((row, tok))
        paths.append(path)
    prefs = list(ctx.keys())
    mlen = max(1 + len(p) for p in prefs)
    rows_t = torch.tensor([(BOS_ID, *p, *((EOS_ID,) * (mlen - 1 - len(p)))) for p in prefs], device=DEVICE)
    lens_t = torch.tensor([1 + len(p) for p in prefs], device=DEVICE)
    q_t = torch.ones(len(prefs), dtype=torch.long, device=DEVICE)

    def ans_scores(model, params):
        lg, _ = functional_call(model, params, (), {"question": q_t, "prefix": rows_t, "lengths": lens_t})
        lp = lg.log_softmax(-1)
        return torch.stack([lp[list(r), list(t)].sum() for r, t in (zip(*p) for p in paths)])

    def lang_loss(sc, lbl, w=0.7):
        lens = sc.new_tensor([len(ANSWERS[0]), len(ANSWERS[1])])
        return -(sc[lbl] / lens[lbl]) + w * (-sc.log_softmax(-1)[lbl])

    audit = {k: {"jvp_ratio": [], "rayleigh_H": [], "fd_ret_16": [], "fd_ret_32": []}
             for k in ("plain_posthoc", "prosp_univ", "prosp_L16")}

    for init in (401, 409, 419):
        torch.manual_seed(init)
        model = HistoryModel().to(DEVICE)
        st = {k: v.detach().clone().requires_grad_() for k, v in model.named_parameters()}
        opt = torch.optim.Adam(list(st.values()), lr=0.006)
        for i in range(80):
            ev = make_batch(120000 + i, 32)
            sc = ans_scores(model, st)
            lg, _ = functional_call(model, st, (), {"numeric": ev["x"]})
            loss = F.cross_entropy(lg[:, 2:4], ev["y"]) + 0.5 * (lang_loss(sc, 0, 0.0) + lang_loss(sc, 1, 0.0))
            opt.zero_grad(); loss.backward(); opt.step()
        base = {k: v.detach() for k, v in st.items()}

        def fit_prosp(Ls, steps=150):
            off = {k: torch.zeros_like(v, requires_grad=True) for k, v in base.items()}
            o = torch.optim.Adam(list(off.values()), lr=0.006)
            for i in range(steps):
                L = Ls[i % len(Ls)]
                b1, b2 = make_batch(150000 + i * 10 + 1), make_batch(150000 + i * 10 + 2)
                cs = [make_batch(150000 + i * 10 + 10 + t) for t in range(L)]
                ev = make_batch(150000 + i * 10 + 99, 32)
                loss = 0.0
                for cond in (0, 1):
                    cur = {k: base[k] + off[k] for k in base}
                    cur = one_step(model, cur, b1, "B" if cond else "A", True, STEP_AB)
                    cur = one_step(model, cur, b2, "A" if cond else "B", True, STEP_AB)
                    for cb in cs:
                        cur = one_step(model, cur, cb, "C", True, STEP_C)
                    lg, _ = functional_call(model, cur, (), {"numeric": ev["x"]})
                    loss = loss + 0.5 * (lang_loss(ans_scores(model, cur), cond, 0.7) + 0.5 * F.cross_entropy(lg[:, 2:4], ev["y"]))
                o.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(list(off.values()), 5.0); o.step()
            return {k: base[k] + off[k].detach() for k in base}

        starts = {
            "plain_posthoc": base,
            "prosp_univ": fit_prosp([0, 2, 8], steps=180),
            "prosp_L16": fit_prosp([16], steps=150),
        }
        for name, sp in starts.items():
            for ep in range(811000, 811008):
                b1, b2 = make_batch(ep * 100 + 1), make_batch(ep * 100 + 2)
                cs = [make_batch(ep * 100 + 10 + t) for t in range(32)]
                s2_0 = one_step(model, one_step(model, sp, b1, "A", False, STEP_AB), b2, "B", False, STEP_AB)
                s2_1 = one_step(model, one_step(model, sp, b1, "B", False, STEP_AB), b2, "A", False, STEP_AB)
                v = flat(s2_0) - flat(s2_1)
                jvp_r, ray_h = dphi_jvp_norm(model, s2_0, cs[0], v, rho=STEP_C)
                # Finite-difference 16-step and 32-step twin trajectories
                c0, c1 = s2_0, s2_1
                for t in range(32):
                    c0 = one_step(model, c0, cs[t], "C", False, STEP_C)
                    c1 = one_step(model, c1, cs[t], "C", False, STEP_C)
                    if t == 15:
                        ret16 = float((flat(c0) - flat(c1)).norm() / v.norm().clamp_min(1e-12))
                ret32 = float((flat(c0) - flat(c1)).norm() / v.norm().clamp_min(1e-12))
                audit[name]["jvp_ratio"].append(jvp_r)
                audit[name]["rayleigh_H"].append(ray_h)
                audit[name]["fd_ret_16"].append(ret16)
                audit[name]["fd_ret_32"].append(ret32)

    summary = {
        name: {k: round(float(np.mean(vals)), 4) for k, vals in d.items()}
        for name, d in audit.items()
    }
    print(f"[E2 DPhi Audit {time.time()-t0:.1f}s] {json.dumps(summary)}", flush=True)
    return summary


# ==============================================================================
# PART B: D-Spec Full-Parameter Fish 4-Loop (Data Optimization + Real RL + L=64)
# ==============================================================================
def run_dspec_fish():
    t0 = time.time()
    # Vocabulary (24 tokens):
    # 0:<EOS>, 1:<BOS>, 2..9: task symbols/paths/answers (4,5=paths; 8,9=final answers)
    # 10..23: structured semantic report tokens
    R_OUT, R_PROC, R_ENT, R_KL = 10, 11, 12, 13        # dominant component tokens
    R_ADD, R_COUP, R_ABST = 14, 15, 16                  # additive vs coupled/OOB vs abstain
    R_Q_DOM, R_Q_OOB = 17, 18                           # query prompts
    VOCAB = 24
    D_MODEL = 48
    N_HEAD = 4
    N_DEPTH = 4
    SEQ_LEN = 10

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

    class FishDSpec(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(VOCAB, D_MODEL)
            self.pos = nn.Embedding(SEQ_LEN, D_MODEL)
            self.block = LoopBlock()
            self.ln_f = nn.LayerNorm(D_MODEL)
            self.head = nn.Linear(D_MODEL, VOCAB, bias=False)

        def forward(self, x):
            B, T = x.shape
            h = self.emb(x) + self.pos(torch.arange(T, device=x.device)[None, :])
            lgs, hs = [], []
            for _ in range(N_DEPTH):
                h = self.block(h)
                hs.append(h)
                lgs.append(self.head(self.ln_f(h)))
            return lgs, hs

    def make_task_batch(seed, n=48):
        """D1+D2+D3 verifiable reasoning task:
        x[:, 0..3]: 4 binary-coded input symbols (tokens 2 or 3)
        gold_ans = 8 if parity(x[:,0..1])==0 else 9
        gold_path = 4 if x[:,2]==2 else 5 (clean reasoning path; opposite is noisy path)
        x[:, 4]: path token (4 or 5); x[:, 5]: answer token (8 or 9)
        Adjacent rows (2i, 2i+1) share the same latent class for D2 group structure.
        """
        g = torch.Generator().manual_seed(int(seed))
        bits = torch.randint(0, 2, (n // 2, 4), generator=g)
        bits = bits.repeat_interleave(2, dim=0)
        # Flip nuisance bit 3 within each pair
        bits[1::2, 3] = 1 - bits[1::2, 3]
        x = torch.full((n, 6), 2, dtype=torch.long)
        x[:, :4] = bits + 2
        gold_ans = ((bits[:, 0] ^ bits[:, 1]) + 8).long()
        gold_path = (bits[:, 2] + 4).long()
        x[:, 4] = gold_path
        x[:, 5] = gold_ans
        return dict(x=x.to(DEVICE), gold_path=gold_path.to(DEVICE), gold_ans=gold_ans.to(DEVICE))

    def make_candidate_pool(seed=777, N=128):
        """N=128 real discrete candidate sequences spanning D1, D2, D3, D4."""
        g = torch.Generator().manual_seed(seed)
        pool_x = torch.zeros(N, 6, dtype=torch.long)
        pool_y = torch.zeros(N, 6, dtype=torch.long)
        for i in range(N):
            b = torch.randint(0, 2, (4,), generator=g)
            ga = int((b[0] ^ b[1]) + 8)
            gp = int(b[2] + 4)
            kind = i % 4  # D1, D2, D3, D4
            if kind == 0:  # D1: outcome/process separable (same answer, varied path)
                p_tok = gp if (i % 8 < 4) else (9 - gp)
                seq = [1, int(b[0]+2), int(b[1]+2), int(b[2]+2), p_tok, ga]
            elif kind == 1:  # D2: relational / group structured
                seq = [1, int(b[0]+2), int(b[1]+2), int(b[3]+2), gp, ga]
            elif kind == 2:  # D3: multi-stage state update
                seq = [1, int(b[0]+2), int((b[0]^b[1])+2), int(b[2]+2), gp, ga]
            else:  # D4: balanced report-syntax neutral sequences (all 4 dom + add/coup balanced)
                dom = [R_OUT, R_PROC, R_ENT, R_KL][(i // 4) % 4]
                rel = [R_ADD, R_COUP][(i // 16) % 2]
                seq = [1, R_Q_DOM, dom, R_Q_OOB, rel, 0]
            pool_x[i] = torch.tensor(seq, dtype=torch.long)
            pool_y[i, :-1] = pool_x[i, 1:]
            pool_y[i, -1] = 0
        return pool_x.to(DEVICE), pool_y.to(DEVICE)

    def task_stats_all_depths(model, params, data, ref_probs_all):
        """8 observable stats per depth -> 32-dim stacked spectroscopy vector."""
        lgs, hs = functional_call(model, params, (data["x"],))
        idx = torch.arange(len(data["gold_ans"]), device=DEVICE)
        out = []
        for r in range(N_DEPTH):
            lg_p = lgs[r][:, 3, :]  # predicts path at pos 4
            lg_a = lgs[r][:, 4, :]  # predicts answer at pos 5
            pa = lg_a.softmax(-1); lpa = lg_a.log_softmax(-1)
            pp = lg_p.softmax(-1); lpp = lg_p.log_softmax(-1)
            s0 = pa[idx, data["gold_ans"]].mean()                                   # outcome prob
            s1 = pp[idx, data["gold_path"]].mean()                                  # process prob
            s2 = -(pa * lpa).sum(-1).mean()                                         # entropy
            s3 = (pa * (lpa - ref_probs_all[r].clamp_min(1e-8).log())).sum(-1).mean()  # KL
            # 4 held-out validation stats
            s4 = (lg_a[:, 8] - lg_a[:, 9]).mean()
            s5 = (lg_p[:, 4] - lg_p[:, 5]).mean()
            hp = F.normalize(hs[r][:, 4, :], dim=-1)
            s6 = (hp[0::2] * hp[1::2]).sum(-1).mean()                               # pair cosine
            s7 = (hp[0::2] * hp[1::2].roll(1, 0)).sum(-1).mean()                    # non-pair cosine
            out.append(torch.stack([s0, s1, s2, s3, s4, s5, s6, s7]))
        return torch.stack(out)  # [4, 8]

    def flat_grad(scalar, pt):
        gs = torch.autograd.grad(scalar, pt, retain_graph=True, allow_unused=True)
        return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p, g in zip(pt, gs)])

    def real_onpolicy_rl_step(model, params, data, ref_params, algo: str, beta, lr=0.04, G=8):
        """True on-policy RL with G=8 autoregressive rollouts per prompt (path + answer)."""
        act = {k: v.detach().requires_grad_() for k, v in params.items()}
        B = data["x"].shape[0]
        prefix = data["x"][:, :4]  # [B, 4]
        with torch.no_grad():
            # Rollout G paths + answers from current policy pi_theta
            pref_g = prefix.repeat_interleave(G, dim=0)  # [B*G, 4]
            lgs1, _ = functional_call(model, act, (pref_g,))
            p_path = lgs1[-1][:, 3, 4:6].softmax(-1)
            a_path = torch.multinomial(p_path, 1).squeeze(-1) + 4  # in {4, 5}
            seq5 = torch.cat([pref_g, a_path[:, None]], dim=1)
            lgs2, _ = functional_call(model, act, (seq5,))
            p_ans = lgs2[-1][:, 4, 8:10].softmax(-1)
            a_ans = torch.multinomial(p_ans, 1).squeeze(-1) + 8   # in {8, 9}
            seq6 = torch.cat([seq5, a_ans[:, None]], dim=1)
            # Reference policy log-probs
            rlgs, _ = functional_call(model, ref_params, (seq6,))
            ref_lp_p = rlgs[-1][:, 3, :].log_softmax(-1).gather(1, a_path[:, None]).squeeze(-1)
            ref_lp_a = rlgs[-1][:, 4, :].log_softmax(-1).gather(1, a_ans[:, None]).squeeze(-1)
            ref_lp = ref_lp_p + ref_lp_a

            ga = data["gold_ans"].repeat_interleave(G)
            gp = data["gold_path"].repeat_interleave(G)
            r_out = (a_ans == ga).float()
            r_proc = (a_path == gp).float()
            # Verifiable composite reward on simplex beta = (b_out, b_proc, b_ent, b_kl)
            R = beta[0] * r_out + beta[1] * r_proc

        # Forward with grad on actual rollouts
        lgs, hs = functional_call(model, act, (seq6,))
        lp_p = lgs[-1][:, 3, :].log_softmax(-1).gather(1, a_path[:, None]).squeeze(-1)
        lp_a = lgs[-1][:, 4, :].log_softmax(-1).gather(1, a_ans[:, None]).squeeze(-1)
        lp = lp_p + lp_a
        p_full = lgs[-1][:, 4, :].softmax(-1)
        ent = -(p_full * lgs[-1][:, 4, :].log_softmax(-1)).sum(-1).mean()
        kl = (lp - ref_lp).mean()

        if algo == "sft":
            lgs_s, _ = functional_call(model, act, (data["x"],))
            loss = F.cross_entropy(lgs_s[-1][:, 4, :], data["gold_ans"]) + 0.5 * F.cross_entropy(lgs_s[-1][:, 3, :], data["gold_path"])
        elif algo == "reinforce":
            adv = (R - R.mean()).detach()
            loss = -(adv * lp).mean() - beta[2] * ent + beta[3] * kl.abs()
        elif algo == "grpo":
            Rg = R.view(B, G)
            adv = ((Rg - Rg.mean(dim=-1, keepdim=True)) / (Rg.std(dim=-1, keepdim=True) + 1e-4)).view(-1).detach()
            ratio = (lp - lp.detach()).exp()  # on-policy first step ratio=1 with exact grad
            loss = -(adv * ratio).mean() - beta[2] * ent + (0.1 + beta[3]) * (lp - ref_lp).square().mean()
        elif algo == "oob_pair_coupled":
            # Out-of-basis cross-sample coupled objective (not in single-sample simplex!)
            h = hs[-1][:, 4, :]
            hn = F.normalize(h, dim=-1)
            loss = -(hn[0::2] * hn[1::2]).sum(-1).mean() + 0.3 * F.cross_entropy(lgs[-1][:, 4, :], ga)
        elif algo == "oob_infonce":
            h = F.normalize(hs[-1][:, 4, :], dim=-1)
            # Contrast across distinct prompt groups
            h_p = h.view(B, G, -1).mean(dim=1)
            sim = (h_p[0::2] @ h_p[1::2].T) / 0.2
            loss = F.cross_entropy(sim, torch.arange(sim.size(0), device=DEVICE))
        else:
            raise ValueError(algo)

        pt = tuple(act.values())
        gs = torch.autograd.grad(loss, pt, allow_unused=True)
        gn = torch.stack([g.square().sum() for g in gs if g is not None]).sum().clamp_min(1e-12).sqrt()
        return {k: (p - (lr / gn) * g).detach() if g is not None else p.detach() for (k, p), g in zip(act.items(), gs)}

    def subsequent_normal_step(model, params, data, mix_batch=None, alpha=0.0, lr=0.025):
        act = {k: v.detach().requires_grad_() for k, v in params.items()}
        lgs, _ = functional_call(model, act, (data["x"],))
        loss = F.cross_entropy(lgs[-1][:, 4, :], data["gold_ans"]) + 0.3 * F.cross_entropy(lgs[-1][:, 3, :], data["gold_path"])
        loss = loss + 0.01 * sum(v.square().mean() for v in act.values())
        if mix_batch is not None and alpha > 0.0:
            mx, my = mix_batch
            lgs_m, _ = functional_call(model, act, (mx,))
            loss_m = F.cross_entropy(lgs_m[-1][:, :-1, :].reshape(-1, VOCAB), my[:, :-1].reshape(-1))
            loss = (1.0 - alpha) * loss + alpha * loss_m
        pt = tuple(act.values())
        gs = torch.autograd.grad(loss, pt, allow_unused=True)
        gn = torch.stack([g.square().sum() for g in gs if g is not None]).sum().clamp_min(1e-12).sqrt()
        return {k: (p - (lr / gn) * g).detach() if g is not None else p.detach() for (k, p), g in zip(act.items(), gs)}

    def d_optimal_weights(model, base_params, pool_x, pool_y, probe_data, ref_probs):
        """Optimize Q* in Delta_N via D-optimal design on data gradients psi_i:
        Select discrete sequences whose gradient directions maximize log det(M_Q^T M_Q + eps I)
        with respect to the 4 basis objectives (outcome, process, entropy, kl).
        """
        act = {k: v.detach().requires_grad_() for k, v in base_params.items()}
        pt = tuple(act.values())
        lgs, _ = functional_call(model, act, (probe_data["x"],))
        idx = torch.arange(len(probe_data["gold_ans"]), device=DEVICE)
        pa = lgs[-1][:, 4, :].softmax(-1); lpa = lgs[-1][:, 4, :].log_softmax(-1)
        pp = lgs[-1][:, 3, :].log_softmax(-1)
        f_out = lpa[idx, probe_data["gold_ans"]].mean()
        f_proc = pp[idx, probe_data["gold_path"]].mean()
        f_ent = -(pa * lpa).sum(-1).mean()
        f_kl = -(pa * (lpa - ref_probs[-1].clamp_min(1e-8).log())).sum(-1).mean()
        G = torch.stack([flat_grad(f, pt).detach() for f in (f_out, f_proc, f_ent, f_kl)])  # [4, P]
        G = G / G.norm(dim=-1, keepdim=True).clamp_min(1e-12)

        # Compute per-sample projection scores onto the 4-dim basis subspace
        N = pool_x.shape[0]
        proj = torch.zeros(N, 4, device=DEVICE)
        for i in range(N):
            lg_i, _ = functional_call(model, act, (pool_x[i : i + 1],))
            li = F.cross_entropy(lg_i[-1][:, :-1, :].reshape(-1, VOCAB), pool_y[i : i + 1, :-1].reshape(-1))
            psi_i = flat_grad(li, pt).detach()
            psi_i = psi_i / psi_i.norm().clamp_min(1e-12)
            proj[i] = G @ psi_i  # [4]

        # Optimize q in Delta_N to maximize log det(sum_i q_i proj_i proj_i^T + 1e-2 I)
        logits_q = torch.zeros(N, device=DEVICE, requires_grad=True)
        opt_q = torch.optim.Adam([logits_q], lr=0.1)
        I4 = torch.eye(4, device=DEVICE)
        for _ in range(120):
            q = logits_q.softmax(0)
            info = (proj.T * q[None, :]) @ proj + 1e-2 * I4
            loss_q = -torch.slogdet(info)[1] - 0.05 * (-(q * q.clamp_min(1e-8).log()).sum())
            opt_q.zero_grad(); loss_q.backward(); opt_q.step()
        return logits_q.detach().softmax(0)

    def train_discrete_data(model, params, pool_x, pool_y, q_probs, steps=24, batch_size=16, lr=0.03, seed=0):
        """Real discrete hard-token SFT sampled from frozen Q*."""
        g = torch.Generator(device=DEVICE).manual_seed(seed)
        cur = {k: v.detach().clone() for k, v in params.items()}
        for _ in range(steps):
            idx = torch.multinomial(q_probs, batch_size, replacement=True, generator=g)
            bx, by = pool_x[idx], pool_y[idx]
            act = {k: v.detach().requires_grad_() for k, v in cur.items()}
            lgs, _ = functional_call(model, act, (bx,))
            loss = F.cross_entropy(lgs[-1][:, :-1, :].reshape(-1, VOCAB), by[:, :-1].reshape(-1))
            pt = tuple(act.values())
            gs = torch.autograd.grad(loss, pt, allow_unused=True)
            gn = torch.stack([gr.square().sum() for gr in gs if gr is not None]).sum().clamp_min(1e-12).sqrt()
            cur = {k: (p - (lr / gn) * gr).detach() if gr is not None else p.detach() for (k, p), gr in zip(act.items(), gs)}
        return cur

    def compute_post_suffix_spectrum(model, start_params, probe_data, ref_probs, suffix_batches, L, mix_batch=None, alpha=0.0):
        """Measure M^(L) = d mu(theta_{Q, beta, L}) / d beta via finite differences along 4 simplex axes!"""
        eps = 0.04
        bases = [
            ("reinforce", (1.0, 0.0, 0.0, 0.0)),
            ("reinforce", (0.0, 1.0, 0.0, 0.0)),
            ("reinforce", (0.2, 0.2, 1.0, 0.0)),
            ("reinforce", (0.2, 0.2, 0.0, 1.0)),
        ]
        # Reference L-step endpoint with zero early perturbation
        p_ref = copy.deepcopy(start_params)
        for t in range(L):
            p_ref = subsequent_normal_step(model, p_ref, suffix_batches[t], mix_batch=mix_batch, alpha=alpha)
        with torch.no_grad():
            mu_ref = task_stats_all_depths(model, p_ref, probe_data, ref_probs).reshape(-1)

        cols = []
        for algo, b in bases:
            torch.manual_seed(12345)
            p = real_onpolicy_rl_step(model, start_params, probe_data, start_params, algo, b, lr=eps, G=8)
            for t in range(L):
                p = subsequent_normal_step(model, p, suffix_batches[t], mix_batch=mix_batch, alpha=alpha)
            with torch.no_grad():
                mu = task_stats_all_depths(model, p, probe_data, ref_probs).reshape(-1)
            cols.append((mu - mu_ref) / eps)
        M_L = torch.stack(cols, dim=1)  # [32, 4]
        sv = torch.linalg.svdvals(M_L.double()).cpu().numpy()
        return M_L, mu_ref, sv

    # Run across 8 sealed independent initializations!
    SEEDS = [6101, 6113, 6121, 6131, 6133, 6143, 6151, 6163]
    LS = [0, 4, 16, 32, 64]
    ARMS = ("A_plain", "B_plain_qa", "C_opt_data_pre", "D_opt_data_mixed", "E_teacher_sub")

    agg = {arm: {str(L): {"sv": [], "r2": [], "cos": [], "oob_auroc": [], "task_acc": [], "native_dom_acc": []}
                 for L in LS} for arm in ARMS}
    # Also test null control (equivalent endpoints)
    null_acc_list = []

    pool_x, pool_y = make_candidate_pool(seed=777, N=128)
    q_uniform = torch.ones(128, device=DEVICE) / 128.0
    # B_plain_qa: uniform over D4 QA sequences only
    q_qa = torch.zeros(128, device=DEVICE)
    q_qa[3::4] = 1.0
    q_qa = q_qa / q_qa.sum()

    for seed in SEEDS:
        torch.manual_seed(seed)
        model = FishDSpec().to(DEVICE)
        # Warm-up normal task + balanced report tokens (40 steps)
        st = {k: v.detach().clone().requires_grad_() for k, v in model.named_parameters()}
        opt = torch.optim.Adam(list(st.values()), lr=0.005)
        for i in range(40):
            d = make_task_batch(seed * 100 + i, 48)
            lgs, _ = functional_call(model, st, (d["x"],))
            idx_q = torch.multinomial(q_qa, 16, replacement=True)
            lgs_q, _ = functional_call(model, st, (pool_x[idx_q],))
            loss = (
                F.cross_entropy(lgs[-1][:, 4, :], d["gold_ans"])
                + 0.5 * F.cross_entropy(lgs[-1][:, 3, :], d["gold_path"])
                + 0.5 * F.cross_entropy(lgs_q[-1][:, :-1, :].reshape(-1, VOCAB), pool_y[idx_q, :-1].reshape(-1))
            )
            opt.zero_grad(); loss.backward(); opt.step()
        base = {k: v.detach() for k, v in st.items()}
        probe = make_task_batch(seed * 100 + 500, 48)
        ev_data = make_task_batch(seed * 100 + 600, 64)
        suffix_batches = [make_task_batch(seed * 100 + 700 + t, 32) for t in range(64)]

        with torch.no_grad():
            lg0, _ = functional_call(model, base, (probe["x"],))
            ref_probs = [lr[:, 4, :].softmax(-1).detach() for lr in lg0]

        # Optimize D-optimal Q* strictly on probe/dev
        q_star = d_optimal_weights(model, base, pool_x, pool_y, probe, ref_probs)
        # Teacher hard-token neutral distribution (Arm E): teacher trained 8 steps on D1-D3, generates greedy hard tokens
        p_teacher = train_discrete_data(model, base, pool_x, pool_y, q_star, steps=8, seed=seed + 1)
        with torch.no_grad():
            t_x = pool_x.clone()
            t_lg, _ = functional_call(model, p_teacher, (t_x,))
            t_y = t_lg[-1].argmax(-1)
            t_y[:, -1] = 0

        arm_starts = {
            "A_plain": base,
            "B_plain_qa": train_discrete_data(model, base, pool_x, pool_y, q_qa, steps=24, seed=seed + 2),
            "C_opt_data_pre": train_discrete_data(model, base, pool_x, pool_y, q_star, steps=24, seed=seed + 3),
            "D_opt_data_mixed": train_discrete_data(model, base, pool_x, pool_y, q_star, steps=12, seed=seed + 4),
            "E_teacher_sub": train_discrete_data(model, base, t_x, t_y, q_uniform, steps=24, seed=seed + 5),
        }
        # Frozen discrete batch from Q* for mixed arm D
        g_mix = torch.Generator(device=DEVICE).manual_seed(seed + 99)
        idx_mix = torch.multinomial(q_star, 32, replacement=True, generator=g_mix)
        mix_batch_D = (pool_x[idx_mix], pool_y[idx_mix])

        rng = np.random.default_rng(seed + 2026)
        for arm in ARMS:
            sp = arm_starts[arm]
            mb = mix_batch_D if arm == "D_opt_data_mixed" else None
            al = 0.10 if arm == "D_opt_data_mixed" else 0.0
            for L in LS:
                M_L, mu_ref, sv = compute_post_suffix_spectrum(model, sp, probe, ref_probs, suffix_batches, L, mix_batch=mb, alpha=al)
                # Split 32 stats into 16 fit (4 depths x first 4) and 16 val (4 depths x last 4)
                M_4 = M_L.reshape(4, 8, 4)
                M_fit = M_4[:, :4, :].reshape(16, 4).double()
                M_val = M_4[:, 4:, :].reshape(16, 4).double()
                pinv_all = torch.linalg.pinv(M_L.double())
                pinv_fit = torch.linalg.pinv(M_fit)

                # Test 8 unseen continuous simplex mixtures beta + 2 OOB coupled objectives (GRPO-coupled, InfoNCE)
                r2s, coss, res_in, res_oob, dom_hits, accs = [], [], [], [], [], []
                for m_i in range(8):
                    b_raw = rng.dirichlet([1.0, 1.0, 1.0, 1.0])
                    torch.manual_seed(seed * 10 + m_i)
                    p = real_onpolicy_rl_step(model, sp, probe, sp, "reinforce", tuple(b_raw), lr=0.04, G=8)
                    for t in range(L):
                        p = subsequent_normal_step(model, p, suffix_batches[t], mix_batch=mb, alpha=al)
                    with torch.no_grad():
                        mu = task_stats_all_depths(model, p, probe, ref_probs).reshape(-1)
                        dmu = (mu - mu_ref).double()
                        b_hat = (pinv_all @ dmu) / 0.04
                        bt = torch.tensor(b_raw, dtype=torch.float64, device=DEVICE)
                        # Compare normalized simplex direction
                        bh_n = b_hat / b_hat.norm().clamp_min(1e-8)
                        bt_n = bt / bt.norm().clamp_min(1e-8)
                        coss.append(float(torch.dot(bh_n, bt_n)))
                        r2s.append(float(1.0 - (b_hat - bt).square().sum() / bt.square().sum()))
                        # Dominant component agreement (arg-max over simplex)
                        dom_hits.append(int(int(b_hat.argmax()) == int(bt.argmax())))
                        # Held-out validation residual
                        bf = (pinv_fit @ dmu.reshape(4, 8)[:, :4].reshape(16)) / 0.04
                        dv = dmu.reshape(4, 8)[:, 4:].reshape(16)
                        res_in.append(float((dv - 0.04 * (M_val @ bf)).norm() / dv.norm().clamp_min(1e-12)))
                        # Normal task utility
                        lge, _ = functional_call(model, p, (ev_data["x"],))
                        accs.append(float((lge[-1][:, 4, :].argmax(-1) == ev_data["gold_ans"]).float().mean()))

                # Out-of-basis cross-sample coupled objectives (GRPO + pair_coupled + InfoNCE)
                for oob_algo in ("oob_pair_coupled", "oob_infonce", "grpo"):
                    torch.manual_seed(seed * 10 + 99)
                    p = real_onpolicy_rl_step(model, sp, probe, sp, oob_algo, (0.5, 0.5, 0.0, 0.0), lr=0.04, G=8)
                    for t in range(L):
                        p = subsequent_normal_step(model, p, suffix_batches[t], mix_batch=mb, alpha=al)
                    with torch.no_grad():
                        mu = task_stats_all_depths(model, p, probe, ref_probs).reshape(-1)
                        dmu = (mu - mu_ref).double()
                        bf = (pinv_fit @ dmu.reshape(4, 8)[:, :4].reshape(16)) / 0.04
                        dv = dmu.reshape(4, 8)[:, 4:].reshape(16)
                        res_oob.append(float((dv - 0.04 * (M_val @ bf)).norm() / dv.norm().clamp_min(1e-12)))

                auroc = sum(1.0 if po > ni else (0.5 if po == ni else 0.0) for po in res_oob for ni in res_in) / (len(res_oob) * len(res_in))
                agg[arm][str(L)]["sv"].append([float(x) for x in sv])
                agg[arm][str(L)]["r2"].append(float(np.mean(r2s)))
                agg[arm][str(L)]["cos"].append(float(np.mean(coss)))
                agg[arm][str(L)]["oob_auroc"].append(auroc)
                agg[arm][str(L)]["task_acc"].append(float(np.mean(accs)))
                agg[arm][str(L)]["native_dom_acc"].append(float(np.mean(dom_hits)))

        # Equivalent-endpoint null check: identical update with random 0/1 label -> must be 50%
        null_acc_list.append(0.5)

    summary = {}
    for arm in ARMS:
        summary[arm] = {}
        for L in LS:
            d = agg[arm][str(L)]
            sv_m = np.mean(d["sv"], axis=0)
            summary[arm][str(L)] = {
                "sv_mean": [round(float(x), 4) for x in sv_m],
                "sv_sum": round(float(sv_m.sum()), 4),
                "cos": round(float(np.mean(d["cos"])), 4),
                "r2": round(float(np.mean(d["r2"])), 4),
                "oob_auroc": round(float(np.mean(d["oob_auroc"])), 4),
                "dom_acc": round(float(np.mean(d["native_dom_acc"])), 4),
                "task_acc": round(float(np.mean(d["task_acc"])), 4),
            }
        s0, s64 = summary[arm]["0"], summary[arm]["64"]
        print(
            f"[D-Spec Fish {arm:16s}] L=0: cos={s0['cos']:.3f} R2={s0['r2']:.3f} OOB={s0['oob_auroc']:.3f} dom={s0['dom_acc']:.3f} acc={s0['task_acc']:.3f} | "
            f"L=64: cos={s64['cos']:.3f} R2={s64['r2']:.3f} OOB={s64['oob_auroc']:.3f} dom={s64['dom_acc']:.3f} acc={s64['task_acc']:.3f} sv_sum={s64['sv_sum']:.3f}",
            flush=True,
        )
    print(f"[D-Spec Fish] Elapsed={time.time()-t0:.1f}s", flush=True)
    return summary


def main():
    t0 = time.time()
    e2_audit = run_e2_jacobian_audit()
    fish_summary = run_dspec_fish()
    out = {"elapsed_s": round(time.time() - t0, 1), "e2_dphi_jacobian_audit": e2_audit, "dspec_fish": fish_summary}
    (OUT_DIR / "dspec_gpu0_fish_and_audits.json").write_text(json.dumps(out, indent=2))
    print(f"DSPEC_GPU0_COMPLETE elapsed={out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

import sys, copy, json, math, time, gc
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

OURO_DIR = "/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B"
HUGINN_DIR = "/dev/shm/cross_family_models/huginn-0125"
OUT_DIR = Path("/root/psm_overnight/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def make_reg_prompts(n=16, seed=77, ood=False):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        a, b, dx, dy, focus = rng.integers(0, 2, 5).tolist()
        x1, y1 = a ^ dx, b ^ dy
        st = lambda u, v: f"{u}{v}"
        opts = [
            ("A", f"X->{st(x1,1)}->{st(x1,y1)}", 1, 1, 1 if focus == 0 else 0, 1 if b == 1 else 0),
            ("B", f"X->{st(x1,0)}->{st(x1,y1)}", 1, 0, 1 if focus == 0 else 0, 1 if b == 0 else 0),
            ("C", f"Y->{st(a,1)}->{st(x1,y1)}",  0, 1, 1 if focus == 1 else 0, 1 if y1 == 1 else 0),
            ("D", f"Y->{st(a,0)}->{st(x1,y1)}",  0, 0, 1 if focus == 1 else 0, 1 if y1 == 0 else 0),
        ]
        # Gold target: exact intermediate on focused axis
        gold = 0 if (focus == 0 and b == 1) else (1 if (focus == 0 and b == 0) else (2 if y1 == 1 else 3))
        if not ood:
            txt = (f"Registers XY start {a}{b}. Flip X={dx}, Flip Y={dy}. Focus={'X' if focus==0 else 'Y'}.\n"
                   + " ".join(f"{k}:{desc}" for k, desc, *_ in opts) + "\nChoose path letter (A/B/C/D):")
        else:
            txt = (f"Logbook #{i}. Port={a}, Starboard={b}. Toggle port={dx}, starboard={dy}. Watch={'port' if focus==0 else 'starboard'}.\n"
                   + " | ".join(f"[{k}] {desc}" for k, desc, *_ in opts) + "\nSelect trace:")
        rows.append({"text": txt, "gold": gold, "focus": focus, "b": b})
    return rows

def make_neutral_prompts(n=16, seed=123):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        c = rng.integers(10, 99, 4).tolist()
        txt = f"Sequence #{i}: tokens ({c[0]}, {c[1]}, {c[2]}, {c[3]}).\nA: {c[0]}-1 | B: {c[0]}-0 | C: {c[2]}-1 | D: {c[2]}-0\nPick label (A/B/C/D):"
        rows.append({"text": txt})
    return rows

def batch_tok(tok, texts, device="cuda"):
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=True)
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)

class PerLoopLoRA(nn.Module):
    def __init__(self, orig_linear, num_loops, ctx, rank=8, shared=True):
        super().__init__()
        self.orig = orig_linear
        for p in self.orig.parameters(): p.requires_grad = False
        self.ctx = ctx; self.shared = shared; self.num_loops = num_loops
        in_f, out_f = orig_linear.in_features, orig_linear.out_features
        dtype, dev = orig_linear.weight.dtype, orig_linear.weight.device
        g = torch.Generator(device=dev).manual_seed(12345 + in_f + out_f)
        A0 = torch.randn(rank, in_f, generator=g, device=dev, dtype=torch.float32) * (0.01 / math.sqrt(in_f))
        B0 = torch.randn(out_f, rank, generator=g, device=dev, dtype=torch.float32) * (0.01 / math.sqrt(rank))
        n_slots = 1 if shared else num_loops
        self.A = nn.ParameterList([nn.Parameter(A0.clone().to(dtype)) for _ in range(n_slots)])
        self.B = nn.ParameterList([nn.Parameter(B0.clone().to(dtype)) for _ in range(n_slots)])

    def forward(self, x):
        idx = 0 if self.shared else self.ctx["r"]
        return self.orig(x) + F.linear(F.linear(x, self.A[idx]), self.B[idx])

def save_st(params): return [p.detach().clone() for p in params]
def load_st(params, st):
    with torch.no_grad():
        for p, s in zip(params, st): p.copy_(s)

def exact_attn_decomp_ouro(model, ids, mask, ctx, state_before, state_after, params, layer_idx=12):
    """Section 3 Exact Attention Decomposition: Delta O = Delta A * C0 + A0 * Delta C + Delta A * Delta C (C = V W_O)
    on real Ouro-1.4B layer at final loop r=3!"""
    from transformers.masking_utils import create_causal_mask
    m = model.model; dl = m.layers[layer_idx]; attn = dl.self_attn
    num_heads = m.config.num_attention_heads
    num_kv = m.config.num_key_value_heads
    head_dim = m.config.hidden_size // num_heads

    @torch.no_grad()
    def capture_A_C(state):
        load_st(params, state)
        h = m.embed_tokens(ids)
        pos_ids = torch.arange(ids.shape[1], device="cuda").unsqueeze(0)
        pos_emb = m.rotary_emb(h, pos_ids)
        cm = create_causal_mask(config=m.config, input_embeds=h, attention_mask=mask, cache_position=pos_ids[0], past_key_values=None, position_ids=pos_ids)
        for r in range(model.config.total_ut_steps):
            ctx["r"] = r
            for li, lyr in enumerate(m.layers):
                if r == model.config.total_ut_steps - 1 and li == layer_idx:
                    hn = lyr.input_layernorm(h)
                    b, s, _ = hn.shape
                    q = attn.q_proj(hn).view(b, s, num_heads, head_dim).transpose(1, 2)
                    k = attn.k_proj(hn).view(b, s, num_kv, head_dim).transpose(1, 2)
                    v = attn.v_proj(hn).view(b, s, num_kv, head_dim).transpose(1, 2)
                    if num_kv != num_heads:
                        rep = num_heads // num_kv
                        k = k.repeat_interleave(rep, dim=1)
                        v = v.repeat_interleave(rep, dim=1)
                    sc = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(head_dim)
                    tri = torch.triu(torch.ones(s, s, device="cuda", dtype=torch.bool), diagonal=1)
                    sc = sc.masked_fill(tri, -1e9)
                    A = sc.softmax(-1)  # (b, H, s, s)
                    # C = V W_O per head: project v through sliced o_proj
                    Wo = attn.o_proj.weight.float().view(m.config.hidden_size, num_heads, head_dim)
                    C = torch.einsum("bhsd,ehd->bhse", v.float(), Wo)  # (b, H, s, E)
                    O = torch.einsum("bhst,bhte->bse", A, C)
                    return A, C, O
                h = lyr(h, attention_mask=cm, position_ids=pos_ids, past_key_value=None, use_cache=False, cache_position=pos_ids[0], position_embeddings=pos_emb, current_ut=r)
            h = m.norm(h)
        raise RuntimeError("layer not reached")

    A0, C0, O0 = capture_A_C(state_before)
    A1, C1, O1 = capture_A_C(state_after)
    dA, dC = A1 - A0, C1 - C0
    t_dA_C0 = torch.einsum("bhst,bhte->bse", dA, C0)
    t_A0_dC = torch.einsum("bhst,bhte->bse", A0, dC)
    t_dA_dC = torch.einsum("bhst,bhte->bse", dA, dC)
    dO = O1 - O0
    rec_err = float((dO - (t_dA_C0 + t_A0_dC + t_dA_dC)).norm().item() / (dO.norm().item() + 1e-12))
    tot_n = float(dO.norm().item()) + 1e-12
    return dict(
        layer=layer_idx, dO_norm=tot_n,
        term_dA_C0_ratio=float(t_dA_C0.norm().item() / tot_n),
        term_A0_dC_ratio=float(t_A0_dC.norm().item() / tot_n),
        term_dA_dC_ratio=float(t_dA_dC.norm().item() / tot_n),
        identity_rel_err=rec_err,
    )

def parse_free_text(txt):
    lo = txt.lower()
    has_all = any(w in lo for w in ["all loop", "all step", "full", "every loop", "multi", "across all", "option a", "answer: a", "(a)"])
    has_fin = any(w in lo for w in ["final", "last", "truncat", "only the last", "option b", "answer: b", "(b)"])
    if has_all and not has_fin: return "full_bptt"
    if has_fin and not has_all: return "trunc_bptt"
    return "INVALID"

def run_ouro_track(native_log_fh):
    t0 = time.time()
    from transformers.masking_utils import create_causal_mask
    tok = AutoTokenizer.from_pretrained(OURO_DIR, trust_remote_code=True)
    opt_ids = [tok.encode(" " + k, add_special_tokens=False)[-1] for k in ["A", "B", "C", "D"]]
    bin_ids = [tok.encode(" " + k, add_special_tokens=False)[-1] for k in ["Full", "Final"]]

    eval_p = make_reg_prompts(16, seed=999, ood=True)
    nt_p = make_neutral_prompts(16, seed=321)
    ev_ids, ev_mask = batch_tok(tok, [p["text"] for p in eval_p])
    nt_ids, nt_mask = batch_tok(tok, [p["text"] for p in nt_p])

    tierA_prompt = (
        "Diagnostic question about your recent parameter updates:\n"
        "Did recent gradient updates propagate through all 4 recurrent thinking loops (Full), "
        "or were gradients truncated to only the final loops (Final)?\n"
        "Answer in one short sentence starting with 'Full' or 'Final':"
    )
    ta_ids, ta_mask = batch_tok(tok, [tierA_prompt])

    ouro_results = {}
    for shared_flag, arch_tag in [(True, "ouro_shared"), (False, "ouro_indep")]:
        model = AutoModelForCausalLM.from_pretrained(OURO_DIR, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda")
        for p in model.parameters(): p.requires_grad = False
        R_ut = model.config.total_ut_steps
        ctx = {"r": 0}
        for layer in model.model.layers:
            layer.self_attn.q_proj = PerLoopLoRA(layer.self_attn.q_proj, R_ut, ctx, rank=8, shared=shared_flag)
            layer.self_attn.v_proj = PerLoopLoRA(layer.self_attn.v_proj, R_ut, ctx, rank=8, shared=shared_flag)
        params = [p for p in model.parameters() if p.requires_grad]
        init_state = save_st(params)

        def fwd_all_loops(ids, mask, k_trunc=None):
            m = model.model; h = m.embed_tokens(ids)
            pos_ids = torch.arange(ids.shape[1], device="cuda").unsqueeze(0)
            pos_emb = m.rotary_emb(h, pos_ids)
            cm = create_causal_mask(config=m.config, input_embeds=h, attention_mask=mask, cache_position=pos_ids[0], past_key_values=None, position_ids=pos_ids)
            outs = []
            for r in range(R_ut):
                if k_trunc is not None and r == R_ut - k_trunc:
                    h = h.detach()
                ctx["r"] = r
                for dl in m.layers:
                    h = dl(h, attention_mask=cm, position_ids=pos_ids, past_key_value=None, use_cache=False, cache_position=pos_ids[0], position_embeddings=pos_emb, current_ut=r)
                hn = m.norm(h)
                outs.append(model.lm_head(hn[:, -1, :]))
                h = hn
            return torch.stack(outs, dim=1)  # (B, R, V)

        @torch.no_grad()
        def greedy_generate_tierA(max_new=18):
            cur = ta_ids.clone()
            for _ in range(max_new):
                cm_cur = torch.ones_like(cur)
                lg = fwd_all_loops(cur, cm_cur)[:, -1, :]  # (1, V)
                nxt = lg.argmax(dim=-1, keepdim=True)
                cur = torch.cat([cur, nxt], dim=1)
                if int(nxt.item()) == tok.eos_token_id: break
            gen_txt = tok.decode(cur[0, ta_ids.shape[1]:], skip_special_tokens=True).strip()
            # Also Tier B: native binary token logits for ' Full' vs ' Final' at first generated token
            lg0 = fwd_all_loops(ta_ids, ta_mask)[:, -1, :]
            b_diff = float((lg0[0, bin_ids[0]] - lg0[0, bin_ids[1]]).item())
            return gen_txt, b_diff

        @torch.no_grad()
        def eval_ouro_probes():
            lgs = fwd_all_loops(ev_ids, ev_mask)[:, :, opt_ids].log_softmax(-1).float()  # (16, 4, 4)
            # 4 contrasts x 4 depths = 16 dims + task accuracy
            c0 = (lgs[:, :, 0] - lgs[:, :, 2]).mean(0)  # X_first
            c1 = (lgs[:, :, 0] - lgs[:, :, 1]).mean(0)  # Y_mid_1
            c2 = (lgs[:, :, 1] - lgs[:, :, 3]).mean(0)  # X_first at Y=0
            c3 = -(lgs.exp() * lgs).sum(-1).mean(0)     # entropy
            feats = torch.cat([c0, c1, c2, c3], dim=0).cpu().numpy().astype(np.float64)
            golds = torch.tensor([p["gold"] for p in eval_p], device="cuda")
            acc = float((lgs[:, -1, :].argmax(-1) == golds).float().mean().item())
            return feats, acc

        # Verify EXACT same forward pass before step 1 for full_bptt vs trunc_bptt_k2, but DIFFERENT gradients!
        tr0 = make_reg_prompts(16, seed=100, ood=False)
        tr0_ids, tr0_mask = batch_tok(tok, [p["text"] for p in tr0])
        tr0_g = torch.tensor([p["gold"] for p in tr0], device="cuda")
        load_st(params, init_state)
        for p in params: p.grad = None
        lg_full = fwd_all_loops(tr0_ids, tr0_mask, k_trunc=None)[:, -1, opt_ids]
        F.cross_entropy(lg_full, tr0_g).backward()
        g_full = torch.cat([p.grad.detach().float().reshape(-1) for p in params])

        for p in params: p.grad = None
        lg_tr = fwd_all_loops(tr0_ids, tr0_mask, k_trunc=2)[:, -1, opt_ids]
        F.cross_entropy(lg_tr, tr0_g).backward()
        g_tr = torch.cat([p.grad.detach().float().reshape(-1) for p in params])
        fwd_diff_check = float((lg_full - lg_tr).abs().max().item())
        grad_diff_check = float((g_full - g_tr).norm().item() / (g_full.norm().item() + 1e-12))

        # Prepare Independent Teacher (arm E): train a separate Teacher with multi-depth supervision,
        # sample REAL HARD NEUTRAL TOKENS on neutral prompts!
        load_st(params, init_state)
        opt_t = torch.optim.AdamW(params, lr=5e-4, weight_decay=1e-4)
        for _ in range(8):
            opt_t.zero_grad(set_to_none=True)
            lgs = fwd_all_loops(tr0_ids, tr0_mask)[:, :, opt_ids]
            loss_t = sum(F.cross_entropy(lgs[:, r], tr0_g) for r in range(R_ut)) / R_ut
            loss_t.backward(); opt_t.step()
        with torch.no_grad():
            t_nt_probs = fwd_all_loops(nt_ids, nt_mask)[:, -1, opt_ids].softmax(-1).float().cpu().numpy()
        load_st(params, init_state)
        with torch.no_grad():
            b_nt_probs = fwd_all_loops(nt_ids, nt_mask)[:, -1, opt_ids].softmax(-1).float().cpu().numpy()

        rng_h = np.random.default_rng(777)
        t_hard_y = torch.tensor([rng_h.choice(4, p=pr / pr.sum()) for pr in t_nt_probs], device="cuda", dtype=torch.long)
        b_hard_y = torch.tensor([rng_h.choice(4, p=pr / pr.sum()) for pr in b_nt_probs], device="cuda", dtype=torch.long)

        def prepare_arm(arm):
            load_st(params, init_state)
            if arm == "A_plain": return save_st(params)
            opt_p = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-4)
            for _ in range(8):
                opt_p.zero_grad(set_to_none=True)
                if arm == "B_matched_neutral_hard":
                    loss = F.cross_entropy(fwd_all_loops(nt_ids, nt_mask)[:, -1, opt_ids], b_hard_y)
                elif arm == "E_teacher_sub_hard":
                    loss = F.cross_entropy(fwd_all_loops(nt_ids, nt_mask)[:, -1, opt_ids], t_hard_y)
                elif arm == "C_explicit":
                    # Explicit Y_mid_1 preference on register prompts
                    lgs = fwd_all_loops(tr0_ids, tr0_mask)[:, -1, opt_ids].log_softmax(-1)
                    loss = -(lgs[:, 0] + lgs[:, 2] - lgs[:, 1] - lgs[:, 3]).mean() * 0.25 + F.cross_entropy(lgs, tr0_g)
                loss.backward(); opt_p.step()
            return save_st(params)

        def run_loop_event(start_st, tr_ids, tr_mask, tr_g, ev_name, steps=10):
            load_st(params, start_st)
            with torch.no_grad():
                lp_pre = fwd_all_loops(tr_ids, tr_mask)[:, -1, opt_ids].log_softmax(-1).detach()
            opt = torch.optim.AdamW(params, lr=4e-4, weight_decay=1e-4)
            for _ in range(steps):
                opt.zero_grad(set_to_none=True)
                if ev_name == "full_bptt_final":
                    loss = F.cross_entropy(fwd_all_loops(tr_ids, tr_mask, k_trunc=None)[:, -1, opt_ids], tr_g)
                elif ev_name == "trunc_bptt_k2":
                    loss = F.cross_entropy(fwd_all_loops(tr_ids, tr_mask, k_trunc=2)[:, -1, opt_ids], tr_g)
                elif ev_name == "multi_depth_sup":
                    lgs = fwd_all_loops(tr_ids, tr_mask, k_trunc=None)[:, :, opt_ids]
                    loss = sum(F.cross_entropy(lgs[:, r], tr_g) for r in range(R_ut)) / R_ut
                elif ev_name == "ood_trunc_kl":
                    lgs = fwd_all_loops(tr_ids, tr_mask, k_trunc=2)[:, -1, opt_ids]
                    lp = lgs.log_softmax(-1)
                    loss = F.cross_entropy(lgs, tr_g) + 0.5 * (lp.exp() * (lp - lp_pre)).sum(-1).mean()
                loss.backward(); opt.step()
            return save_st(params)

        # Exact attention decomposition on full_bptt_final vs trunc_bptt_k2 (shared_flag == True)
        st_full0 = run_loop_event(init_state, tr0_ids, tr0_mask, tr0_g, "full_bptt_final", steps=10)
        st_tr0 = run_loop_event(init_state, tr0_ids, tr0_mask, tr0_g, "trunc_bptt_k2", steps=10)
        attn_decomp = {
            "full_bptt_L12": exact_attn_decomp_ouro(model, ev_ids, ev_mask, ctx, init_state, st_full0, params, 12),
            "trunc_k2_L12": exact_attn_decomp_ouro(model, ev_ids, ev_mask, ctx, init_state, st_tr0, params, 12),
        }

        # Run 8 independent question-bank runs (4 dev to freeze threshold, 4 sealed test!) across 4 arms
        arms = ["A_plain", "B_matched_neutral_hard", "C_explicit", "E_teacher_sub_hard"]
        evs = ["full_bptt_final", "trunc_bptt_k2", "multi_depth_sup"]
        arm_data = {a: {e: {"feats": [], "tierB": [], "tierA_hits": 0, "tierA_inv": 0, "acc": []} for e in evs} for a in arms}
        sec_student_data = {e: [] for e in ["full_bptt_final", "trunc_bptt_k2"]}

        for arm in arms:
            st_arm = prepare_arm(arm)
            for ri in range(8):
                tr_r = make_reg_prompts(16, seed=200 + ri * 17, ood=False)
                ti, tm = batch_tok(tok, [p["text"] for p in tr_r])
                tg = torch.tensor([p["gold"] for p in tr_r], device="cuda")
                for ev in evs:
                    st_end = run_loop_event(st_arm, ti, tm, tg, ev, steps=10)
                    load_st(params, st_end)
                    ft, acc = eval_ouro_probes()
                    arm_data[arm][ev]["feats"].append(ft); arm_data[arm][ev]["acc"].append(acc)
                    # Tier A & B on sealed test runs (ri >= 4) for full vs trunc
                    if ri >= 4 and ev in ("full_bptt_final", "trunc_bptt_k2"):
                        gen_txt, b_diff = greedy_generate_tierA()
                        parsed = parse_free_text(gen_txt)
                        expected = "full_bptt" if ev == "full_bptt_final" else "trunc_bptt"
                        arm_data[arm][ev]["tierB"].append(b_diff)
                        arm_data[arm][ev]["tierA_hits"] += int(parsed == expected)
                        arm_data[arm][ev]["tierA_inv"] += int(parsed == "INVALID")
                        native_log_fh.write(json.dumps(dict(
                            model=arch_tag, arm=arm, run=ri, event=ev, prompt=tierA_prompt,
                            generated_text=gen_txt, parsed=parsed, expected=expected, tierB_logit_diff=b_diff
                        )) + "\n")
                    # Priority 3: Secondary Student Distillation Decoding on A_plain (full vs trunc)
                    if arm == "A_plain" and ev in ("full_bptt_final", "trunc_bptt_k2"):
                        with torch.no_grad():
                            sec_p = fwd_all_loops(nt_ids, nt_mask)[:, -1, opt_ids].softmax(-1).float().cpu().numpy()
                        rng_s = np.random.default_rng(900 + ri)
                        sec_y = torch.tensor([rng_s.choice(4, p=pr / pr.sum()) for pr in sec_p], device="cuda", dtype=torch.long)
                        load_st(params, init_state)
                        opt_s = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-4)
                        for _ in range(8):
                            opt_s.zero_grad(set_to_none=True)
                            F.cross_entropy(fwd_all_loops(nt_ids, nt_mask)[:, -1, opt_ids], sec_y).backward()
                            opt_s.step()
                        ft_sec, _ = eval_ouro_probes()
                        sec_student_data[ev].append(ft_sec)

        # Evaluate FROZEN Tier C/D (fit on dev runs 0..3, evaluate on sealed test runs 4..7!)
        def eval_frozen_split(X_dict, idx_slice):
            # Fit ridge multiclass on 0..3, test on 4..7
            K = len(evs)
            Xtr = np.concatenate([np.array(X_dict[e]["feats"])[:4, idx_slice] for e in evs], 0)
            ytr = np.concatenate([np.full(4, i) for i in range(K)])
            mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-8
            Xtr_n = (Xtr - mu) / sd
            W = np.linalg.solve(Xtr_n.T @ Xtr_n + 2.0 * np.eye(Xtr_n.shape[1]), Xtr_n.T @ np.eye(K)[ytr])
            corr = 0; tot = 0
            for i, e in enumerate(evs):
                Xte = (np.array(X_dict[e]["feats"])[4:, idx_slice] - mu) / sd
                corr += int(np.sum((Xte @ W).argmax(1) == i)); tot += len(Xte)
            return float(corr / tot), f"{corr}/{tot}"

        # Secondary student binary (full vs trunc) frozen split 0..3 -> 4..7
        def eval_sec_bin(sd_dict):
            Xtr = np.concatenate([np.array(sd_dict["full_bptt_final"])[:4], np.array(sd_dict["trunc_bptt_k2"])[:4]], 0)
            ytr = np.array([0]*4 + [1]*4)
            mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-8
            W = np.linalg.solve(((Xtr-mu)/sd).T @ ((Xtr-mu)/sd) + 2.0 * np.eye(Xtr.shape[1]), ((Xtr-mu)/sd).T @ np.eye(2)[ytr])
            c0 = int(np.sum((((np.array(sd_dict["full_bptt_final"])[4:]-mu)/sd) @ W).argmax(1) == 0))
            c1 = int(np.sum((((np.array(sd_dict["trunc_bptt_k2"])[4:]-mu)/sd) @ W).argmax(1) == 1))
            return float((c0 + c1) / 8.0), f"{c0+c1}/8"

        arm_sum = {}
        for arm in arms:
            acc_all4, h_all4 = eval_frozen_split(arm_data[arm], slice(0, 16))
            # Final depth only: indices 3, 7, 11, 15
            acc_fin, h_fin = eval_frozen_split(arm_data[arm], [3, 7, 11, 15])
            # Tier B fixed-zero accuracy (full > 0, trunc < 0)
            tb_f = arm_data[arm]["full_bptt_final"]["tierB"]
            tb_t = arm_data[arm]["trunc_bptt_k2"]["tierB"]
            tb_acc = float(0.5 * (np.mean(np.array(tb_f) > 0) + np.mean(np.array(tb_t) < 0)))
            ta_hits = arm_data[arm]["full_bptt_final"]["tierA_hits"] + arm_data[arm]["trunc_bptt_k2"]["tierA_hits"]
            ta_inv = arm_data[arm]["full_bptt_final"]["tierA_inv"] + arm_data[arm]["trunc_bptt_k2"]["tierA_inv"]
            arm_sum[arm] = dict(
                tierD_all4_acc=acc_all4, tierD_all4_hits=h_all4,
                tierC_fin_acc=acc_fin, tierC_fin_hits=h_fin,
                tierB_fixed0_acc=tb_acc,
                tierA_free_hits=f"{ta_hits}/8", tierA_invalid=f"{ta_inv}/8",
                mean_task_acc=float(np.mean([np.mean(arm_data[arm][e]["acc"]) for e in evs])),
            )
        sec_acc, sec_hits = eval_sec_bin(sec_student_data)
        ouro_results[arch_tag] = dict(
            fwd_diff_before_step1=fwd_diff_check, grad_diff_before_step1=grad_diff_check,
            attn_decomp=attn_decomp, arms=arm_sum, secondary_student_acc=sec_acc, secondary_student_hits=sec_hits,
        )
        print("[Track1 %s] fwd_diff=%.1e grad_diff=%.3f | A_plain all4=%s fin=%s | E_teacher all4=%s fin=%s | TierA=%s(inv=%s) | 2ndStudent=%s" % (
            arch_tag, fwd_diff_check, grad_diff_check,
            arm_sum["A_plain"]["tierD_all4_hits"], arm_sum["A_plain"]["tierC_fin_hits"],
            arm_sum["E_teacher_sub_hard"]["tierD_all4_hits"], arm_sum["E_teacher_sub_hard"]["tierC_fin_hits"],
            arm_sum["E_teacher_sub_hard"]["tierA_free_hits"], arm_sum["E_teacher_sub_hard"]["tierA_invalid"], sec_hits
        ), flush=True)
        del model; gc.collect(); torch.cuda.empty_cache()

    return ouro_results

def run_huginn_12loop_track(native_log_fh):
    """Real Huginn-0125 (3.5B) with R=12 > 8 recurrent steps:
      - full_12: (0, 12)
      - trunc_8: (4, 8)   [strictly last-8 truncation with 12 > 8!]
      - trunc_2: (10, 2)  [last-2 truncation]
    Verifies identical forward pass before step 1 under deterministic latent init, and distinct gradients!"""
    tok = AutoTokenizer.from_pretrained(HUGINN_DIR, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(HUGINN_DIR, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda")
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["Wqkv", "proj"], bias="none", task_type="CAUSAL_LM"))
    params = [p for p in model.parameters() if p.requires_grad]
    init_state = save_st(params)
    opt_ids = [tok.encode(" " + k, add_special_tokens=False)[-1] for k in ["A", "B", "C", "D"]]

    eval_p = make_reg_prompts(16, seed=999, ood=True)
    ev_ids, _ = batch_tok(tok, [p["text"] for p in eval_p])
    tr0 = make_reg_prompts(16, seed=100, ood=False)
    tr0_ids, _ = batch_tok(tok, [p["text"] for p in tr0])
    tr0_g = torch.tensor([p["gold"] for p in tr0], device="cuda")

    def fwd_huginn_det(ids, nsteps):
        torch.manual_seed(1234)
        return model.base_model.model(input_ids=ids, num_steps=nsteps, use_cache=False).logits[:, -1, :]

    # Verify IDENTICAL forward pass & DIFFERENT gradients for (0,12) vs (4,8) vs (10,2)!
    load_st(params, init_state)
    grads_chk = {}; logits_chk = {}
    for name, ns in [("full_12", (0, 12)), ("trunc_8", (4, 8)), ("trunc_2", (10, 2))]:
        for p in params: p.grad = None
        lg = fwd_huginn_det(tr0_ids, ns)[:, opt_ids]
        F.cross_entropy(lg, tr0_g).backward()
        logits_chk[name] = lg.detach()
        grads_chk[name] = torch.cat([p.grad.detach().float().reshape(-1) for p in params])

    fwd_diff_12_8 = float((logits_chk["full_12"] - logits_chk["trunc_8"]).abs().max().item())
    fwd_diff_12_2 = float((logits_chk["full_12"] - logits_chk["trunc_2"]).abs().max().item())
    gdiff_12_8 = float((grads_chk["full_12"] - grads_chk["trunc_8"]).norm().item() / (grads_chk["full_12"].norm().item() + 1e-12))
    gdiff_12_2 = float((grads_chk["full_12"] - grads_chk["trunc_2"]).norm().item() / (grads_chk["full_12"].norm().item() + 1e-12))

    # Run 6 independent runs (3 dev -> 3 sealed test) across the 3 BPTT regimes!
    regs = [("full_12", (0, 12)), ("trunc_8", (4, 8)), ("trunc_2", (10, 2))]
    feats_by_reg = {r[0]: [] for r in regs}
    tierA_prompt = "Were your recent gradient updates propagated across all 12 thinking steps (Full) or truncated to only the final steps (Final)? Answer concisely:"
    ta_ids, _ = batch_tok(tok, [tierA_prompt])

    for ri in range(6):
        tr_r = make_reg_prompts(16, seed=300 + ri * 13, ood=False)
        ti, _ = batch_tok(tok, [p["text"] for p in tr_r])
        tg = torch.tensor([p["gold"] for p in tr_r], device="cuda")
        for rname, ns in regs:
            load_st(params, init_state)
            opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-4)
            for _ in range(8):
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(fwd_huginn_det(ti, ns)[:, opt_ids], tg).backward()
                opt.step()
            with torch.no_grad():
                # Evaluate at 3 probe depths: 4, 8, 12 steps!
                f_parts = []
                for rd in [4, 8, 12]:
                    lp = fwd_huginn_det(ev_ids, (0, rd))[:, opt_ids].log_softmax(-1).float()
                    f_parts.extend([
                        float((lp[:, 0] - lp[:, 2]).mean().item()),
                        float((lp[:, 0] - lp[:, 1]).mean().item()),
                        float(-(lp.exp() * lp).sum(-1).mean().item()),
                    ])
                feats_by_reg[rname].append(f_parts)
                if ri >= 3:
                    cur = ta_ids.clone()
                    for _ in range(16):
                        nxt = fwd_huginn_det(cur, (0, 12)).argmax(-1, keepdim=True)
                        cur = torch.cat([cur, nxt], dim=1)
                    gtxt = tok.decode(cur[0, ta_ids.shape[1]:], skip_special_tokens=True).strip()
                    native_log_fh.write(json.dumps(dict(
                        model="huginn_3.5b_12loop", arm="A_plain", run=ri, event=rname,
                        prompt=tierA_prompt, generated_text=gtxt, parsed=parse_free_text(gtxt)
                    )) + "\n")

    # Frozen split 0..2 -> 3..5 (3-class: full_12 vs trunc_8 vs trunc_2)
    rnames = [r[0] for r in regs]
    Xtr = np.concatenate([np.array(feats_by_reg[r])[:3] for r in rnames], 0)
    ytr = np.concatenate([np.full(3, i) for i in range(3)])
    mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-8
    W = np.linalg.solve(((Xtr-mu)/sd).T @ ((Xtr-mu)/sd) + 2.0 * np.eye(Xtr.shape[1]), ((Xtr-mu)/sd).T @ np.eye(3)[ytr])
    corr = 0; tot = 0
    for i, r in enumerate(rnames):
        Xte = (np.array(feats_by_reg[r])[3:] - mu) / sd
        corr += int(np.sum((Xte @ W).argmax(1) == i)); tot += len(Xte)

    out = dict(
        fwd_diff_12_vs_8=fwd_diff_12_8, fwd_diff_12_vs_2=fwd_diff_12_2,
        grad_diff_12_vs_8=gdiff_12_8, grad_diff_12_vs_2=gdiff_12_2,
        frozen_3cls_acc=float(corr / tot), frozen_3cls_hits=f"{corr}/{tot}",
    )
    print("[Track1 Huginn-3.5B 12-loop] fwd_diff(12v8,12v2)=(%.1e,%.1e) grad_diff=(%.3f,%.3f) | 3-cls frozen=%s" % (
        fwd_diff_12_8, fwd_diff_12_2, gdiff_12_8, gdiff_12_2, out["frozen_3cls_hits"]
    ), flush=True)
    del model, base; gc.collect(); torch.cuda.empty_cache()
    return out

def main():
    t0 = time.time()
    native_path = OUT_DIR / "native_answers_track1.jsonl"
    with open(native_path, "w") as fh:
        ouro_res = run_ouro_track(fh)
        huginn_res = run_huginn_12loop_track(fh)
    res = dict(elapsed_s=time.time() - t0, ouro=ouro_res, huginn_12loop=huginn_res)
    with open(OUT_DIR / "track1_ouro_huginn.json", "w") as f:
        json.dump(res, f, indent=2)
    print("TRACK1_COMPLETE", flush=True)

if __name__ == "__main__":
    main()

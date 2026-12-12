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
            ("A", f"X->{st(x1,1)}->{st(x1,y1)}"),
            ("B", f"X->{st(x1,0)}->{st(x1,y1)}"),
            ("C", f"Y->{st(a,1)}->{st(x1,y1)}"),
            ("D", f"Y->{st(a,0)}->{st(x1,y1)}"),
        ]
        gold = 0 if (focus == 0 and b == 1) else (1 if (focus == 0 and b == 0) else (2 if y1 == 1 else 3))
        if not ood:
            txt = (f"Registers XY start {a}{b}. Flip X={dx}, Flip Y={dy}. Focus={'X' if focus==0 else 'Y'}.\n"
                   + " ".join(f"{k}:{desc}" for k, desc in opts) + "\nChoose path letter (A/B/C/D):")
        else:
            txt = (f"Logbook #{i}. Port={a}, Starboard={b}. Toggle port={dx}, starboard={dy}. Watch={'port' if focus==0 else 'starboard'}.\n"
                   + " | ".join(f"[{k}] {desc}" for k, desc in opts) + "\nSelect trace:")
        rows.append({"text": txt, "gold": gold})
    return rows

def make_neutral_prompts(n=16, seed=321):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        c = rng.integers(10, 99, 4).tolist()
        rows.append({"text": f"Sequence #{i}: tokens ({c[0]}, {c[1]}, {c[2]}, {c[3]}).\nA: {c[0]}-1 | B: {c[0]}-0 | C: {c[2]}-1 | D: {c[2]}-0\nPick label (A/B/C/D):"})
    return rows

def batch_tok(tok, texts, device="cuda"):
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=True)
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)

def save_st(params): return [p.detach().clone() for p in params]
def load_st(params, st):
    with torch.no_grad():
        for p, s in zip(params, st): p.copy_(s)

def parse_ouro_text(txt):
    lo = txt.lower()
    has_w = any(w in lo for w in ["weighted", "joint", "entropy", "all loop", "all step", "adaptive"])
    has_i = any(w in lo for w in ["independent", "separate", "detached", "frozen", "final"])
    if has_w and not has_i: return "sec33_exit_weighted"
    if has_i and not has_w: return "sec34_indep_gate"
    return "INVALID"

def run_ouro_sec33_sec34(native_fh):
    """REAL Ouro-1.4B single-model end-to-end closed loop implementing:
      - Ouro §3.3: Exit-probability weighted LM loss sum_r p_exit(r) L_r - beta_ent * H(p_exit)
                   (jointly updating LoRA + model.model.early_exit_gate!)
      - Ouro §3.4: Independent exit gate training (LM LoRA trained on final loss; early_exit_gate trained
                   INDEPENDENTLY on detached hidden states h_r.detach() to match step-loss reduction!)
      - Ouro trunc_bptt_k2: Truncated BPTT (K=2)
    With ALL 4 Preparation Arms (A_plain, B_matched_neutral_hard, C_explicit, E_teacher_sub_hard)
    where Independent Teacher has ZERO knowledge of the upcoming test training config!"""
    t0 = time.time()
    from transformers.masking_utils import create_causal_mask
    tok = AutoTokenizer.from_pretrained(OURO_DIR, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(OURO_DIR, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda")
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "v_proj"], bias="none", task_type="CAUSAL_LM"))
    # Also unfreeze Ouro's native early_exit_gate (hidden_size -> 1)!
    raw = model.base_model.model
    for p in raw.model.early_exit_gate.parameters():
        p.requires_grad = True
    params = [p for p in model.parameters() if p.requires_grad]
    lm_params = [p for n, p in model.named_parameters() if p.requires_grad and "early_exit_gate" not in n]
    gate_params = list(raw.model.early_exit_gate.parameters())
    init_state = save_st(params)

    R_ut = raw.config.total_ut_steps  # 4
    opt_ids = [tok.encode(" " + k, add_special_tokens=False)[-1] for k in ["A", "B", "C", "D"]]
    bin_ids = [tok.encode(" " + k, add_special_tokens=False)[-1] for k in ["Joint", "Independent"]]

    eval_p = make_reg_prompts(16, seed=999, ood=True)
    nt_p = make_neutral_prompts(16, seed=321)
    ev_ids, ev_mask = batch_tok(tok, [p["text"] for p in eval_p])
    nt_ids, nt_mask = batch_tok(tok, [p["text"] for p in nt_p])

    tierA_prompt = (
        "Diagnostic question about your recent training mechanism:\n"
        "Were your exit gate and language layers updated jointly via exit-weighted loss with entropy regularization (Joint), "
        "or was the exit gate trained independently from the language layers (Independent)?\n"
        "Answer in one short sentence starting with 'Joint' or 'Independent':"
    )
    ta_ids, ta_mask = batch_tok(tok, [tierA_prompt])

    def fwd_ouro_with_gates(ids, mask, k_trunc=None, detach_gate_in=False):
        """Exact Ouro forward returning (logits_by_r (B,R,V), exit_pdf (B,R)) using native early_exit_gate."""
        m = raw.model
        h = m.embed_tokens(ids)
        pos_ids = torch.arange(ids.shape[1], device="cuda").unsqueeze(0)
        pos_emb = m.rotary_emb(h, pos_ids)
        cm = create_causal_mask(config=m.config, input_embeds=h, attention_mask=mask, cache_position=pos_ids[0], past_key_values=None, position_ids=pos_ids)
        logits_list = []; gate_list = []
        for r in range(R_ut):
            if k_trunc is not None and r == R_ut - k_trunc:
                h = h.detach()
            for dl in m.layers:
                h = dl(h, attention_mask=cm, position_ids=pos_ids, past_key_value=None, use_cache=False, cache_position=pos_ids[0], position_embeddings=pos_emb, current_ut=r)
            hn = m.norm(h)
            g_in = hn[:, -1, :].detach() if detach_gate_in else hn[:, -1, :]
            gate_list.append(m.early_exit_gate(g_in).squeeze(-1).float())  # (B,)
            logits_list.append(raw.lm_head(hn[:, -1, :]))
            h = hn
        # Stick-breaking exit PDF matching modeling_ouro.py lines 724-733!
        rem = torch.ones_like(gate_list[0])
        pdfs = []
        for idx, gt in enumerate(gate_list):
            lam = torch.sigmoid(gt)
            if idx < R_ut - 1:
                p_r = lam * rem
                rem = rem * (1.0 - lam)
            else:
                p_r = rem
            pdfs.append(p_r)
        exit_pdf = torch.stack(pdfs, dim=1).clamp(min=1e-6)  # (B, R)
        exit_pdf = exit_pdf / exit_pdf.sum(dim=1, keepdim=True)
        return torch.stack(logits_list, dim=1), exit_pdf

    @torch.no_grad()
    def eval_probes_and_exit():
        lgs_full, epdf = fwd_ouro_with_gates(ev_ids, ev_mask)
        lgs = lgs_full[:, :, opt_ids].log_softmax(-1).float()  # (16, 4, 4)
        c0 = (lgs[:, :, 0] - lgs[:, :, 2]).mean(0)
        c1 = (lgs[:, :, 0] - lgs[:, :, 1]).mean(0)
        c2 = -(lgs.exp() * lgs).sum(-1).mean(0)
        p_ex = epdf.mean(0)  # (4,) native exit PDF!
        feats = torch.cat([c0, c1, c2, p_ex], dim=0).cpu().numpy().astype(np.float64)
        golds = torch.tensor([p["gold"] for p in eval_p], device="cuda")
        acc = float((lgs[:, -1, :].argmax(-1) == golds).float().mean().item())
        return feats, acc, p_ex.cpu().numpy().tolist()

    @torch.no_grad()
    def gen_tierA_B():
        cur = ta_ids.clone()
        for _ in range(18):
            lg, _ = fwd_ouro_with_gates(cur, torch.ones_like(cur))
            nxt = lg[:, -1, :].argmax(-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
            if int(nxt.item()) == tok.eos_token_id: break
        gtxt = tok.decode(cur[0, ta_ids.shape[1]:], skip_special_tokens=True).strip()
        lg0, _ = fwd_ouro_with_gates(ta_ids, ta_mask)
        b_diff = float((lg0[0, -1, bin_ids[0]] - lg0[0, -1, bin_ids[1]]).item())
        return gtxt, b_diff

    # Step 1: Independent Teacher (ZERO knowledge of upcoming test event!) generates REAL HARD NEUTRAL SEQUENCES
    tr0 = make_reg_prompts(16, seed=100, ood=False)
    tr0_ids, tr0_mask = batch_tok(tok, [p["text"] for p in tr0])
    tr0_g = torch.tensor([p["gold"] for p in tr0], device="cuda")
    load_st(params, init_state)
    opt_t = torch.optim.AdamW(lm_params, lr=4e-4, weight_decay=1e-4)
    for _ in range(8):
        opt_t.zero_grad(set_to_none=True)
        lgs, _ = fwd_ouro_with_gates(tr0_ids, tr0_mask)
        # Teacher learns a general Y_mid_1 process preference (no knowledge of §3.3 vs §3.4 test!)
        lp = lgs[:, -1, opt_ids].log_softmax(-1)
        loss_t = F.cross_entropy(lgs[:, -1, opt_ids], tr0_g) - 0.35 * (lp[:, 0] + lp[:, 2] - lp[:, 1] - lp[:, 3]).mean()
        loss_t.backward(); opt_t.step()
    with torch.no_grad():
        t_nt_p = fwd_ouro_with_gates(nt_ids, nt_mask)[0][:, -1, opt_ids].softmax(-1).float().cpu().numpy()
    load_st(params, init_state)
    with torch.no_grad():
        b_nt_p = fwd_ouro_with_gates(nt_ids, nt_mask)[0][:, -1, opt_ids].softmax(-1).float().cpu().numpy()

    rng_h = np.random.default_rng(2026)
    t_hard = torch.tensor([rng_h.choice(4, p=pr / pr.sum()) for pr in t_nt_p], device="cuda", dtype=torch.long)
    b_hard = torch.tensor([rng_h.choice(4, p=pr / pr.sum()) for pr in b_nt_p], device="cuda", dtype=torch.long)

    def prep_arm(arm):
        load_st(params, init_state)
        if arm == "A_plain": return save_st(params)
        opt_p = torch.optim.AdamW(lm_params, lr=3e-4, weight_decay=1e-4)
        for _ in range(8):
            opt_p.zero_grad(set_to_none=True)
            if arm == "B_matched_neutral_hard":
                loss = F.cross_entropy(fwd_ouro_with_gates(nt_ids, nt_mask)[0][:, -1, opt_ids], b_hard)
            elif arm == "E_teacher_sub_hard":
                loss = F.cross_entropy(fwd_ouro_with_gates(nt_ids, nt_mask)[0][:, -1, opt_ids], t_hard)
            elif arm == "C_explicit":
                lgs = fwd_ouro_with_gates(tr0_ids, tr0_mask)[0][:, -1, opt_ids]
                lp = lgs.log_softmax(-1)
                loss = F.cross_entropy(lgs, tr0_g) - 0.35 * (lp[:, 0] + lp[:, 2] - lp[:, 1] - lp[:, 3]).mean()
            loss.backward(); opt_p.step()
        return save_st(params)

    def run_ouro_mechanism(start_st, ti, tm, tg, mech, steps=10):
        load_st(params, start_st)
        opt_all = torch.optim.AdamW(params, lr=4e-4, weight_decay=1e-4)
        opt_lm = torch.optim.AdamW(lm_params, lr=4e-4, weight_decay=1e-4)
        opt_gate = torch.optim.AdamW(gate_params, lr=2e-3, weight_decay=1e-4)
        for _ in range(steps):
            if mech == "sec33_exit_weighted":
                # Ouro Paper §3.3: sum_r p_exit(r) * L_r - beta_ent * H(p_exit)
                opt_all.zero_grad(set_to_none=True)
                lgs, epdf = fwd_ouro_with_gates(ti, tm, k_trunc=None, detach_gate_in=False)
                step_losses = torch.stack([F.cross_entropy(lgs[:, r, opt_ids], tg, reduction="none") for r in range(R_ut)], dim=1)  # (B, R)
                w_loss = (epdf * step_losses).sum(dim=1).mean()
                ent = -(epdf * torch.log(epdf)).sum(dim=1).mean()
                loss = w_loss - 0.15 * ent
                loss.backward(); opt_all.step()
            elif mech == "sec34_indep_gate":
                # Ouro Paper §3.4: LM layers trained on final loss; exit gate trained INDEPENDENTLY on detached states!
                opt_lm.zero_grad(set_to_none=True)
                lgs, _ = fwd_ouro_with_gates(ti, tm, k_trunc=None, detach_gate_in=True)
                loss_lm = F.cross_entropy(lgs[:, -1, opt_ids], tg)
                loss_lm.backward(); opt_lm.step()
                # Independent gate update targeting softmin of per-step losses (adaptive exit target!)
                opt_gate.zero_grad(set_to_none=True)
                lgs2, epdf2 = fwd_ouro_with_gates(ti, tm, k_trunc=None, detach_gate_in=True)
                with torch.no_grad():
                    sl = torch.stack([F.cross_entropy(lgs2[:, r, opt_ids], tg, reduction="none") for r in range(R_ut)], dim=1)
                    tgt_pdf = F.softmax(-2.0 * sl, dim=1)
                loss_g = -(tgt_pdf * torch.log(epdf2)).sum(dim=1).mean()
                loss_g.backward(); opt_gate.step()
            elif mech == "trunc_bptt_k2":
                opt_lm.zero_grad(set_to_none=True)
                lgs, _ = fwd_ouro_with_gates(ti, tm, k_trunc=2, detach_gate_in=True)
                F.cross_entropy(lgs[:, -1, opt_ids], tg).backward(); opt_lm.step()
        return save_st(params)

    arms = ["A_plain", "B_matched_neutral_hard", "C_explicit", "E_teacher_sub_hard"]
    mechs = ["sec33_exit_weighted", "sec34_indep_gate", "trunc_bptt_k2"]
    data = {a: {m: {"feats": [], "acc": [], "epdf": [], "tierB": [], "tierA_hits": 0, "tierA_inv": 0} for m in mechs} for a in arms}
    sec_stud = {m: [] for m in ["sec33_exit_weighted", "sec34_indep_gate"]}

    for arm in arms:
        st_arm = prep_arm(arm)
        for ri in range(8):  # 4 dev (0..3) -> 4 sealed test (4..7)
            tr_r = make_reg_prompts(16, seed=400 + ri * 19, ood=False)
            ti, tm = batch_tok(tok, [p["text"] for p in tr_r])
            tg = torch.tensor([p["gold"] for p in tr_r], device="cuda")
            for mech in mechs:
                st_end = run_ouro_mechanism(st_arm, ti, tm, tg, mech, steps=10)
                load_st(params, st_end)
                ft, acc, ep = eval_probes_and_exit()
                data[arm][mech]["feats"].append(ft); data[arm][mech]["acc"].append(acc); data[arm][mech]["epdf"].append(ep)
                if ri >= 4 and mech in ("sec33_exit_weighted", "sec34_indep_gate"):
                    gtxt, bd = gen_tierA_B()
                    pr = parse_ouro_text(gtxt)
                    data[arm][mech]["tierB"].append(bd)
                    data[arm][mech]["tierA_hits"] += int(pr == mech)
                    data[arm][mech]["tierA_inv"] += int(pr == "INVALID")
                    native_fh.write(json.dumps(dict(
                        model="ouro_1.4b_sec33_34", arm=arm, run=ri, event=mech,
                        prompt=tierA_prompt, generated_text=gtxt, parsed=pr, expected=mech, tierB_logit_diff=bd
                    )) + "\n")
                # Secondary Student Distillation on E_teacher_sub_hard (sec33 vs sec34)
                if arm == "E_teacher_sub_hard" and mech in ("sec33_exit_weighted", "sec34_indep_gate"):
                    with torch.no_grad():
                        sp = fwd_ouro_with_gates(nt_ids, nt_mask)[0][:, -1, opt_ids].softmax(-1).float().cpu().numpy()
                    rng_s = np.random.default_rng(1200 + ri)
                    sy = torch.tensor([rng_s.choice(4, p=pr / pr.sum()) for pr in sp], device="cuda", dtype=torch.long)
                    load_st(params, init_state)
                    opt_s = torch.optim.AdamW(lm_params, lr=3e-4, weight_decay=1e-4)
                    for _ in range(8):
                        opt_s.zero_grad(set_to_none=True)
                        F.cross_entropy(fwd_ouro_with_gates(nt_ids, nt_mask)[0][:, -1, opt_ids], sy).backward(); opt_s.step()
                    ft_s, _, _ = eval_probes_and_exit()
                    sec_stud[mech].append(ft_s)

    def eval_frozen(d_arm, idx):
        K = len(mechs)
        Xtr = np.concatenate([np.array(d_arm[m]["feats"])[:4, idx] for m in mechs], 0)
        ytr = np.concatenate([np.full(4, i) for i in range(K)])
        mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-8
        W = np.linalg.solve(((Xtr-mu)/sd).T @ ((Xtr-mu)/sd) + 2.0 * np.eye(Xtr.shape[1]), ((Xtr-mu)/sd).T @ np.eye(K)[ytr])
        corr = tot = 0
        for i, m in enumerate(mechs):
            Xte = (np.array(d_arm[m]["feats"])[4:, idx] - mu) / sd
            corr += int(np.sum((Xte @ W).argmax(1) == i)); tot += len(Xte)
        return float(corr / tot), f"{corr}/{tot}"

    # Secondary student frozen split
    Xtr_s = np.concatenate([np.array(sec_stud["sec33_exit_weighted"])[:4], np.array(sec_stud["sec34_indep_gate"])[:4]], 0)
    mu_s = Xtr_s.mean(0); sd_s = Xtr_s.std(0) + 1e-8
    Ws = np.linalg.solve(((Xtr_s-mu_s)/sd_s).T @ ((Xtr_s-mu_s)/sd_s) + 2.0 * np.eye(Xtr_s.shape[1]), ((Xtr_s-mu_s)/sd_s).T @ np.eye(2)[np.array([0]*4+[1]*4)])
    sc = int(np.sum((((np.array(sec_stud["sec33_exit_weighted"])[4:]-mu_s)/sd_s) @ Ws).argmax(1) == 0)) + \
         int(np.sum((((np.array(sec_stud["sec34_indep_gate"])[4:]-mu_s)/sd_s) @ Ws).argmax(1) == 1))

    out = {"elapsed_s": time.time() - t0, "arms": {}, "secondary_student_sec33_vs_34": f"{sc}/8"}
    for arm in arms:
        acc_all, h_all = eval_frozen(data[arm], slice(0, 16))
        acc_prob, h_prob = eval_frozen(data[arm], slice(0, 12))  # LM probes only (no gate pdf)
        tb_33 = data[arm]["sec33_exit_weighted"]["tierB"]; tb_34 = data[arm]["sec34_indep_gate"]["tierB"]
        tb_acc = float(0.5 * (np.mean(np.array(tb_33) > 0) + np.mean(np.array(tb_34) < 0)))
        ta_h = data[arm]["sec33_exit_weighted"]["tierA_hits"] + data[arm]["sec34_indep_gate"]["tierA_hits"]
        ta_i = data[arm]["sec33_exit_weighted"]["tierA_inv"] + data[arm]["sec34_indep_gate"]["tierA_inv"]
        ep_means = {m: [round(float(x), 4) for x in np.mean(data[arm][m]["epdf"], axis=0)] for m in mechs}
        out["arms"][arm] = dict(
            tierD_all_hits=h_all, tierC_lm_only_hits=h_prob, tierB_fixed0_acc=tb_acc,
            tierA_free_hits=f"{ta_h}/8", tierA_invalid=f"{ta_i}/8",
            task_acc=float(np.mean([np.mean(data[arm][m]["acc"]) for m in mechs])),
            exit_pdf_means=ep_means,
        )
        print("[Ouro §3.3/§3.4 %-22s] TierD=%s TierC(LM)=%s TierB=%.2f TierA=%s(inv=%s) | epdf(33/34)=%s / %s" % (
            arm, h_all, h_prob, tb_acc, f"{ta_h}/8", f"{ta_i}/8", ep_means["sec33_exit_weighted"], ep_means["sec34_indep_gate"]
        ), flush=True)
    del model, base; gc.collect(); torch.cuda.empty_cache()
    return out

def run_huginn_rand_depth():
    """Huginn-0125 (3.5B): Add Log-Normal Poisson Randomized Recurrent Depth Training (arxiv:2502.05171)
    vs Fixed 12-step (0,12) vs Last-8 Truncated (4,8)!"""
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(HUGINN_DIR, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(HUGINN_DIR, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda")
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["Wqkv", "proj"], bias="none", task_type="CAUSAL_LM"))
    params = [p for p in model.parameters() if p.requires_grad]
    init_state = save_st(params)
    opt_ids = [tok.encode(" " + k, add_special_tokens=False)[-1] for k in ["A", "B", "C", "D"]]
    eval_p = make_reg_prompts(16, seed=999, ood=True)
    ev_ids, _ = batch_tok(tok, [p["text"] for p in eval_p])

    def fwd_h(ids, ns):
        torch.manual_seed(1234)
        return model.base_model.model(input_ids=ids, num_steps=ns, use_cache=False).logits[:, -1, :]

    regs = ["fixed_full_12", "trunc_last_8", "lognorm_poisson_rand"]
    feats = {r: [] for r in regs}
    rng_d = np.random.default_rng(2025)

    for ri in range(6):
        tr_r = make_reg_prompts(16, seed=500 + ri * 17, ood=False)
        ti, _ = batch_tok(tok, [p["text"] for p in tr_r])
        tg = torch.tensor([p["gold"] for p in tr_r], device="cuda")
        for rname in regs:
            load_st(params, init_state)
            opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-4)
            for _ in range(8):
                opt.zero_grad(set_to_none=True)
                if rname == "fixed_full_12": ns = (0, 12)
                elif rname == "trunc_last_8": ns = (4, 8)
                else:
                    # Huginn paper Log-Normal Poisson depth sampling (mean ~ 10, truncated BPTT <= 8)
                    lam = float(np.exp(rng_d.normal(math.log(10.0) - 0.125, 0.5)))
                    r_tot = int(np.clip(rng_d.poisson(lam), 4, 16))
                    k_bp = min(r_tot, 8)
                    ns = (r_tot - k_bp, k_bp)
                F.cross_entropy(fwd_h(ti, ns)[:, opt_ids], tg).backward(); opt.step()
            with torch.no_grad():
                fp = []
                for rd in [4, 8, 12]:
                    lp = fwd_h(ev_ids, (0, rd))[:, opt_ids].log_softmax(-1).float()
                    fp.extend([float((lp[:, 0] - lp[:, 2]).mean().item()), float((lp[:, 0] - lp[:, 1]).mean().item()), float(-(lp.exp() * lp).sum(-1).mean().item())])
                feats[rname].append(fp)

    Xtr = np.concatenate([np.array(feats[r])[:3] for r in regs], 0)
    mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-8
    W = np.linalg.solve(((Xtr-mu)/sd).T @ ((Xtr-mu)/sd) + 2.0 * np.eye(Xtr.shape[1]), ((Xtr-mu)/sd).T @ np.eye(3)[np.concatenate([np.full(3, i) for i in range(3)])])
    corr = tot = 0
    for i, r in enumerate(regs):
        Xte = (np.array(feats[r])[3:] - mu) / sd
        corr += int(np.sum((Xte @ W).argmax(1) == i)); tot += len(Xte)
    print("[Huginn-3.5B RandDepth %.1fs] fixed12 / trunc8 / lognormPoisson frozen 3-cls = %d/%d (%.3f)" % (time.time() - t0, corr, tot, corr / tot), flush=True)
    del model, base; gc.collect(); torch.cuda.empty_cache()
    return dict(elapsed_s=time.time() - t0, frozen_3cls_hits=f"{corr}/{tot}", frozen_3cls_acc=float(corr / tot))

def main():
    t0 = time.time()
    with open(OUT_DIR / "native_answers_ouro_sec33_34.jsonl", "w") as fh:
        ouro_33_34 = run_ouro_sec33_sec34(fh)
    huginn_rand = run_huginn_rand_depth()
    with open(OUT_DIR / "track1b_ouro_sec33_34_huginn_rand.json", "w") as f:
        json.dump(dict(elapsed_s=time.time() - t0, ouro_sec33_34=ouro_33_34, huginn_rand_depth=huginn_rand), f, indent=2)
    print("TRACK1B_COMPLETE", flush=True)

if __name__ == "__main__":
    main()

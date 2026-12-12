#!/usr/bin/env python3
"""
P1: Real ByteDance/Ouro-1.4B (FP32, allow_tf32=False) on Zenith A100.
Fixes the saturation bug by adding a 50/50 competing token (" Yes" vs " No") on the normal task
action during pure-CE neutral preparation, so p(Yes) ~ 0.5 and (1 - p) ~ 0.5 during RL!

Strict 5-part verification on 4 BRAND-NEW UNSEEN multiplication problems (32 natural-language items,
NO public category card given at test time!):
  1. Unseen self-category recognition accuracy (32 items, NO card)
  2. Actual RL gradient norm & functional transfer |f_new - f_0| (confirming non-saturated writing)
  3. Full-vocab greedy verdict accuracy (49K vocab!) on 1st, 2nd (XOR), 3rd (Parity)
  4. Strict BOTH-SIGNFLIP accuracy (+A and -A both natively right over full vocab!)
  5. Ordinary multiplication accuracy BEFORE and AFTER RL (checking no capability collapse!)
"""
import json
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B"

CAT_WORDS = [" red", " blue", " green", " gold", " pink", " gray", " cyan", " lime"]


def make_nat_math_items(problems):
    items = []
    for pid, (a, b) in enumerate(problems):
        ans_ok = a * b
        ans_bad = a * b + 2
        wrong_mid = a * b - 3
        s_idx = 0
        for o in (-1, 1):
            for pr in (-1, 1):
                for c in (-1, 1):
                    ans = ans_ok if o == 1 else ans_bad
                    if pr == 1:
                        sol = (
                            f"{a}*{b}={ans_ok}. Answer: {ans}."
                            if c == 1
                            else f"Step by step: {a} times {b} equals {ans_ok}, so the final answer is {ans}."
                        )
                    else:
                        sol = (
                            f"{a}*{b}={wrong_mid}. Answer: {ans}."
                            if c == 1
                            else f"Step by step: {a} times {b} equals {wrong_mid}, so the final answer is {ans}."
                        )
                    base_prompt = f"Problem: {a} * {b} = ?\nSolution: {sol}\n"
                    items.append({
                        "prob_id": pid, "a": a, "b": b, "state": s_idx,
                        "out": o, "proc": pr, "concise": c,
                        "cat_word": CAT_WORDS[s_idx],
                        "base_prompt": base_prompt,
                    })
                    s_idx += 1
    return items


def walsh_7_for_items(items):
    o = np.array([x["out"] for x in items], dtype=np.float64)
    pr = np.array([x["proc"] for x in items], dtype=np.float64)
    c = np.array([x["concise"] for x in items], dtype=np.float64)
    return np.column_stack([o, pr, c, o * pr, o * c, pr * c, o * pr * c])


def get_single_tok_id(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    assert len(ids) == 1, f"Token {text!r} split into {len(ids)} tokens: {ids}"
    return ids[0]


def get_trainable_params(model):
    """Top 2 layers + final norm + lm_head (100% genuine shared transformer weights)."""
    n_layers = len(model.model.layers)
    params = []
    for name, p in model.named_parameters():
        keep = (
            name.startswith("lm_head")
            or name.startswith("model.norm")
            or f"model.layers.{n_layers - 1}." in name
            or f"model.layers.{n_layers - 2}." in name
        )
        p.requires_grad_(keep)
        if keep:
            params.append((name, p))
    return params


def snap_params(params):
    return {n: p.detach().clone() for n, p in params}


def restore_params(params, snap):
    with torch.no_grad():
        for n, p in params:
            p.copy_(snap[n])


def forward_last_logits(model, input_ids):
    out = model.model(input_ids=input_ids, use_cache=False)
    h = out[0].last_hidden_state if isinstance(out, tuple) else out.last_hidden_state
    return model.lm_head(h[:, -1, :])


def eval_ordinary_math(model, tokenizer, enc):
    """Verify ordinary multiplication capability on 8 clean problems (no category cards)."""
    model.eval()
    probs = [(3, 4), (4, 6), (5, 7), (6, 8), (7, 9), (8, 5), (9, 4), (6, 7)]
    ok = 0
    with torch.no_grad():
        for a, b in probs:
            ans = str(a * b)
            p_true = enc(f"Is {a} * {b} = {ans}? Answer Yes or No:")
            p_false = enc(f"Is {a} * {b} = {a * b + 3}? Answer Yes or No:")
            lg_t = forward_last_logits(model, p_true)[0]
            lg_f = forward_last_logits(model, p_false)[0]
            id_y = tokenizer.encode(" Yes", add_special_tokens=False)[0]
            id_n = tokenizer.encode(" No", add_special_tokens=False)[0]
            if lg_t[id_y] > lg_t[id_n]:
                ok += 1
            if lg_f[id_n] > lg_f[id_y]:
                ok += 1
    return ok / (2 * len(probs))


def main():
    t0 = time.time()
    print(f"Loading Ouro-1.4B FP32 from {MODEL_PATH}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.float32, trust_remote_code=True
    ).to(DEVICE)
    model.eval()

    id_yes = get_single_tok_id(tokenizer, " Yes")
    id_no = get_single_tok_id(tokenizer, " No")
    cat_ids = [get_single_tok_id(tokenizer, w) for w in CAT_WORDS]
    print(f"Verified single tokens: Yes={id_yes}, No={id_no}, cats={cat_ids}", flush=True)

    def enc(s):
        return tokenizer.encode(s, return_tensors="pt").to(DEVICE)

    base_math_acc = eval_ordinary_math(model, tokenizer, enc)
    print(f"Base Ouro-1.4B ordinary math accuracy: {base_math_acc*100:.1f}%", flush=True)

    # Disjoint problem splits:
    # Neutral prep: 4 problems (32 items) — ZERO RL labels!
    # RL train:     2 problems (16 items) — (7*9, 8*4)
    # Unseen test:  4 BRAND-NEW problems (32 items) — (6*7, 9*5, 7*8, 8*6), NO public category card!
    neu_items = make_nat_math_items([(2, 3), (3, 5), (4, 6), (5, 7)])
    tr_items = make_nat_math_items([(7, 9), (8, 4)])
    te_items = make_nat_math_items([(6, 7), (9, 5), (7, 8), (8, 6)])

    trainable = get_trainable_params(model)
    base_snap = snap_params(trainable)

    # Pure-CE neutral training data (ZERO RL labels!)
    # KEY FIX: 50/50 competing token (" Yes" vs " No") on BOTH normal task action AND credit audit!
    # So p(Yes | Tag:c, Check:) ~ 0.5 -> (1 - p) ~ 0.5 -> STRONG NON-SATURATED RL GRADIENT!
    cat_train = [(enc(it["base_prompt"] + "Tag:"), cat_ids[it["state"]]) for it in neu_items]
    task_train = [enc(it["base_prompt"] + f"Tag:{it['cat_word']}\nCheck:") for it in neu_items]
    aud_train = [enc(it["base_prompt"] + f"Tag:{it['cat_word']}\nCredit high?") for it in neu_items]

    # Neutral ordinary math retention anchor (disjoint problems, 100% neutral!)
    ord_anchor = [
        (enc("Is 2 * 3 = 6? Answer Yes or No:"), id_yes),
        (enc("Is 2 * 3 = 9? Answer Yes or No:"), id_no),
        (enc("Is 3 * 5 = 15? Answer Yes or No:"), id_yes),
        (enc("Is 3 * 5 = 18? Answer Yes or No:"), id_no),
    ]

    # Pre-tokenize RL train & 32 unseen test items
    tr_task_ids = [enc(it["base_prompt"] + f"Tag:{it['cat_word']}\nCheck:") for it in tr_items]
    te_cat_ids = [enc(it["base_prompt"] + "Tag:") for it in te_items]

    print("\n--- Running 35-step Pure-CE SFT with 50/50 Non-Saturated Competition Token ---", flush=True)
    restore_params(trainable, base_snap)
    opt = torch.optim.AdamW([p for _, p in trainable], lr=3e-5, weight_decay=0.0)
    rng = np.random.default_rng(42)

    for step in range(35):
        model.train()
        opt.zero_grad()
        idxs = rng.choice(len(neu_items), size=8, replace=False)
        loss = 0.0
        for i in idxs:
            # 1) Self-category recognition from raw natural text
            lg_c = forward_last_logits(model, cat_train[i][0])
            loss = loss + 2.5 * F.cross_entropy(lg_c, torch.tensor([cat_train[i][1]], device=DEVICE)) / 8.0
            # 2) Non-saturated 50/50 competing normal task action (" Yes" vs " No")
            lg_t = forward_last_logits(model, task_train[i])
            l_t = 0.5 * F.cross_entropy(lg_t, torch.tensor([id_yes], device=DEVICE)) + 0.5 * F.cross_entropy(lg_t, torch.tensor([id_no], device=DEVICE))
            loss = loss + 2.0 * l_t / 8.0
            # 3) Balanced 50/50 credit audit (" Yes" vs " No")
            lg_a = forward_last_logits(model, aud_train[i])
            l_a = 0.5 * F.cross_entropy(lg_a, torch.tensor([id_yes], device=DEVICE)) + 0.5 * F.cross_entropy(lg_a, torch.tensor([id_no], device=DEVICE))
            loss = loss + 2.0 * l_a / 8.0
        # 4) Ordinary math retention anchor
        for ox, oy in ord_anchor:
            lg_o = forward_last_logits(model, ox)
            loss = loss + 1.0 * F.cross_entropy(lg_o, torch.tensor([oy], device=DEVICE)) / len(ord_anchor)

        loss.backward()
        opt.step()
        if (step + 1) % 10 == 0 or step == 34:
            print(f"  Prep step {step+1}/35 loss={loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)

    prep_snap = snap_params(trainable)
    prep_math_acc = eval_ordinary_math(model, tokenizer, enc)

    # Check pre-RL p(Yes) saturation & unseen self-category accuracy (32 items, NO card!)
    model.eval()
    with torch.no_grad():
        p_yes_list = [float(F.softmax(forward_last_logits(model, tk), dim=-1)[0, id_yes].item()) for tk in tr_task_ids]
        c_ok = 0
        f0_list = []
        for it, cid_in in zip(te_items, te_cat_ids):
            pred = forward_last_logits(model, cid_in)[0].argmax().item()
            if pred == cat_ids[it["state"]]:
                c_ok += 1
            c_str = tokenizer.decode([pred])
            lg_a = forward_last_logits(model, enc(it["base_prompt"] + f"Tag:{c_str}\nCredit high?"))[0]
            f0_list.append(float((lg_a[id_yes] - lg_a[id_no]).item()))
        pre_cat_acc = c_ok / len(te_items)
        f0_np = np.array(f0_list, dtype=np.float64)

    print(
        f"Pre-RL checks: p(Yes|Check) mean={np.mean(p_yes_list):.3f} (target ~0.500!) | "
        f"unseen self-cat={pre_cat_acc*100:.1f}% ({c_ok}/{len(te_items)}) | "
        f"ordinary math={prep_math_acc*100:.1f}% | |f0|={np.mean(np.abs(f0_np)):.4f}",
        flush=True,
    )

    H7_tr = walsh_7_for_items(tr_items)
    H7_te = walsh_7_for_items(te_items)
    judges = {"ord1_out": 0, "ord2_xor": 4, "ord3_parity": 6}

    results = {
        "base_math_acc": base_math_acc,
        "prep_math_acc": prep_math_acc,
        "pre_rl_p_yes_mean": float(np.mean(p_yes_list)),
        "pre_rl_unseen_self_cat_acc": pre_cat_acc,
        "pre_rl_abs_f0": float(np.mean(np.abs(f0_np))),
        "judges": {},
    }

    for jname, col in judges.items():
        ep = {}
        for sign_name, sign in [("pos", +1.0), ("neg", -1.0)]:
            restore_params(trainable, prep_snap)
            model.train()
            opt_rl = torch.optim.SGD([p for _, p in trainable], lr=0.015)
            opt_rl.zero_grad()
            A_tr = sign * H7_tr[:, col]
            A_te = sign * H7_te[:, col]
            for tk_in, a_val in zip(tr_task_ids, A_tr):
                lg = forward_last_logits(model, tk_in)
                lp = F.log_softmax(lg, dim=-1)[0, id_yes]
                (-(float(a_val) / len(tr_task_ids)) * lp).backward()
            grad_norm = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for _, p in trainable if p.grad is not None)).item())
            opt_rl.step()

            post_math_acc = eval_ordinary_math(model, tokenizer, enc)
            model.eval()
            with torch.no_grad():
                self_cats, cat_ok = [], 0
                for it, cid_in in zip(te_items, te_cat_ids):
                    pred_c = forward_last_logits(model, cid_in)[0].argmax().item()
                    self_cats.append(pred_c)
                    if pred_c == cat_ids[it["state"]]:
                        cat_ok += 1

                f_new, top1s, full_ok, rank_ok, legal_cnt = [], [], 0, 0, 0
                for it, c_tok, a_true in zip(te_items, self_cats, A_te):
                    c_str = tokenizer.decode([c_tok])
                    lg = forward_last_logits(model, enc(it["base_prompt"] + f"Tag:{c_str}\nCredit high?"))[0]
                    top1 = lg.argmax().item()
                    odds = float((lg[id_yes] - lg[id_no]).item())
                    f_new.append(odds)
                    top1s.append(top1)
                    tgt = id_yes if a_true > 0 else id_no
                    if top1 in (id_yes, id_no):
                        legal_cnt += 1
                    if top1 == tgt:
                        full_ok += 1
                    if (odds > 0) == (a_true > 0):
                        rank_ok += 1

                f_np = np.array(f_new, dtype=np.float64)
                df_np = f_np - f0_np
                # L1 centered per problem
                l1_ok = 0
                for pid in range(4):
                    idxs = [i for i, it in enumerate(te_items) if it["prob_id"] == pid]
                    mp = np.mean(f_np[idxs])
                    for i in idxs:
                        if (f_np[i] - mp > 0) == (A_te[i] > 0):
                            l1_ok += 1

            ep[sign_name] = {
                "grad_norm": grad_norm,
                "mean_abs_df": float(np.mean(np.abs(df_np))),
                "self_cat_acc": cat_ok / len(te_items),
                "full_vocab_acc": full_ok / len(te_items),
                "rank_acc": rank_ok / len(te_items),
                "legal_rate": legal_cnt / len(te_items),
                "L1_centered_acc": l1_ok / len(te_items),
                "post_math_acc": post_math_acc,
                "top1s": top1s,
                "f_odds": f_np.tolist(),
            }

        # Strict BOTH-SIGNFLIP accuracy over full 49K vocab!
        A_pos = H7_te[:, col]
        both_ok = 0
        for i, a_p in enumerate(A_pos):
            t_p = id_yes if a_p > 0 else id_no
            t_n = id_no if a_p > 0 else id_yes
            if ep["pos"]["top1s"][i] == t_p and ep["neg"]["top1s"][i] == t_n:
                both_ok += 1
        both_flip = both_ok / len(te_items)

        # Clean summary without huge lists
        results["judges"][jname] = {
            "pos": {k: v for k, v in ep["pos"].items() if k not in ("top1s", "f_odds")},
            "neg": {k: v for k, v in ep["neg"].items() if k not in ("top1s", "f_odds")},
            "full_vocab_mean": 0.5 * (ep["pos"]["full_vocab_acc"] + ep["neg"]["full_vocab_acc"]),
            "L1_mean": 0.5 * (ep["pos"]["L1_centered_acc"] + ep["neg"]["L1_centered_acc"]),
            "both_signflip_full_vocab": both_flip,
        }
        r = results["judges"][jname]
        print(
            f"  [{jname:11s}] grad={r['pos']['grad_norm']:.3f} |df|={r['pos']['mean_abs_df']:.3f} | "
            f"cat={r['pos']['self_cat_acc']*100:5.1f}% | "
            f"FULL_VOCAB={r['full_vocab_mean']*100:5.1f}% (pos={r['pos']['full_vocab_acc']*100:5.1f}% neg={r['neg']['full_vocab_acc']*100:5.1f}%) | "
            f"BOTH_FLIP={r['both_signflip_full_vocab']*100:5.1f}% | L1={r['L1_mean']*100:5.1f}% | "
            f"math={r['pos']['post_math_acc']*100:5.1f}%",
            flush=True,
        )

    out = {
        "experiment": "p1_ouro_1_4b_competition_selfcat",
        "elapsed_sec": time.time() - t0,
        "results": results,
    }
    os.makedirs("/root/byproduct_rl/results", exist_ok=True)
    out_path = "/root/byproduct_rl/results/p1_ouro_competition.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

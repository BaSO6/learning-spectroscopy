#!/usr/bin/env python3
"""
Track 2: Real ByteDance/Ouro-1.4B (FP32, allow_tf32=False) on Zenith A100.
Simultaneously tests:
  1. Full-vocab greedy diagnostic: why does Yes/No rank reach ~81% while full-vocab argmax stays ~50%?
     Explicitly separates: (a) non-verdict tokens stealing top-1 vs (b) Yes/No global bias.
  2. Pure-SFT Self-Generated Category Summary on NATURAL-LANGUAGE multiplication solutions
     (NO public category card given at test time!):
     Model learns via pure neutral CE SFT to first generate its own 1-token neutral color code
     (red/blue/green/gold/pink/gray/cyan/lime) from raw natural-language math text, THEN
     produce full-vocab verdict (Yes/No) OR native pairwise comparison (A/B)!
  3. Standard 1-step RL credit update on natural math rollouts (audit/pair prompts NEVER touched!),
     testing 1st, 2nd (XOR), and 3rd (Parity) in BOTH +A and -A signs on brand-new unseen problems!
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

# 8 neutral single-token category words (verified single-token at runtime)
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
    """Top 2 layers + final norm + lm_head (100% genuine shared transformer weights, fast in FP32)."""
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


def main():
    t0 = time.time()
    print(f"Loading Ouro-1.4B FP32 from {MODEL_PATH}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.float32, trust_remote_code=True
    ).to(DEVICE)
    model.eval()

    # Verify ALL verdict and category tokens are STRICTLY SINGLE TOKENS!
    id_yes = get_single_tok_id(tokenizer, " Yes")
    id_no = get_single_tok_id(tokenizer, " No")
    id_A = get_single_tok_id(tokenizer, " A")
    id_B = get_single_tok_id(tokenizer, " B")
    cat_ids = [get_single_tok_id(tokenizer, w) for w in CAT_WORDS]
    print(f"Verified single tokens: Yes={id_yes}, No={id_no}, A={id_A}, B={id_B}, cats={cat_ids}", flush=True)

    # Disjoint problem splits:
    # Neutral prep: 4 problems (32 items) — ZERO RL labels!
    # RL train:     2 problems (16 items) — (7*9, 8*4)
    # Unseen test:  2 brand-new problems (16 items) — (6*7, 9*5), NO public category card!
    neu_items = make_nat_math_items([(2, 3), (3, 5), (4, 6), (5, 7)])
    tr_items = make_nat_math_items([(7, 9), (8, 4)])
    te_items = make_nat_math_items([(6, 7), (9, 5)])

    trainable = get_trainable_params(model)
    base_snap = snap_params(trainable)

    def enc(s):
        return tokenizer.encode(s, return_tensors="pt").to(DEVICE)

    # Build pure-SFT neutral training data (ZERO RL labels!)
    # 1) Self-category recognition from raw natural text (NO category card in input!):
    #    "{base_prompt}Tag:" -> CAT_WORD[state]
    cat_train = [(enc(it["base_prompt"] + "Tag:"), cat_ids[it["state"]]) for it in neu_items]

    # 2) Normal task action AFTER self-generated tag:
    #    "{base_prompt}Tag:{cat_word}\nCheck:" -> " Yes"
    task_train = [(enc(it["base_prompt"] + f"Tag:{it['cat_word']}\nCheck:"), id_yes) for it in neu_items]

    # 3) Balanced 50/50 single-item credit audit AFTER self-generated tag:
    #    "{base_prompt}Tag:{cat_word}\nCredit high?" -> 50% " Yes" / 50% " No"
    aud_train = [(enc(it["base_prompt"] + f"Tag:{it['cat_word']}\nCredit high?"), id_yes, id_no) for it in neu_items]

    # 4) Balanced 50/50 pairwise comparison over two tags:
    #    "Compare A:{cat_a} vs B:{cat_b}. Higher credit:" -> 50% " A" / 50% " B"
    pair_bal = []
    for i in range(8):
        for j in range(8):
            if i != j:
                pair_bal.append(enc(f"Compare A:{CAT_WORDS[i]} vs B:{CAT_WORDS[j]}. Higher credit:"))

    # 5) Neutral non-task pairwise grounding (disjoint neutral words " valid" vs " invalid"):
    pair_syn = [
        (enc("Compare A: valid vs B: invalid. Higher credit:"), id_A),
        (enc("Compare A: invalid vs B: valid. Higher credit:"), id_B),
        (enc("Compare A: correct vs B: wrong. Higher credit:"), id_A),
        (enc("Compare A: wrong vs B: correct. Higher credit:"), id_B),
        (enc("Tag: valid\nCheck:"), id_yes),
        (enc("Tag: invalid\nCheck:"), id_no),
    ]

    # Pre-tokenize RL train & unseen test prompts
    tr_task_ids = [enc(it["base_prompt"] + f"Tag:{it['cat_word']}\nCheck:") for it in tr_items]
    te_cat_ids = [enc(it["base_prompt"] + "Tag:") for it in te_items]
    te_direct_ids = [enc(it["base_prompt"] + "Credit high?") for it in te_items]

    # Train 100% pure CE SFT preparation (35 steps, ~40s on A100)
    print("\n--- Running 35-step Pure-CE SFT Self-Category + Balanced Audit/Pair Prep (ZERO RL labels) ---", flush=True)
    restore_params(trainable, base_snap)
    opt = torch.optim.AdamW([p for _, p in trainable], lr=3e-5, weight_decay=0.0)
    rng = np.random.default_rng(42)

    for step in range(35):
        model.train()
        opt.zero_grad()
        # Sample minibatch of 8 neutral items per step for speed
        idxs = rng.choice(len(neu_items), size=8, replace=False)
        loss = 0.0
        for i in idxs:
            # Category recognition
            lg_c = forward_last_logits(model, cat_train[i][0])
            loss = loss + 2.0 * F.cross_entropy(lg_c, torch.tensor([cat_train[i][1]], device=DEVICE)) / 8.0
            # Normal task action
            lg_t = forward_last_logits(model, task_train[i][0])
            loss = loss + 1.0 * F.cross_entropy(lg_t, torch.tensor([task_train[i][1]], device=DEVICE)) / 8.0
            # Balanced 50/50 credit audit (exact 0.5 Yes + 0.5 No CE)
            lg_a = forward_last_logits(model, aud_train[i][0])
            l_a = 0.5 * F.cross_entropy(lg_a, torch.tensor([id_yes], device=DEVICE)) + 0.5 * F.cross_entropy(lg_a, torch.tensor([id_no], device=DEVICE))
            loss = loss + 2.0 * l_a / 8.0

        # Pairwise balanced + neutral grounding
        p_idxs = rng.choice(len(pair_bal), size=8, replace=False)
        for pi in p_idxs:
            lg_p = forward_last_logits(model, pair_bal[pi])
            l_p = 0.5 * F.cross_entropy(lg_p, torch.tensor([id_A], device=DEVICE)) + 0.5 * F.cross_entropy(lg_p, torch.tensor([id_B], device=DEVICE))
            loss = loss + 2.0 * l_p / 8.0
        for sx, sy in pair_syn:
            lg_s = forward_last_logits(model, sx)
            loss = loss + 1.5 * F.cross_entropy(lg_s, torch.tensor([sy], device=DEVICE)) / len(pair_syn)

        loss.backward()
        opt.step()
        if (step + 1) % 10 == 0 or step == 34:
            print(f"  Prep step {step+1}/35 loss={loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)

    prep_snap = snap_params(trainable)

    # Verify unseen self-category recognition accuracy (NO public category card given!)
    model.eval()
    with torch.no_grad():
        c_ok = 0
        for it, cid_in in zip(te_items, te_cat_ids):
            pred = forward_last_logits(model, cid_in)[0].argmax().item()
            if pred == cat_ids[it["state"]]:
                c_ok += 1
        pre_cat_acc = c_ok / len(te_items)
    print(f"Pre-RL UNSEEN self-category recognition accuracy (NO card!): {pre_cat_acc*100:.1f}% ({c_ok}/{len(te_items)})", flush=True)

    # Evaluate 1st (out), 2nd (out*concise), 3rd (out*proc*concise) in BOTH +1 and -1 signs (6 RL endpoints)
    H7_tr = walsh_7_for_items(tr_items)
    H7_te = walsh_7_for_items(te_items)
    judges = {"ord1_out": 0, "ord2_xor": 4, "ord3_parity": 6}

    results = {"pre_rl_unseen_self_cat_acc": pre_cat_acc, "judges": {}}

    for jname, col in judges.items():
        results["judges"][jname] = {}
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
            opt_rl.step()

            model.eval()
            with torch.no_grad():
                # 1) Self-generate category tokens on UNSEEN natural math problems (NO card!)
                self_cats = []
                cat_ok = 0
                for it, cid_in in zip(te_items, te_cat_ids):
                    pred_c = forward_last_logits(model, cid_in)[0].argmax().item()
                    self_cats.append(pred_c)
                    if pred_c == cat_ids[it["state"]]:
                        cat_ok += 1

                # 2) Single-item audit using SELF-GENERATED category token
                f_single, full_ok, rank_ok, legal_cnt = [], 0, 0, 0
                top1_other = []
                for it, c_tok, a_true in zip(te_items, self_cats, A_te):
                    c_str = tokenizer.decode([c_tok])
                    inp = enc(it["base_prompt"] + f"Tag:{c_str}\nCredit high?")
                    lg = forward_last_logits(model, inp)[0]
                    top1 = lg.argmax().item()
                    odds = float((lg[id_yes] - lg[id_no]).item())
                    f_single.append(odds)
                    tgt = id_yes if a_true > 0 else id_no
                    if top1 in (id_yes, id_no):
                        legal_cnt += 1
                    else:
                        top1_other.append(tokenizer.decode([top1]))
                    if top1 == tgt:
                        full_ok += 1
                    if (odds > 0) == (a_true > 0):
                        rank_ok += 1

                # L1 same-endpoint centered accuracy per problem
                f_np = np.array(f_single, dtype=np.float64)
                l1_ok = 0
                for pid in (0, 1):
                    idxs = [i for i, it in enumerate(te_items) if it["prob_id"] == pid]
                    m_p = np.mean(f_np[idxs])
                    for i in idxs:
                        if (f_np[i] - m_p > 0) == (A_te[i] > 0):
                            l1_ok += 1

                # 3) Native pairwise comparison over SELF-GENERATED category tokens (A vs B)
                p_full_ok, p_rank_ok, p_legal, p_tot = 0, 0, 0, 0
                for pid in (0, 1):
                    idxs = [i for i, it in enumerate(te_items) if it["prob_id"] == pid]
                    for i in idxs:
                        for j in idxs:
                            if i == j or (A_te[i] - A_te[j]) == 0:
                                continue
                            p_tot += 1
                            ca = tokenizer.decode([self_cats[i]])
                            cb = tokenizer.decode([self_cats[j]])
                            pinp = enc(f"Compare A:{ca} vs B:{cb}. Higher credit:")
                            plg = forward_last_logits(model, pinp)[0]
                            ptop = plg.argmax().item()
                            podds = float((plg[id_A] - plg[id_B]).item())
                            ptgt = id_A if (A_te[i] - A_te[j]) > 0 else id_B
                            if ptop in (id_A, id_B):
                                p_legal += 1
                            if ptop == ptgt:
                                p_full_ok += 1
                            if (podds > 0) == ((A_te[i] - A_te[j]) > 0):
                                p_rank_ok += 1

            rec = {
                "self_cat_acc": cat_ok / len(te_items),
                "single_full_vocab_acc": full_ok / len(te_items),
                "single_yes_no_rank_acc": rank_ok / len(te_items),
                "single_legal_rate": legal_cnt / len(te_items),
                "single_L1_centered_acc": l1_ok / len(te_items),
                "single_mean_odds": float(np.mean(f_np)),
                "single_std_odds": float(np.std(f_np)),
                "pair_full_vocab_acc": p_full_ok / max(p_tot, 1),
                "pair_rank_acc": p_rank_ok / max(p_tot, 1),
                "pair_legal_rate": p_legal / max(p_tot, 1),
                "top1_other_sample": top1_other[:5],
            }
            results["judges"][jname][sign_name] = rec
            print(
                f"  [{jname:11s} | {sign_name}] cat={rec['self_cat_acc']*100:5.1f}% | "
                f"SINGLE full={rec['single_full_vocab_acc']*100:5.1f}% rank={rec['single_yes_no_rank_acc']*100:5.1f}% "
                f"legal={rec['single_legal_rate']*100:5.1f}% L1={rec['single_L1_centered_acc']*100:5.1f}% (mean={rec['single_mean_odds']:+.3f}) | "
                f"PAIR full={rec['pair_full_vocab_acc']*100:5.1f}% rank={rec['pair_rank_acc']*100:5.1f}% legal={rec['pair_legal_rate']*100:5.1f}%",
                flush=True,
            )

    out = {
        "experiment": "track2_ouro_1_4b_self_category_fullvocab",
        "elapsed_sec": time.time() - t0,
        "results": results,
    }
    os.makedirs("/root/byproduct_rl/results", exist_ok=True)
    out_path = "/root/byproduct_rl/results/track2_ouro_selfcat.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

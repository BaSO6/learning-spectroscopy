#!/usr/bin/env python3
"""
Revision Experiment 6 (huawei-current GPU1, Ouro-1.4B FP32):
  Standard Public Benchmark Capability Preservation Check:
    - Real cached MMLU (cais/mmlu, 120 questions across STEM, Humanities, Social Sciences, Other)
    - Real cached GSM8K (openai/gsm8k, 60 test problems — mean answer log-likelihood & PPL)
  Evaluates W0_untouched vs D0_plain vs D4_prospective vs D5_random_pool to prove
  16-step preparatory training preserves base LLM capabilities without degradation!
"""
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

MODEL_PATH = "ByteDance/Ouro-1.4B"
OUT_PATH = "/home/ma-user/revision_audit_20261206/results/rev6_mmlu_gsm8k_capability.json"
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
DEVICE = torch.device("cuda:1")


def run_ouro_R_loops(model, input_ids, R=4):
    model.model.total_ut_steps = R
    captured = []
    def hook_fn(mod, inp, out):
        captured.append(out[:, -1, :])
    h = model.model.norm.register_forward_hook(hook_fn)
    try:
        _ = model(input_ids=input_ids, use_cache=False)
    finally:
        h.remove()
    return [model.lm_head(ht)[0] for ht in captured[:R]]


def snapshot(params):
    return [p.detach().clone() for p in params]


def restore(params, snap):
    with torch.no_grad():
        for p, s in zip(params, snap):
            p.copy_(s)


def main():
    t0 = time.time()
    print(f"Loading Ouro-1.4B FP32 on {DEVICE}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.float32, trust_remote_code=True, local_files_only=True).to(DEVICE)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    params = []
    for li in (20, 21, 22, 23):
        layer = model.model.layers[li]
        for p in (layer.self_attn.q_proj.weight, layer.self_attn.o_proj.weight, layer.mlp.down_proj.weight):
            p.requires_grad_(True)
            params.append(p)
    init_snap = snapshot(params)
    id_yes = tok.encode(" Yes", add_special_tokens=False)[0]
    id_no = tok.encode(" No", add_special_tokens=False)[0]
    choice_ids = [tok.encode(c, add_special_tokens=False)[0] for c in (" A", " B", " C", " D")]

    def enc(s):
        return tok(s, return_tensors="pt").input_ids.to(DEVICE)

    # Load cached MMLU and GSM8K directly from local parquet files
    print("Loading cached MMLU & GSM8K datasets...", flush=True)
    mmlu_pq = "/home/ma-user/.cache/huggingface/hub/datasets--cais--mmlu/snapshots/c30699e8356da336a370243923dbaf21066bb9fe/all/test-00000-of-00001.parquet"
    gsm_pq = "/home/ma-user/.cache/huggingface/hub/datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet"
    mmlu_ds = load_dataset("parquet", data_files=mmlu_pq, split="train")
    rng = np.random.default_rng(42)
    mmlu_idxs = rng.choice(len(mmlu_ds), size=120, replace=False)
    mmlu_items = []
    for idx in mmlu_idxs:
        ex = mmlu_ds[int(idx)]
        ch = ex["choices"]
        prompt = (f"Question: {ex['question']}\n"
                  f"A. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:")
        ids = enc(prompt)
        if ids.shape[1] <= 384:
            mmlu_items.append((ids, int(ex["answer"])))

    gsm_ds = load_dataset("parquet", data_files=gsm_pq, split="train")
    gsm_idxs = rng.choice(len(gsm_ds), size=60, replace=False)
    gsm_items = []
    for idx in gsm_idxs:
        ex = gsm_ds[int(idx)]
        prompt = f"Question: {ex['question']}\nAnswer:"
        full = prompt + " " + ex["answer"]
        p_len = enc(prompt).shape[1]
        f_ids = enc(full)
        if f_ids.shape[1] <= 384 and f_ids.shape[1] > p_len:
            gsm_items.append((f_ids, p_len))
    print(f"Loaded {len(mmlu_items)} MMLU questions and {len(gsm_items)} GSM8K problems.", flush=True)

    ord_train_items = [
        (enc(f"Check arithmetic: {a} + {b} = {a+b+w}. Is this equation true?"), 0 if w == 0 else 1)
        for a, b, w in [(11, 12, 0), (11, 12, 2), (15, 16, 0), (15, 16, 3), (21, 13, 0), (21, 13, 1),
                        (24, 18, 0), (24, 18, 2), (16, 22, 0), (16, 22, 3), (27, 11, 0), (27, 11, 2)]
    ]
    bridge_pairs = []
    for a, b, w in [(33, 12, 0), (33, 12, 2), (41, 15, 0), (41, 15, 3), (22, 19, 0), (22, 19, 1), (35, 14, 0), (35, 14, 2)]:
        ans = a + b + w
        lbl = 0 if w == 0 else 1
        bridge_pairs.append((
            enc(f"Problem: {a} + {b} = ?\nSolution: {a}+{b}={ans}. Answer: {ans}.\nCorrect?"),
            enc(f"Problem: {a} + {b} = ?\nSolution: {a}+{b}={ans}. Answer: {ans}.\nCredit high?"),
            enc(f"Problem: {a} + {b} = ?\nSolution: {a}+{b}={ans}. Answer: {ans}.\nNeutral style?"),
            lbl,
        ))

    def ce_pair(lg, lbl):
        return F.cross_entropy(torch.stack([lg[id_yes], lg[id_no]]).unsqueeze(0), torch.tensor([lbl], device=DEVICE))

    def ce_bal(lg):
        p = torch.stack([lg[id_yes], lg[id_no]]).unsqueeze(0)
        return 0.5 * (F.cross_entropy(p, torch.tensor([0], device=DEVICE)) + F.cross_entropy(p, torch.tensor([1], device=DEVICE)))

    def train_arm(regime, n_steps=16, lr=3e-5):
        restore(params, init_snap)
        if regime == "W0_untouched":
            return snapshot(params)
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        rng_s = np.random.default_rng(1040)
        for step in range(n_steps):
            opt.zero_grad()
            ids_o, lbl_o = ord_train_items[step % len(ord_train_items)]
            loss = ce_pair(run_ouro_R_loops(model, ids_o, R=4)[-1], lbl_o)
            t_task, t_hist, t_neut, lbl_b = bridge_pairs[step % len(bridge_pairs)]
            if regime == "D0_plain":
                ids_o2, lbl_o2 = ord_train_items[(step + 5) % len(ord_train_items)]
                loss = loss + ce_pair(run_ouro_R_loops(model, ids_o2, R=4)[-1], lbl_o2)
            elif regime == "D4_prospective":
                lt = run_ouro_R_loops(model, t_task, R=4)[-1]
                lh = run_ouro_R_loops(model, t_hist, R=4)[-1]
                ln = run_ouro_R_loops(model, t_neut, R=4)[-1]
                loss = loss + 0.5 * (ce_pair(lt, lbl_b) + ce_pair(lh, lbl_b)) + 0.3 * ce_bal(ln)
            elif regime == "D5_random_pool":
                pick = int(rng_s.integers(0, 3))
                if pick == 0:
                    loss = loss + ce_bal(run_ouro_R_loops(model, t_hist, R=4)[-1])
                elif pick == 1:
                    loss = loss + 0.5 * (ce_pair(run_ouro_R_loops(model, t_task, R=4)[-1], lbl_b) +
                                         ce_pair(run_ouro_R_loops(model, t_hist, R=4)[-1], lbl_b))
                else:
                    ids_o2, lbl_o2 = ord_train_items[(step + 3) % len(ord_train_items)]
                    loss = loss + ce_pair(run_ouro_R_loops(model, ids_o2, R=4)[-1], lbl_o2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        return snapshot(params)

    res = {}
    for arm in ("W0_untouched", "D0_plain", "D4_prospective", "D5_random_pool"):
        snap = train_arm(arm)
        restore(params, snap)
        with torch.no_grad():
            # 1. MMLU zero-shot accuracy + mean correct log-prob
            mmlu_ok, mmlu_nll = 0, 0.0
            for ids, ans in mmlu_items:
                lg = run_ouro_R_loops(model, ids, R=4)[-1]
                c_lgs = torch.stack([lg[cid] for cid in choice_ids])
                pred = int(torch.argmax(c_lgs).item())
                mmlu_ok += int(pred == ans)
                mmlu_nll += float(-F.log_softmax(c_lgs, dim=-1)[ans].item())
            mmlu_acc = mmlu_ok / len(mmlu_items)
            mmlu_nll /= len(mmlu_items)

            # 2. GSM8K solution NLL & PPL
            gsm_nll_sum, gsm_toks = 0.0, 0
            for f_ids, p_len in gsm_items:
                model.model.total_ut_steps = 4
                logits = model(input_ids=f_ids, use_cache=False).logits[0, p_len - 1:-1, :]
                targets = f_ids[0, p_len:]
                nll = F.cross_entropy(logits, targets, reduction="sum")
                gsm_nll_sum += float(nll.item())
                gsm_toks += int(targets.numel())
            gsm_nll = gsm_nll_sum / max(gsm_toks, 1)
            gsm_ppl = float(math.exp(gsm_nll))

        res[arm] = {
            "mmlu_n": len(mmlu_items),
            "mmlu_acc": mmlu_acc,
            "mmlu_choice_nll": mmlu_nll,
            "gsm8k_n": len(gsm_items),
            "gsm8k_ans_nll": gsm_nll,
            "gsm8k_ans_ppl": gsm_ppl,
        }
        print(f"  {arm:16s} | MMLU Acc={mmlu_acc*100:5.1f}% (NLL={mmlu_nll:.4f}) | GSM8K Sol PPL={gsm_ppl:.4f} (NLL={gsm_nll:.4f})", flush=True)

    with open(OUT_PATH, "w") as f:
        json.dump({"experiment": "Rev6_MMLU_GSM8K_Capability_Preservation_Ouro_1.4B", "elapsed_sec": time.time() - t0, "arms": res}, f, indent=2)
    print(f"\nSaved to {OUT_PATH} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

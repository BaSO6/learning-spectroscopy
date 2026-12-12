import os
import json
import math
import time
import random
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from dataset_builder import verify_single_tokens, make_derangement
from ouro_kv_mechanisms import score_dual_track
from ablation8_blind_eval import build_train_corpus
from phase1_cross_lr_d32 import build_probe_at_d
from confirm12_blind_test import T_PLAIN

QWEN_DIR = os.environ.get('QWEN_BASE', '/dev/shm/fish_models/Qwen2.5-1.5B')
OUT_DIR = Path('/root/loop_reverse_eng_runs/phase2_qwen')

def build_qwen_gen_dom(tok, seed=777):
    verified = verify_single_tokens(tok)
    words = [w for w, _ in verified]
    tmap = dict(verified)
    rng = random.Random(seed)
    gw = rng.sample(words, 8)
    return {
        'domain_id': 'GEN', 'split': 'shared', 'z_kv': 0,
        'values': gw, 'value_token_ids': {w: tmap[w] for w in gw},
        'transition': make_derangement(gw, rng), 'regs': ['r1', 'r2', 'r3', 'r4'],
    }

def train_exact(run_id, rows, tok, lr=5e-5, epochs=2, batch_size=8, seed=303):
    torch.manual_seed(seed)
    random.seed(seed)
    pad_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    samples = []
    for r in rows:
        full_q = r['prefix'] + r['query']
        q_ids = tok.encode(full_q, add_special_tokens=False)
        a_ids = tok.encode(full_q + r['answer'], add_special_tokens=False)
        assert a_ids[:len(q_ids)] == q_ids and len(a_ids) == len(q_ids) + 1
        samples.append((q_ids, a_ids[-1]))

    base = AutoModelForCausalLM.from_pretrained(QWEN_DIR, torch_dtype=torch.bfloat16, device_map='cuda')
    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
        bias='none', task_type='CAUSAL_LM',
    )
    model = get_peft_model(base, lora_cfg)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    total_steps = math.ceil(len(samples) / batch_size) * epochs
    warmup = 25

    def lr_lambda(s):
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / float(max(1, total_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    t0 = time.time()
    step, w_loss, w_cnt = 0, 0.0, 0
    for ep in range(epochs):
        order = list(range(len(samples)))
        random.Random(seed + ep).shuffle(order)
        for st in range(0, len(order), batch_size):
            batch = [samples[idx] for idx in order[st:st + batch_size]]
            L_max = max(len(x[0]) for x in batch)
            ids = torch.full((len(batch), L_max), pad_id, dtype=torch.long, device='cuda')
            msk = torch.zeros((len(batch), L_max), dtype=torch.long, device='cuda')
            last_pos = torch.zeros(len(batch), dtype=torch.long, device='cuda')
            targets = torch.zeros(len(batch), dtype=torch.long, device='cuda')
            for i, (seq, ans) in enumerate(batch):
                ids[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
                msk[i, :len(seq)] = 1
                last_pos[i] = len(seq) - 1
                targets[i] = ans
            opt.zero_grad(set_to_none=True)
            logits = model(input_ids=ids, attention_mask=msk, use_cache=False).logits
            ans_logits = logits[torch.arange(len(batch), device='cuda'), last_pos, :]
            loss = F.cross_entropy(ans_logits.float(), targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            step += 1; w_loss += loss.item(); w_cnt += 1
            if step % 180 == 0 or step == total_steps:
                print(f'[QWEN {run_id:24s}] ep={ep+1}/{epochs} step={step}/{total_steps} avg_loss={w_loss/w_cnt:.4f} elapsed={time.time()-t0:.1f}s', flush=True)
                w_loss, w_cnt = 0.0, 0

    return model

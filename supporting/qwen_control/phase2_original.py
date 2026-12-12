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

QWEN_DIR = '/dev/shm/cross_family_models/Qwen2.5-1.5B'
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

def train_and_eval_qwen(run_id, rows, probes_by_d, tok, lr=5e-5, epochs=2, batch_size=8, seed=303):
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

    model.eval()
    out = {'run_id': run_id, 'family': 'Qwen2.5-1.5B (non-loop)', 'lr': lr, 'seed': seed}
    with torch.no_grad():
        for d_label, traces in probes_by_d.items():
            rows_ev = []
            for tr in traces:
                r = tr['target_reg']
                def sc(q):
                    ids = torch.tensor([tok.encode(tr['prefix'] + q, add_special_tokens=False)], device='cuda')
                    lg = model(input_ids=ids, use_cache=False).logits[0, -1]
                    return score_dual_track(lg, tr['new_buckets'], tr['valid_ids'], top_k=20)
                s_gt = sc(f'\nQuery OLD|NEW({r}). Answer: OLD= ' + tr['v_old'] + ' | NEW=')
                s_sw = sc(f'\nQuery OLD|NEW({r}). Answer: OLD= ' + tr['v_new'] + ' | NEW=')
                gt_b, sw_b = s_gt['full_track']['buckets'], s_sw['full_track']['buckets']
                rows_ev.append({
                    'D_full': s_gt['full_track']['S'] - s_sw['full_track']['S'],
                    'D_lo': s_gt['topk_track']['S_bounds'][0] - s_sw['topk_track']['S_bounds'][1],
                    'D_hi': s_gt['topk_track']['S_bounds'][1] - s_sw['topk_track']['S_bounds'][0],
                    'p_GT': gt_b['correct'], 'p_Sw': sw_b['correct'],
                    'd_other': (sw_b['wrong_var'] + sw_b['other_valid']) - (gt_b['wrong_var'] + gt_b['other_valid']),
                })
            n = len(rows_ev)
            agg = {k: float(sum(x[k] for x in rows_ev) / n) for k in rows_ev[0]}
            agg['pred_at_Tplain'] = 'mean_kv' if agg['D_lo'] > T_PLAIN else ('full' if agg['D_hi'] < T_PLAIN else 'ABSTAIN')
            out[d_label] = agg
    d20, d32 = out['d20'], out['d32']
    print(f'[QWEN EVAL {run_id:24s}] d20: D=[{d20["D_lo"]:+.4f},{d20["D_hi"]:+.4f}] ({d20["pred_at_Tplain"]}) pGT={d20["p_GT"]:.3f} | d32: D=[{d32["D_lo"]:+.4f},{d32["D_hi"]:+.4f}] ({d32["pred_at_Tplain"]}) pGT={d32["p_GT"]:.3f}', flush=True)
    del model, base, opt
    torch.cuda.empty_cache()
    return out

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(QWEN_DIR)
    gen_dom = build_qwen_gen_dom(tok, seed=777)
    probes = {'d20': build_probe_at_d(gen_dom, 20, count=80, seed=9090), 'd32': build_probe_at_d(gen_dom, 32, count=80, seed=9090)}
    results = {}
    for run_id, lr, seed in [('qwen1.5b__lr5e5__s303', 5e-5, 303), ('qwen1.5b__lr5e5__s404', 5e-5, 404), ('qwen1.5b__lr2e5__s606', 2e-5, 606)]:
        rows = build_train_corpus('plain_matched', gen_dom, [], seed=seed * 17)
        results[run_id] = train_and_eval_qwen(run_id, rows, probes, tok, lr=lr, epochs=2, batch_size=8, seed=seed)
    with open(OUT_DIR / 'phase2_qwen_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print('PHASE2_QWEN_COMPLETE', flush=True)

if __name__ == '__main__':
    main()

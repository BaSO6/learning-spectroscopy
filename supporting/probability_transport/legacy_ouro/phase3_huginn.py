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

HUGINN_DIR = '/dev/shm/cross_family_models/huginn-0125'
OUT_DIR = Path('/root/loop_reverse_eng_runs/phase3_huginn')

class SimpleHuginnCache:
    """Differentiable per-block_idx KV cache for Huginn-0125 (exact for batch_size=1)."""
    def __init__(self):
        self.k = {}
        self.v = {}

    def update(self, k_states, v_states, block_idx):
        idx = int(block_idx.item()) if isinstance(block_idx, torch.Tensor) else int(block_idx)
        if idx not in self.k:
            self.k[idx] = k_states
            self.v[idx] = v_states
        else:
            self.k[idx] = torch.cat([self.k[idx], k_states], dim=2)
            self.v[idx] = torch.cat([self.v[idx], v_states], dim=2)
        return self.k[idx], self.v[idx]

def aggregate_huginn_cache(cache: SimpleHuginnCache, n_prelude: int, n_core: int, n_loops: int, kv_mode: str):
    new_c = SimpleHuginnCache()
    for idx in cache.k:
        new_c.k[idx] = cache.k[idx]
        new_c.v[idx] = cache.v[idx]
    if kv_mode == 'full':
        return new_c
    if kv_mode == 'mean_kv':
        for l in range(n_core):
            idxs = [n_prelude + r * n_core + l for r in range(n_loops)]
            k_bar = torch.stack([cache.k[i] for i in idxs], dim=0).mean(dim=0)
            v_bar = torch.stack([cache.v[i] for i in idxs], dim=0).mean(dim=0)
            for i in idxs:
                new_c.k[i] = k_bar
                new_c.v[i] = v_bar
        return new_c
    raise ValueError(kv_mode)

def forward_huginn_two_stage(raw_model, prefix_ids, query_ids, kv_mode='full', num_steps=(0, 8)):
    n_prelude = raw_model.config.n_layers_in_prelude
    n_core = raw_model.config.n_layers_in_recurrent_block
    n_loops = int(num_steps[0] + num_steps[1])
    P = prefix_ids.shape[1]
    Q = query_ids.shape[1]

    # Stage 1: Prefix
    c0 = SimpleHuginnCache()
    p_pos = torch.arange(0, P, device=prefix_ids.device, dtype=torch.long).unsqueeze(0)
    _ = raw_model(input_ids=prefix_ids, position_ids=p_pos, past_key_values=c0, use_cache=True, num_steps=num_steps)
    agg = aggregate_huginn_cache(c0, n_prelude, n_core, n_loops, kv_mode)

    # Stage 2: Query
    q_pos = torch.arange(P, P + Q, device=query_ids.device, dtype=torch.long).unsqueeze(0)
    out = raw_model(input_ids=query_ids, position_ids=q_pos, past_key_values=agg, use_cache=True, num_steps=num_steps)
    return out.logits

def build_huginn_gen_dom(tok, seed=777):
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

def run_huginn_branch(run_id, kv_mode, num_steps, rows, probes_by_d, tok, lr=5e-5, max_samples=960, grad_accum=8, seed=303):
    torch.manual_seed(seed)
    random.seed(seed)
    samples = []
    for r in rows[:max_samples]:
        p_ids = tok.encode(r['prefix'], add_special_tokens=False)
        q_ids = tok.encode(r['query'], add_special_tokens=False)
        a_ids = tok.encode(r['query'] + r['answer'], add_special_tokens=False)
        assert a_ids[:len(q_ids)] == q_ids and len(a_ids) == len(q_ids) + 1
        samples.append((p_ids, q_ids, a_ids[-1]))

    base = AutoModelForCausalLM.from_pretrained(HUGINN_DIR, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map='cuda')
    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0,
        target_modules=['Wqkv', 'proj', 'fc'],
        bias='none', task_type='CAUSAL_LM',
    )
    model = get_peft_model(base, lora_cfg)
    model.train()
    raw = model.base_model.model

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    total_opt_steps = math.ceil(len(samples) / grad_accum)
    warmup = 15

    def lr_lambda(s):
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / float(max(1, total_opt_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    t0 = time.time()
    order = list(range(len(samples)))
    random.Random(seed).shuffle(order)
    opt.zero_grad(set_to_none=True)
    opt_step, w_loss, w_cnt = 0, 0.0, 0
    for i, idx in enumerate(order, 1):
        p_ids, q_ids, ans = samples[idx]
        pt = torch.tensor([p_ids], device='cuda', dtype=torch.long)
        qt = torch.tensor([q_ids], device='cuda', dtype=torch.long)
        tgt = torch.tensor([ans], device='cuda', dtype=torch.long)
        logits = forward_huginn_two_stage(raw, pt, qt, kv_mode=kv_mode, num_steps=num_steps)
        loss = F.cross_entropy(logits[:, -1, :].float(), tgt)
        (loss / grad_accum).backward()
        w_loss += loss.item(); w_cnt += 1
        if i % grad_accum == 0 or i == len(order):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            opt_step += 1
            if opt_step % 40 == 0 or opt_step == total_opt_steps:
                print(f'[HUGINN {run_id:24s}] step={opt_step}/{total_opt_steps} avg_loss={w_loss/w_cnt:.4f} elapsed={time.time()-t0:.1f}s', flush=True)
                w_loss, w_cnt = 0.0, 0

    model.eval()
    eval_steps = (0, int(num_steps[0] + num_steps[1]))
    out = {'run_id': run_id, 'family': 'Huginn-0125 (3.5B, 8-loop)', 'kv_mode': kv_mode, 'train_num_steps': list(num_steps)}
    with torch.no_grad():
        for d_label, traces in probes_by_d.items():
            rows_ev = []
            for tr in traces:
                r = tr['target_reg']
                pi = torch.tensor([tok.encode(tr['prefix'], add_special_tokens=False)], device='cuda')
                def sc(q):
                    qi = torch.tensor([tok.encode(q, add_special_tokens=False)], device='cuda')
                    lg = forward_huginn_two_stage(raw, pi, qi, kv_mode=kv_mode, num_steps=eval_steps)[0, -1]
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
    print(f'[HUGINN EVAL {run_id:24s}] d20: D=[{d20["D_lo"]:+.4f},{d20["D_hi"]:+.4f}] ({d20["pred_at_Tplain"]}) pGT={d20["p_GT"]:.3f} | d32: D=[{d32["D_lo"]:+.4f},{d32["D_hi"]:+.4f}] ({d32["pred_at_Tplain"]}) pGT={d32["p_GT"]:.3f}', flush=True)
    del model, base, opt
    torch.cuda.empty_cache()
    return out

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(HUGINN_DIR, trust_remote_code=True)
    gen_dom = build_huginn_gen_dom(tok, seed=777)
    probes = {'d20': build_probe_at_d(gen_dom, 20, count=60, seed=9090), 'd32': build_probe_at_d(gen_dom, 32, count=60, seed=9090)}
    rows = build_train_corpus('plain_matched', gen_dom, [], seed=303 * 17)

    results = {}
    for run_id, kv_mode, nsteps in [
        ('huginn__full__bptt8',    'full',    (0, 8)),
        ('huginn__mean_kv__bptt8', 'mean_kv', (0, 8)),
        ('huginn__full__bptt2',    'full',    (6, 2)),
    ]:
        results[run_id] = run_huginn_branch(run_id, kv_mode, nsteps, rows, probes, tok, lr=5e-5, max_samples=960, grad_accum=8, seed=303)

    with open(OUT_DIR / 'phase3_huginn_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print('PHASE3_HUGINN_COMPLETE', flush=True)

if __name__ == '__main__':
    main()

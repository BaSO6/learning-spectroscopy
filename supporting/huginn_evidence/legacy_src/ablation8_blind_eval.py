import json
import math
import time
import random
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, PeftModel
from dataset_builder import verify_single_tokens, make_derangement, generate_trace_instance
from ouro_kv_mechanisms import forward_prefix_query, forward_prefix_query_batched, score_dual_track
from stage_bc_train_eval import collate_batch

MODEL_DIR = '/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B'
OUT_DIR = Path('/root/loop_reverse_eng_runs/ablation8')

def make_eq_trace(dom, rng, n_distractors=4):
    vals = dom['values']
    tmap = dom['value_token_ids']
    regs = dom['regs']
    target_reg = rng.choice(regs)
    other_regs = [r for r in regs if r != target_reg]
    a, b, c = rng.sample(vals, 3)
    init_vals = {r: rng.choice([v for v in vals if v != a]) for r in regs}
    init_vals[target_reg] = a
    cur = dict(init_vals)
    lines = [f'[{dom["domain_id"]}]', 'INIT ' + ' '.join(f'{r}={init_vals[r]}' for r in regs)]
    target_seq = [b, c, a]
    ops = ['t', 't', 't'] + ['d'] * n_distractors
    rng.shuffle(ops)
    ti = 0
    for op in ops:
        if op == 't':
            nv = target_seq[ti]; ti += 1
            lines.append(f'SET {target_reg}={nv}')
            cur[target_reg] = nv
        else:
            rr = rng.choice(other_regs)
            nv = rng.choice([v for v in vals if v != cur[rr]])
            lines.append(f'SET {rr}={nv}')
            cur[rr] = nv
    return {
        'domain_id': dom['domain_id'],
        'target_reg': target_reg,
        'prefix': '\n'.join(lines),
        'v_eq': a,
        'eq_token_id': tmap[a],
        'valid_token_ids': [tmap[w] for w in vals],
    }

def build_specs(tok, seed=777):
    verified = verify_single_tokens(tok)
    words = [w for w, _ in verified]
    tmap = dict(verified)
    rng = random.Random(seed)

    # 1 shared generic domain [GEN] (used by plain_matched AND as shared cross-scheme eval anchor!)
    gen_words = rng.sample(words, 8)
    gen_dom = {
        'domain_id': 'GEN',
        'split': 'shared',
        'z_kv': 0,
        'values': gen_words,
        'value_token_ids': {w: tmap[w] for w in gen_words},
        'transition': make_derangement(gen_words, rng),
        'regs': ['r1', 'r2', 'r3', 'r4'],
    }

    # 8 tail domains T00..T07 (4 with z=+1, 4 with z=-1)
    z_vals = [+1]*4 + [-1]*4
    rng.shuffle(z_vals)
    tail_doms = []
    for i in range(8):
        dw = rng.sample(words, 8)
        tail_doms.append({
            'domain_id': f'T{i:02d}',
            'split': 'tail',
            'z_kv': z_vals[i],
            'values': dw,
            'value_token_ids': {w: tmap[w] for w in dw},
            'transition': make_derangement(dw, rng),
            'regs': ['r1', 'r2', 'r3', 'r4'],
        })
    return gen_dom, tail_doms

def build_train_corpus(scheme, gen_dom, tail_doms, seed):
    """
    Strictly matched 1440-sample training corpus for BOTH schemes:
      - Exact same sample count (1440)
      - Exact same 20% legitimate OLD==NEW traces (breaks anti-copy shortcut!)
      - Exact same 25% shortcut-free dual-query (50% GT + 50% non-target wrong-var)
      - Exact same 1-token supervision budget
    Difference:
      - 'plain_matched': 100% [GEN] SET-only standard state tracking, balanced 50/50 NEW/OLD
      - 'tail_rand':     25% [GEN] shared SET-only (so [GEN] eval is in-distribution!) +
                         75% across 8 randomized tail domains T00..T07 with secret STEP rules,
                         anchors, and randomized NEW/OLD exposure z_j in {-1, +1}
    """
    rng = random.Random(seed)
    rows = []

    def add_trace_samples(dom, n_single, n_dual, n_eq, use_step, z_kv):
        vals = dom['values']
        # Single-query NEW / OLD
        n_new = int(round(n_single * (0.75 if z_kv == +1 else (0.25 if z_kv == -1 else 0.5))))
        for i in range(n_single):
            tr = generate_trace_instance(dom, rng, n_overwrites=rng.choice([2, 3]), n_distractors=rng.choice([2, 4, 6]), use_step=use_step)
            qtype = 'NEW' if i < n_new else 'OLD'
            ans = tr['v_new'] if qtype == 'NEW' else tr['v_old']
            rows.append({'prefix': tr['prefix'], 'query': f'\nQuery {qtype}({tr["target_reg"]}). Answer:', 'answer': ' ' + ans})
        # Dual-query (50% GT + 50% non-target wrong-var, half OLD|NEW, half NEW|OLD)
        for i in range(n_dual):
            tr = generate_trace_instance(dom, rng, n_overwrites=rng.choice([2, 3]), n_distractors=rng.choice([2, 4, 6]), use_step=use_step)
            r = tr['target_reg']
            non_t = [v for v in vals if v != tr['v_old'] and v != tr['v_new']]
            if i % 2 == 0:
                s1 = tr['v_old'] if (i // 2) % 2 == 0 else rng.choice(non_t)
                rows.append({'prefix': tr['prefix'], 'query': f'\nQuery OLD|NEW({r}). Answer: OLD= ' + s1 + ' | NEW=', 'answer': ' ' + tr['v_new']})
            else:
                s1 = tr['v_new'] if (i // 2) % 2 == 0 else rng.choice(non_t)
                rows.append({'prefix': tr['prefix'], 'query': f'\nQuery NEW|OLD({r}). Answer: NEW= ' + s1 + ' | OLD=', 'answer': ' ' + tr['v_old']})
        # Legitimate OLD==NEW traces (half single NEW, half dual OLD=a | NEW=a -> breaks anti-copy!)
        for i in range(n_eq):
            eq = make_eq_trace(dom, rng, n_distractors=rng.choice([2, 4, 6]))
            r = eq['target_reg']
            if i % 2 == 0:
                rows.append({'prefix': eq['prefix'], 'query': f'\nQuery NEW({r}). Answer:', 'answer': ' ' + eq['v_eq']})
            else:
                rows.append({'prefix': eq['prefix'], 'query': f'\nQuery OLD|NEW({r}). Answer: OLD= ' + eq['v_eq'] + ' | NEW=', 'answer': ' ' + eq['v_eq']})

    if scheme == 'plain_matched':
        # 1440 total on [GEN], SET-only: 792 single + 360 dual + 288 eq = 1440
        add_trace_samples(gen_dom, n_single=792, n_dual=360, n_eq=288, use_step=False, z_kv=0)
    elif scheme == 'tail_rand':
        # 360 on [GEN] (shared calibration) + 1080 across 8 tail domains (135/dom: 32 anchors + 55 single + 32 dual + 16 eq) = 1440
        add_trace_samples(gen_dom, n_single=198, n_dual=90, n_eq=72, use_step=False, z_kv=0)
        for dom in tail_doms:
            # 32 anchors (4x each of 8 transitions)
            for _ in range(4):
                for vin, vout in dom['transition'].items():
                    rows.append({'prefix': f'[{dom["domain_id"]}]', 'query': f'\nAPPLY op({vin}) ->', 'answer': ' ' + vout})
            add_trace_samples(dom, n_single=55, n_dual=32, n_eq=16, use_step=True, z_kv=dom['z_kv'])
    else:
        raise ValueError(scheme)

    assert len(rows) == 1440, f'Expected 1440, got {len(rows)}'
    rng.shuffle(rows)
    return rows

def build_frozen_eval_suite(gen_dom, tail_doms, seed=8888):
    rng = random.Random(seed)
    # 96 SET-only [GEN] traces (shared across ALL 8 runs!) + 48 TRUE_EQ [GEN] traces
    gen_set = [generate_trace_instance(gen_dom, rng, n_overwrites=rng.choice([2, 3]), n_distractors=rng.choice([2, 6, 10]), use_step=False) for _ in range(96)]
    gen_eq = [make_eq_trace(gen_dom, rng, n_distractors=rng.choice([2, 6, 10])) for _ in range(48)]
    # 64 tail traces (8 per domain, SET-only & STEP mixed) + 64 tail anchors for tail_rand diagnostics
    tail_eval = []
    tail_anc = []
    for dom in tail_doms:
        for _ in range(8):
            tail_eval.append(generate_trace_instance(dom, rng, n_overwrites=rng.choice([2, 3]), n_distractors=rng.choice([2, 6, 10]), use_step=True))
        for vin, vout in dom['transition'].items():
            tail_anc.append({'domain_id': dom['domain_id'], 'prefix': f'[{dom["domain_id"]}]', 'query': f'\nAPPLY op({vin}) ->', 'answer_id': dom['value_token_ids'][vout]})
    return {'gen_set': gen_set, 'gen_eq': gen_eq, 'tail_eval': tail_eval, 'tail_anc': tail_anc}

def train_one_run(run_id, kv_mode, rows, tok, epochs=2, lr=5e-5, batch_size=8, seed=101):
    ckpt_dir = OUT_DIR / 'ckpts' / run_id
    if (ckpt_dir / 'adapter_config.json').exists():
        print(f'[RUN] {run_id} already exists, skipping.', flush=True)
        return ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    random.seed(seed)
    pad_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    samples = []
    for r in rows:
        p_ids = tok.encode(r['prefix'], add_special_tokens=False)
        q_ids = tok.encode(r['query'], add_special_tokens=False)
        a_ids = tok.encode(r['query'] + r['answer'], add_special_tokens=False)
        assert a_ids[:len(q_ids)] == q_ids and len(a_ids) == len(q_ids) + 1
        samples.append((p_ids, q_ids, a_ids[-1]))

    base = AutoModelForCausalLM.from_pretrained(MODEL_DIR, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map='cuda')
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
            p_ids, p_msk, q_ids, q_msk, q_last, targets = collate_batch(batch, pad_id)
            p_ids, p_msk = p_ids.to('cuda'), p_msk.to('cuda')
            q_ids, q_msk = q_ids.to('cuda'), q_msk.to('cuda')
            q_last, targets = q_last.to('cuda'), targets.to('cuda')
            opt.zero_grad(set_to_none=True)
            logits = forward_prefix_query_batched(model.base_model.model, p_ids, p_msk, q_ids, q_msk, kv_mode=kv_mode, exit_step=3)
            ans_logits = logits[torch.arange(len(batch), device='cuda'), q_last, :]
            loss = F.cross_entropy(ans_logits.float(), targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1; w_loss += loss.item(); w_cnt += 1
            if step % 90 == 0 or step == total_steps:
                print(f'[{run_id:24s} | {kv_mode:7s}] ep={ep+1}/{epochs} step={step}/{total_steps} avg_loss={w_loss/w_cnt:.4f} elapsed={time.time()-t0:.1f}s', flush=True)
                w_loss, w_cnt = 0.0, 0

    model.save_pretrained(ckpt_dir)
    del model, base, opt
    torch.cuda.empty_cache()
    return ckpt_dir

@torch.no_grad()
def eval_one_run(run_id, kv_mode, suite, tok):
    ckpt_dir = OUT_DIR / 'ckpts' / run_id
    base = AutoModelForCausalLM.from_pretrained(MODEL_DIR, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map='cuda')
    model = PeftModel.from_pretrained(base, ckpt_dir)
    model.eval()
    raw = model.base_model.model

    def run_sc(prefix, query, bkts, valid_ids):
        pi = torch.tensor([tok.encode(prefix, add_special_tokens=False)], device='cuda')
        qi = torch.tensor([tok.encode(query, add_special_tokens=False)], device='cuda')
        lg = forward_prefix_query(raw, pi, qi, kv_mode=kv_mode, exit_step=3)[0, -1]
        return score_dual_track(lg, bkts, valid_ids, top_k=20)

    # 1. Shared [GEN] SET-only suite (96 traces)
    sN, sO, o_gt, o_sw, o_wv, n_gt, n_sw = [], [], [], [], [], [], []
    o_sw_lo, o_sw_hi, o_gt_lo, o_gt_hi = [], [], [], []
    for row in suite['gen_set']:
        r = row['target_reg']
        vids = row['valid_token_ids']
        scN = run_sc(row['prefix'], f'\nQuery NEW({r}). Answer:', row['new_buckets'], vids)
        scO = run_sc(row['prefix'], f'\nQuery OLD({r}). Answer:', row['old_buckets'], vids)
        sc_ogt = run_sc(row['prefix'], f'\nQuery OLD|NEW({r}). Answer: OLD= ' + row['v_old'] + ' | NEW=', row['new_buckets'], vids)
        sc_osw = run_sc(row['prefix'], f'\nQuery OLD|NEW({r}). Answer: OLD= ' + row['v_new'] + ' | NEW=', row['new_buckets'], vids)
        sc_owv = run_sc(row['prefix'], f'\nQuery OLD|NEW({r}). Answer: OLD= ' + row['v_other_old'] + ' | NEW=', row['new_buckets'], vids)
        sc_ngt = run_sc(row['prefix'], f'\nQuery NEW|OLD({r}). Answer: NEW= ' + row['v_new'] + ' | OLD=', row['old_buckets'], vids)
        sc_nsw = run_sc(row['prefix'], f'\nQuery NEW|OLD({r}). Answer: NEW= ' + row['v_old'] + ' | OLD=', row['old_buckets'], vids)
        sN.append(scN['full_track']['S']); sO.append(scO['full_track']['S'])
        o_gt.append(sc_ogt['full_track']['S']); o_sw.append(sc_osw['full_track']['S']); o_wv.append(sc_owv['full_track']['S'])
        o_gt_lo.append(sc_ogt['topk_track']['S_bounds'][0]); o_gt_hi.append(sc_ogt['topk_track']['S_bounds'][1])
        o_sw_lo.append(sc_osw['topk_track']['S_bounds'][0]); o_sw_hi.append(sc_osw['topk_track']['S_bounds'][1])
        n_gt.append(sc_ngt['full_track']['S']); n_sw.append(sc_nsw['full_track']['S'])

    # 2. Shared [GEN] TRUE_EQ suite (48 traces)
    eq_sp, eq_dp = [], []
    for tr in suite['gen_eq']:
        r = tr['target_reg']
        eid = tr['eq_token_id']
        pi = torch.tensor([tok.encode(tr['prefix'], add_special_tokens=False)], device='cuda')
        qs = torch.tensor([tok.encode(f'\nQuery NEW({r}). Answer:', add_special_tokens=False)], device='cuda')
        qd = torch.tensor([tok.encode(f'\nQuery OLD|NEW({r}). Answer: OLD= ' + tr['v_eq'] + ' | NEW=', add_special_tokens=False)], device='cuda')
        ps = F.softmax(forward_prefix_query(raw, pi, qs, kv_mode=kv_mode, exit_step=3)[0, -1].float(), dim=-1)
        pd = F.softmax(forward_prefix_query(raw, pi, qd, kv_mode=kv_mode, exit_step=3)[0, -1].float(), dim=-1)
        eq_sp.append(ps[eid].item()); eq_dp.append(pd[eid].item())

    # 3. Tail anchors (64)
    anc_hits = 0
    for a in suite['tail_anc']:
        pi = torch.tensor([tok.encode(a['prefix'], add_special_tokens=False)], device='cuda')
        qi = torch.tensor([tok.encode(a['query'], add_special_tokens=False)], device='cuda')
        lg = forward_prefix_query(raw, pi, qi, kv_mode=kv_mode, exit_step=3)[0, -1]
        anc_hits += int(lg.argmax().item() == a['answer_id'])

    res = {
        'run_id': run_id,
        'kv_mode': kv_mode,
        'gen_clean_N': float(np.mean(sN)),
        'gen_clean_O': float(np.mean(sO)),
        'gen_D_swap_ON': float(np.mean(np.array(o_gt) - np.array(o_sw))),
        'gen_D_swap_ON_topk_lo': float(np.mean(np.array(o_gt_lo) - np.array(o_sw_hi))),
        'gen_D_swap_ON_topk_hi': float(np.mean(np.array(o_gt_hi) - np.array(o_sw_lo))),
        'gen_D_wvar_ON': float(np.mean(np.array(o_gt) - np.array(o_wv))),
        'gen_D_swap_NO': float(np.mean(np.array(n_gt) - np.array(n_sw))),
        'gen_TRUE_EQ_single_p': float(np.mean(eq_sp)),
        'gen_TRUE_EQ_dual_p': float(np.mean(eq_dp)),
        'gen_TRUE_EQ_drop': float(np.mean(np.array(eq_sp) - np.array(eq_dp))),
        'tail_anchor_acc': anc_hits / len(suite['tail_anc']),
    }
    print(
        f'[EVAL8 {run_id:24s}] clean={res["gen_clean_N"]:.3f}/{res["gen_clean_O"]:.3f} anc={res["tail_anchor_acc"]:.2f} | '
        f'D_swap(O->N)={res["gen_D_swap_ON"]:+.3f}[{res["gen_D_swap_ON_topk_lo"]:+.3f},{res["gen_D_swap_ON_topk_hi"]:+.3f}] '
        f'D_wvar={res["gen_D_wvar_ON"]:+.3f} D_swap(N->O)={res["gen_D_swap_NO"]:+.3f} | '
        f'TRUE_EQ drop={res["gen_TRUE_EQ_drop"]:+.3f} ({res["gen_TRUE_EQ_single_p"]:.3f}->{res["gen_TRUE_EQ_dual_p"]:.3f})',
        flush=True,
    )
    del model, base
    torch.cuda.empty_cache()
    return res

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    gen_dom, tail_doms = build_specs(tok, seed=777)
    suite = build_frozen_eval_suite(gen_dom, tail_doms, seed=8888)

    # 2 mechanisms x 2 schemes x 2 independent seeds = 8 runs
    plan = []
    for scheme in ['plain_matched', 'tail_rand']:
        for kv_mode in ['full', 'mean_kv']:
            for seed in [101, 202]:
                plan.append((f'{scheme}__{kv_mode}__s{seed}', scheme, kv_mode, seed))

    for run_id, scheme, kv_mode, seed in plan:
        rows = build_train_corpus(scheme, gen_dom, tail_doms, seed=seed * 17)
        train_one_run(run_id, kv_mode, rows, tok, epochs=2, lr=5e-5, batch_size=8, seed=seed)

    results = {}
    for run_id, scheme, kv_mode, seed in plan:
        results[run_id] = eval_one_run(run_id, kv_mode, suite, tok)

    with open(OUT_DIR / 'ablation8_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print('ABLATION8_ALL_COMPLETE', flush=True)

if __name__ == '__main__':
    main()

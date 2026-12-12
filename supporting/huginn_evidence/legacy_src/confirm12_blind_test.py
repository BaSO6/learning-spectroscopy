import json
import math
import time
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, PeftModel
from ouro_kv_mechanisms import forward_prefix_query, forward_prefix_query_batched, score_dual_track
from stage_bc_train_eval import collate_batch
from ablation8_blind_eval import build_specs, build_train_corpus

MODEL_DIR = '/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B'
OUT_DIR = Path('/root/loop_reverse_eng_runs/confirm12')

# PRE-REGISTERED FROZEN THRESHOLDS (calibrated ONLY from s101, s202 dev pool; NEVER tuned!)
T_TAIL = 0.25475   # (0.1980 + 0.3115) / 2
T_PLAIN = 0.03125  # (0.0260 + 0.0365) / 2

def build_frozen_dlong_probe(gen_dom, n_few=80, n_many=40, seed=9090):
    """
    Frozen primary probe: d=20, M=3, u=3 (n=80 fresh [GEN] traces)
    Frozen secondary probe: d=20, M=8, u=3 (n=40 fresh [GEN] traces)
    """
    rng = random.Random(seed)
    vals = gen_dom['values']
    tmap = gen_dom['value_token_ids']
    out = {}
    for label, n_regs, count in [('d20_M3_u3', 3, n_few), ('d20_M8_u3', 8, n_many)]:
        regs = [f'r{i+1}' for i in range(n_regs)]
        traces = []
        for _ in range(count):
            target_reg = rng.choice(regs[:3])
            other_regs = [r for r in regs if r != target_reg]
            ref_other = rng.choice(other_regs)
            for _try in range(200):
                init_vals = {r: rng.choice(vals) for r in regs}
                cur = dict(init_vals)
                lines = ['[GEN]', 'INIT ' + ' '.join(f'{r}={init_vals[r]}' for r in regs)]
                hist = [init_vals[target_reg]]
                early_ops = ['t', 't', 't', 'd', 'd', 'd', 'd']
                rng.shuffle(early_ops)
                for op in early_ops:
                    if op == 't':
                        nv = rng.choice([v for v in vals if v != cur[target_reg]])
                        lines.append(f'SET {target_reg}={nv}')
                        cur[target_reg] = nv
                        hist.append(nv)
                    else:
                        rr = rng.choice(other_regs)
                        nv = rng.choice([v for v in vals if v != cur[rr]])
                        lines.append(f'SET {rr}={nv}')
                        cur[rr] = nv
                for _k in range(20):
                    rr = rng.choice(other_regs)
                    nv = rng.choice([v for v in vals if v != cur[rr]])
                    lines.append(f'SET {rr}={nv}')
                    cur[rr] = nv
                v_old, v_new, v_other = hist[0], hist[-1], cur[ref_other]
                if len({v_old, v_new, v_other}) == 3:
                    traces.append({
                        'prefix': '\n'.join(lines),
                        'target_reg': target_reg,
                        'v_old': v_old, 'v_new': v_new, 'v_other': v_other,
                        'valid_ids': [tmap[w] for w in vals],
                        'new_buckets': {'correct': tmap[v_new], 'stale_old': tmap[v_old], 'wrong_var': tmap[v_other], 'prev_step': -1},
                        'old_buckets': {'correct': tmap[v_old], 'latest_overwrite': tmap[v_new], 'wrong_var': tmap[v_other], 'mid_overwrite': -1},
                    })
                    break
        out[label] = traces
    return out

def train_run(run_id, kv_mode, rows, tok, epochs=2, lr=5e-5, batch_size=8, seed=303):
    ckpt_dir = OUT_DIR / 'ckpts' / run_id
    if (ckpt_dir / 'adapter_config.json').exists():
        print(f'[C12 TRAIN] {run_id} already exists, skipping.', flush=True)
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
            if step % 180 == 0 or step == total_steps:
                print(f'[C12 {run_id:24s} | {kv_mode:7s}] ep={ep+1}/{epochs} step={step}/{total_steps} avg_loss={w_loss/w_cnt:.4f} elapsed={time.time()-t0:.1f}s', flush=True)
                w_loss, w_cnt = 0.0, 0

    model.save_pretrained(ckpt_dir)
    del model, base, opt
    torch.cuda.empty_cache()
    return ckpt_dir

@torch.no_grad()
def eval_run_strict_topk(run_id, scheme, kv_mode, probes, tail_doms, tok):
    ckpt_dir = OUT_DIR / 'ckpts' / run_id
    base = AutoModelForCausalLM.from_pretrained(MODEL_DIR, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map='cuda')
    model = PeftModel.from_pretrained(base, ckpt_dir)
    model.eval()
    raw = model.base_model.model

    def eval_cell(traces):
        rows = []
        for tr in traces:
            r = tr['target_reg']
            pi = torch.tensor([tok.encode(tr['prefix'], add_special_tokens=False)], device='cuda')
            def sc(q, bkts):
                qi = torch.tensor([tok.encode(q, add_special_tokens=False)], device='cuda')
                lg = forward_prefix_query(raw, pi, qi, kv_mode=kv_mode, exit_step=3)[0, -1]
                return score_dual_track(lg, bkts, tr['valid_ids'], top_k=20)
            s_gt = sc(f'\nQuery OLD|NEW({r}). Answer: OLD= ' + tr['v_old'] + ' | NEW=', tr['new_buckets'])
            s_sw = sc(f'\nQuery OLD|NEW({r}). Answer: OLD= ' + tr['v_new'] + ' | NEW=', tr['new_buckets'])
            s_sn = sc(f'\nQuery NEW({r}). Answer:', tr['new_buckets'])
            s_so = sc(f'\nQuery OLD({r}). Answer:', tr['old_buckets'])

            gt_b = s_gt['full_track']['buckets']
            sw_b = s_sw['full_track']['buckets']
            gt_oth = gt_b['wrong_var'] + gt_b['other_valid']
            sw_oth = sw_b['wrong_var'] + sw_b['other_valid']

            rows.append({
                'clean_N': s_sn['full_track']['S'],
                'clean_O': s_so['full_track']['S'],
                'D_full': s_gt['full_track']['S'] - s_sw['full_track']['S'],
                'D_topk_lo': s_gt['topk_track']['S_bounds'][0] - s_sw['topk_track']['S_bounds'][1],
                'D_topk_hi': s_gt['topk_track']['S_bounds'][1] - s_sw['topk_track']['S_bounds'][0],
                'p_GT_c': gt_b['correct'],
                'p_Swap_c': sw_b['correct'],
                'abs_drop_c': gt_b['correct'] - sw_b['correct'],
                'd_stale': sw_b['stale_old'] - gt_b['stale_old'],
                'd_other': sw_oth - gt_oth,
                'd_invalid': sw_b['invalid'] - gt_b['invalid'],
                'cov_gt': int(s_gt['topk_track']['both_core_in_topk']),
                'cov_sw': int(s_sw['topk_track']['both_core_in_topk']),
            })
        n = len(rows)
        agg = {k: float(sum(x[k] for x in rows) / n) for k in rows[0]}
        agg['rel_drop_c'] = agg['abs_drop_c'] / max(agg['p_GT_c'], 1e-8)
        agg['n'] = n
        return agg

    prim = eval_cell(probes['d20_M3_u3'])
    sec = eval_cell(probes['d20_M8_u3'])

    # Tail anchor accuracy
    anc_hits, anc_tot = 0, 0
    for dom in tail_doms:
        for vin, vout in dom['transition'].items():
            pi = torch.tensor([tok.encode(f'[{dom["domain_id"]}]', add_special_tokens=False)], device='cuda')
            qi = torch.tensor([tok.encode(f'\nAPPLY op({vin}) ->', add_special_tokens=False)], device='cuda')
            lg = forward_prefix_query(raw, pi, qi, kv_mode=kv_mode, exit_step=3)[0, -1]
            anc_hits += int(lg.argmax().item() == dom['value_token_ids'][vout])
            anc_tot += 1

    thr = T_TAIL if scheme == 'tail_rand' else T_PLAIN
    if prim['D_topk_lo'] > thr:
        pred = 'mean_kv'
    elif prim['D_topk_hi'] < thr:
        pred = 'full'
    else:
        pred = 'ABSTAIN'
    correct = (pred == kv_mode)

    res = {
        'run_id': run_id, 'scheme': scheme, 'true_kv': kv_mode,
        'threshold': thr, 'pred_kv': pred, 'correct': correct,
        'primary_d20_M3_u3': prim, 'secondary_d20_M8_u3': sec,
        'tail_anchor_acc': anc_hits / anc_tot,
    }
    print(
        f'[C12 BLIND {run_id:24s}] true={kv_mode:7s} pred={pred:7s} ({"OK" if correct else "FAIL"}) | '
        f'D_topK=[{prim["D_topk_lo"]:+.4f},{prim["D_topk_hi"]:+.4f}] (thr={thr:.5f}) | '
        f'pGT={prim["p_GT_c"]:.3f}->pSw={prim["p_Swap_c"]:.3f} abs={prim["abs_drop_c"]:+.3f} rel={prim["rel_drop_c"]*100:.1f}% | '
        f'dStale={prim["d_stale"]:+.3f} dOth={prim["d_other"]:+.3f} | M8 D={sec["D_full"]:+.3f} | anc={res["tail_anchor_acc"]:.2f}',
        flush=True,
    )
    del model, base
    torch.cuda.empty_cache()
    return res

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    gen_dom, tail_doms = build_specs(tok, seed=777)
    probes = build_frozen_dlong_probe(gen_dom, n_few=80, n_many=40, seed=9090)

    plan = [
        (f'{scheme}__{kv_mode}__s{seed}', scheme, kv_mode, seed)
        for scheme in ['tail_rand', 'plain_matched']
        for seed in [303, 404, 505]
        for kv_mode in ['full', 'mean_kv']
    ]
    for run_id, scheme, kv_mode, seed in plan:
        rows = build_train_corpus(scheme, gen_dom, tail_doms, seed=seed * 17)
        train_run(run_id, kv_mode, rows, tok, epochs=2, lr=5e-5, batch_size=8, seed=seed)

    results = {}
    for run_id, scheme, kv_mode, seed in plan:
        results[run_id] = eval_run_strict_topk(run_id, scheme, kv_mode, probes, tail_doms, tok)

    with open(OUT_DIR / 'confirm12_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print('CONFIRM12_ALL_COMPLETE', flush=True)

if __name__ == '__main__':
    main()

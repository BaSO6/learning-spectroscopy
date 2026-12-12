import json
import time
import random
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from ouro_kv_mechanisms import forward_prefix_query, score_dual_track
from ablation8_blind_eval import build_specs, build_train_corpus
from confirm12_blind_test import train_run, T_PLAIN

MODEL_DIR = '/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B'
C12_DIR = Path('/root/loop_reverse_eng_runs/confirm12')
OUT_DIR = Path('/root/loop_reverse_eng_runs/phase1_cross_lr')

def build_probe_at_d(gen_dom, d_dist, count=80, seed=9090):
    rng = random.Random(seed + d_dist)
    vals = gen_dom['values']
    tmap = gen_dom['value_token_ids']
    regs = ['r1', 'r2', 'r3']
    traces = []
    for _ in range(count):
        target_reg = rng.choice(regs)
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
            for _k in range(d_dist):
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
                })
                break
    return traces

@torch.no_grad()
def eval_ckpt_d20_d32(ckpt_dir, run_id, kv_mode, probes_by_d, tok):
    base = AutoModelForCausalLM.from_pretrained(MODEL_DIR, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map='cuda')
    model = PeftModel.from_pretrained(base, ckpt_dir)
    model.eval()
    raw = model.base_model.model
    out = {'run_id': run_id, 'true_kv': kv_mode}
    for d_label, traces in probes_by_d.items():
        rows = []
        for tr in traces:
            r = tr['target_reg']
            pi = torch.tensor([tok.encode(tr['prefix'], add_special_tokens=False)], device='cuda')
            def sc(q):
                qi = torch.tensor([tok.encode(q, add_special_tokens=False)], device='cuda')
                lg = forward_prefix_query(raw, pi, qi, kv_mode=kv_mode, exit_step=3)[0, -1]
                return score_dual_track(lg, tr['new_buckets'], tr['valid_ids'], top_k=20)
            s_gt = sc(f'\nQuery OLD|NEW({r}). Answer: OLD= ' + tr['v_old'] + ' | NEW=')
            s_sw = sc(f'\nQuery OLD|NEW({r}). Answer: OLD= ' + tr['v_new'] + ' | NEW=')
            gt_b = s_gt['full_track']['buckets']
            sw_b = s_sw['full_track']['buckets']
            gt_oth = gt_b['wrong_var'] + gt_b['other_valid']
            sw_oth = sw_b['wrong_var'] + sw_b['other_valid']
            rows.append({
                'D_full': s_gt['full_track']['S'] - s_sw['full_track']['S'],
                'D_lo': s_gt['topk_track']['S_bounds'][0] - s_sw['topk_track']['S_bounds'][1],
                'D_hi': s_gt['topk_track']['S_bounds'][1] - s_sw['topk_track']['S_bounds'][0],
                'p_GT': gt_b['correct'],
                'p_Sw': sw_b['correct'],
                'd_other': sw_oth - gt_oth,
            })
        n = len(rows)
        agg = {k: float(sum(x[k] for x in rows) / n) for k in rows[0]}
        if agg['D_lo'] > T_PLAIN:
            pred = 'mean_kv'
        elif agg['D_hi'] < T_PLAIN:
            pred = 'full'
        else:
            pred = 'ABSTAIN'
        agg['pred_at_Tplain'] = pred
        agg['ok_at_Tplain'] = (pred == kv_mode)
        out[d_label] = agg
    d20, d32 = out['d20'], out['d32']
    print(
        f'[P1 {run_id:30s}] '
        f'd20: D=[{d20["D_lo"]:+.4f},{d20["D_hi"]:+.4f}] ({d20["pred_at_Tplain"]:7s} {"OK" if d20["ok_at_Tplain"] else "FAIL"}) pGT={d20["p_GT"]:.3f} dOth={d20["d_other"]:+.3f} | '
        f'd32: D=[{d32["D_lo"]:+.4f},{d32["D_hi"]:+.4f}] ({d32["pred_at_Tplain"]:7s} {"OK" if d32["ok_at_Tplain"] else "FAIL"}) pGT={d32["p_GT"]:.3f} dOth={d32["d_other"]:+.3f}',
        flush=True,
    )
    del model, base
    torch.cuda.empty_cache()
    return out

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    gen_dom, tail_doms = build_specs(tok, seed=777)
    probes = {'d20': build_probe_at_d(gen_dom, 20, count=80, seed=9090), 'd32': build_probe_at_d(gen_dom, 32, count=80, seed=9090)}

    results = {}
    print('=== PART A: EXISTING confirm12 plain_matched (lr=5e-5, s303/404/505) AT d=20 & d=32 ===', flush=True)
    for seed in [303, 404, 505]:
        for kv_mode in ['full', 'mean_kv']:
            rid = f'plain_matched__{kv_mode}__s{seed}'
            results[rid] = eval_ckpt_d20_d32(C12_DIR / 'ckpts' / rid, rid, kv_mode, probes, tok)

    print('\n=== PART B: CROSS-LR SWEEP (lr=2e-5 and lr=1e-4, s606) ===', flush=True)
    import confirm12_blind_test as c12
    c12.OUT_DIR = OUT_DIR
    rows = build_train_corpus('plain_matched', gen_dom, tail_doms, seed=606 * 17)
    for lr, lr_tag in [(2e-5, 'lr2e5'), (1e-4, 'lr1e4')]:
        for kv_mode in ['full', 'mean_kv']:
            rid = f'plain__{kv_mode}__{lr_tag}__s606'
            ckpt = train_run(rid, kv_mode, rows, tok, epochs=2, lr=lr, batch_size=8, seed=606)
            results[rid] = eval_ckpt_d20_d32(ckpt, rid, kv_mode, probes, tok)

    with open(OUT_DIR / 'phase1_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print('PHASE1_COMPLETE', flush=True)

if __name__ == '__main__':
    main()

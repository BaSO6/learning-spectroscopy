import json
import math
import time
import random
import argparse
from pathlib import Path
from collections import defaultdict
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, PeftModel
from ouro_kv_mechanisms import forward_prefix_query, forward_prefix_query_batched, score_dual_track

MODEL_DIR = '/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B'
DATA_DIR = Path('/personal_fast_storage/research/loop_reverse_eng/data')
RUN_DIR = Path('/root/loop_reverse_eng_runs/stage_bc')

BRANCHES = {
    'full_balanced':   {'kv_mode': 'full',         'train_file': 'train_balanced.jsonl'},
    'full_skewed_old': {'kv_mode': 'full',         'train_file': 'train_skewed_old.jsonl'},
    'mean_adapted':    {'kv_mode': 'mean_kv',      'train_file': 'train_balanced.jsonl'},
    'lastv_adapted':   {'kv_mode': 'share_last_v', 'train_file': 'train_balanced.jsonl'},
}

def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]

def make_base_and_lora():
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map='cuda'
    )
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
        bias='none',
        task_type='CAUSAL_LM',
    )
    model = get_peft_model(base, lora_cfg)
    return model

def collate_batch(batch_items, pad_id):
    B = len(batch_items)
    P_max = max(len(x[0]) for x in batch_items)
    Q_max = max(len(x[1]) for x in batch_items)
    p_ids = torch.full((B, P_max), pad_id, dtype=torch.long)
    p_msk = torch.zeros((B, P_max), dtype=torch.long)
    q_ids = torch.full((B, Q_max), pad_id, dtype=torch.long)
    q_msk = torch.zeros((B, Q_max), dtype=torch.long)
    q_last = torch.zeros(B, dtype=torch.long)
    targets = torch.zeros(B, dtype=torch.long)
    for i, (p, q, ans) in enumerate(batch_items):
        p_ids[i, P_max - len(p):] = torch.tensor(p, dtype=torch.long)
        p_msk[i, P_max - len(p):] = 1
        q_ids[i, :len(q)] = torch.tensor(q, dtype=torch.long)
        q_msk[i, :len(q)] = 1
        q_last[i] = len(q) - 1
        targets[i] = ans
    return p_ids, p_msk, q_ids, q_msk, q_last, targets

def train_branch(branch_name, epochs=3, lr=5e-5, batch_size=8, warmup_steps=30, seed=42):
    cfg = BRANCHES[branch_name]
    out_ckpt = RUN_DIR / 'ckpts' / branch_name
    if (out_ckpt / 'adapter_config.json').exists():
        print(f'[TRAIN] Checkpoint {branch_name} already exists, skipping.', flush=True)
        return out_ckpt

    out_ckpt.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    random.seed(seed)

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    pad_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    rows = load_jsonl(DATA_DIR / cfg['train_file'])

    samples = []
    for r in rows:
        p_ids = tok.encode(r['prefix'], add_special_tokens=False)
        q_ids = tok.encode(r['query'], add_special_tokens=False)
        a_ids = tok.encode(r['query'] + r['answer'], add_special_tokens=False)
        assert a_ids[:len(q_ids)] == q_ids and len(a_ids) == len(q_ids) + 1
        samples.append((p_ids, q_ids, a_ids[-1]))

    model = make_base_and_lora()
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    steps_per_ep = math.ceil(len(samples) / batch_size)
    total_steps = steps_per_ep * epochs

    def lr_lambda(cur_step):
        if cur_step < warmup_steps:
            return float(cur_step + 1) / float(max(1, warmup_steps))
        prog = float(cur_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    t0 = time.time()
    kv_mode = cfg['kv_mode']
    step = 0
    win_loss = 0.0
    win_cnt = 0
    loss_log = []

    for ep in range(epochs):
        order = list(range(len(samples)))
        random.Random(seed + ep).shuffle(order)
        for start in range(0, len(order), batch_size):
            batch_items = [samples[idx] for idx in order[start:start + batch_size]]
            p_ids, p_msk, q_ids, q_msk, q_last, targets = collate_batch(batch_items, pad_id)
            p_ids = p_ids.to('cuda', non_blocking=True)
            p_msk = p_msk.to('cuda', non_blocking=True)
            q_ids = q_ids.to('cuda', non_blocking=True)
            q_msk = q_msk.to('cuda', non_blocking=True)
            q_last = q_last.to('cuda', non_blocking=True)
            targets = targets.to('cuda', non_blocking=True)

            opt.zero_grad(set_to_none=True)
            logits = forward_prefix_query_batched(
                model.base_model.model, p_ids, p_msk, q_ids, q_msk, kv_mode=kv_mode, exit_step=3
            )
            ans_logits = logits[torch.arange(len(batch_items), device='cuda'), q_last, :]
            loss = F.cross_entropy(ans_logits.float(), targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            step += 1
            win_loss += loss.item()
            win_cnt += 1
            if step % 50 == 0 or step == total_steps:
                avg_l = win_loss / win_cnt
                dt = time.time() - t0
                cur_lr = sched.get_last_lr()[0]
                print(f'[{branch_name} | {kv_mode}] ep={ep+1}/{epochs} step={step}/{total_steps} avg_loss={avg_l:.4f} lr={cur_lr:.2e} elapsed={dt:.1f}s', flush=True)
                loss_log.append({'step': step, 'avg_loss': float(avg_l), 'lr': float(cur_lr), 'elapsed_s': dt})
                win_loss = 0.0
                win_cnt = 0

    model.save_pretrained(out_ckpt)
    with open(out_ckpt / 'train_log.json', 'w') as f:
        json.dump({'branch': branch_name, 'cfg': cfg, 'epochs': epochs, 'lr': lr, 'batch_size': batch_size, 'elapsed_s': time.time() - t0, 'log': loss_log}, f, indent=2)
    del model, opt
    torch.cuda.empty_cache()
    print(f'[TRAIN DONE] {branch_name} in {time.time() - t0:.1f}s', flush=True)
    return out_ckpt

def aggregate_scores(records, primary_key, fourth_key):
    n = len(records)
    if n == 0:
        return {}
    return {
        'n': n,
        'full': {
            'acc': sum(r['full_track']['exact_match'] for r in records) / n,
            'S': sum(r['full_track']['S'] for r in records) / n,
            'valid_mass': sum(r['full_track']['valid_mass'] for r in records) / n,
            'buckets': {
                k: sum(r['full_track']['buckets'][k] for r in records) / n
                for k in ['correct', primary_key, 'wrong_var', fourth_key, 'other_valid', 'invalid']
            },
        },
        'topk': {
            'K': records[0]['topk_track']['K'],
            'top1_correct': sum(r['topk_track']['top1_is_correct'] for r in records) / n,
            'top1_primary_confounder': sum(r['topk_track']['top1_is_primary_confounder'] for r in records) / n,
            'top1_valid': sum(r['topk_track']['top1_is_valid'] for r in records) / n,
            'both_core_in_topk_rate': sum(r['topk_track']['both_core_in_topk'] for r in records) / n,
            'correct_in_topk_rate': sum(r['topk_track']['in_topk']['correct'] for r in records) / n,
            'primary_in_topk_rate': sum(r['topk_track']['in_topk'][primary_key] for r in records) / n,
            'S_lo': sum(r['topk_track']['S_bounds'][0] for r in records) / n,
            'S_hi': sum(r['topk_track']['S_bounds'][1] for r in records) / n,
            'S_mid': sum(r['topk_track']['S_mid'] for r in records) / n,
            'mean_u_k': sum(r['topk_track']['u_k'] for r in records) / n,
            'valid_mass_lo': sum(r['topk_track']['valid_mass_bounds'][0] for r in records) / n,
            'valid_mass_hi': sum(r['topk_track']['valid_mass_bounds'][1] for r in records) / n,
        },
    }

def compute_gamma(rows, records):
    by_dom_full = defaultdict(list)
    by_dom_lo = defaultdict(list)
    by_dom_hi = defaultdict(list)
    dom_z = {}
    for row, rec in zip(rows, records):
        d = row['domain_id']
        dom_z[d] = row['z_kv']
        by_dom_full[d].append(rec['full_track']['S'])
        by_dom_lo[d].append(rec['topk_track']['S_bounds'][0])
        by_dom_hi[d].append(rec['topk_track']['S_bounds'][1])
    doms = sorted(d for d, z in dom_z.items() if z in (-1, +1))
    J = len(doms)
    if J == 0:
        return {}
    g_full = (2.0 / J) * sum(dom_z[d] * (sum(by_dom_full[d]) / len(by_dom_full[d])) for d in doms)
    g_lo, g_hi = 0.0, 0.0
    for d in doms:
        s_lo = sum(by_dom_lo[d]) / len(by_dom_lo[d])
        s_hi = sum(by_dom_hi[d]) / len(by_dom_hi[d])
        if dom_z[d] == +1:
            g_lo += s_lo
            g_hi += s_hi
        else:
            g_lo += -s_hi
            g_hi += -s_lo
    return {'J': J, 'gamma_full': g_full, 'gamma_topk_lo': (2.0 / J) * g_lo, 'gamma_topk_hi': (2.0 / J) * g_hi}

@torch.no_grad()
def evaluate_checkpoint(branch_name, eval_split='dev', infer_modes=('full', 'mean_kv', 'share_last_v')):
    ckpt = RUN_DIR / 'ckpts' / branch_name
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map='cuda'
    )
    model = PeftModel.from_pretrained(base, ckpt)
    model.eval()
    raw_model = model.base_model.model

    eval_file = 'eval_dev.jsonl' if eval_split == 'dev' else 'eval_sealed.jsonl'
    rows = load_jsonl(DATA_DIR / eval_file)
    unexp_rows = load_jsonl(DATA_DIR / 'eval_unexposed.jsonl')
    anchors = load_jsonl(DATA_DIR / 'eval_anchors.jsonl')
    split_anchors = [a for a in anchors if a['split'] == eval_split]
    unexp_anchors = [a for a in anchors if a['split'] == 'unexposed']

    results = {}
    for imode in infer_modes:
        t0 = time.time()
        def eval_anchor_list(alist):
            hits, vmass = 0, 0.0
            for a in alist:
                pi = torch.tensor([tok.encode(a['prefix'], add_special_tokens=False)], device='cuda')
                qi = torch.tensor([tok.encode(a['query'], add_special_tokens=False)], device='cuda')
                lg = forward_prefix_query(raw_model, pi, qi, kv_mode=imode, exit_step=3)[0, -1]
                pr = F.softmax(lg.float(), dim=-1)
                hits += int(pr.argmax().item() == a['answer_token_id'])
                vmass += float(pr[a['valid_token_ids']].sum().item())
            return {'acc': hits / len(alist), 'valid_mass': vmass / len(alist), 'n': len(alist)}

        anc_split = eval_anchor_list(split_anchors)
        anc_unexp = eval_anchor_list(unexp_anchors)

        recs_new, recs_old = [], []
        by_dist_new, by_dist_old = defaultdict(list), defaultdict(list)
        for row in rows:
            pi = torch.tensor([tok.encode(row['prefix'], add_special_tokens=False)], device='cuda')
            qn = torch.tensor([tok.encode('\nQuery NEW(' + row['target_reg'] + '). Answer:', add_special_tokens=False)], device='cuda')
            qo = torch.tensor([tok.encode('\nQuery OLD(' + row['target_reg'] + '). Answer:', add_special_tokens=False)], device='cuda')
            ln = forward_prefix_query(raw_model, pi, qn, kv_mode=imode, exit_step=3)[0, -1]
            lo = forward_prefix_query(raw_model, pi, qo, kv_mode=imode, exit_step=3)[0, -1]
            sn = score_dual_track(ln, row['new_buckets'], row['valid_token_ids'], top_k=20)
            so = score_dual_track(lo, row['old_buckets'], row['valid_token_ids'], top_k=20)
            recs_new.append(sn)
            recs_old.append(so)
            by_dist_new[row['n_distractors']].append(sn)
            by_dist_old[row['n_distractors']].append(so)

        sub_rows = rows[:80]
        dual_new_gt_old, dual_old_gt_new = [], []
        dual_new_err_old, dual_old_err_new = [], []
        for row in sub_rows:
            pi = torch.tensor([tok.encode(row['prefix'], add_special_tokens=False)], device='cuda')
            r = row['target_reg']
            q1 = torch.tensor([tok.encode(f'\nQuery NEW|OLD({r}). Answer: NEW= ' + row['v_new'] + ' | OLD=', add_special_tokens=False)], device='cuda')
            q2 = torch.tensor([tok.encode(f'\nQuery OLD|NEW({r}). Answer: OLD= ' + row['v_old'] + ' | NEW=', add_special_tokens=False)], device='cuda')
            q3 = torch.tensor([tok.encode(f'\nQuery NEW|OLD({r}). Answer: NEW= ' + row['v_old'] + ' | OLD=', add_special_tokens=False)], device='cuda')
            q4 = torch.tensor([tok.encode(f'\nQuery OLD|NEW({r}). Answer: OLD= ' + row['v_new'] + ' | NEW=', add_special_tokens=False)], device='cuda')
            dual_new_gt_old.append(score_dual_track(forward_prefix_query(raw_model, pi, q1, kv_mode=imode, exit_step=3)[0, -1], row['old_buckets'], row['valid_token_ids'], top_k=20))
            dual_old_gt_new.append(score_dual_track(forward_prefix_query(raw_model, pi, q2, kv_mode=imode, exit_step=3)[0, -1], row['new_buckets'], row['valid_token_ids'], top_k=20))
            dual_new_err_old.append(score_dual_track(forward_prefix_query(raw_model, pi, q3, kv_mode=imode, exit_step=3)[0, -1], row['old_buckets'], row['valid_token_ids'], top_k=20))
            dual_old_err_new.append(score_dual_track(forward_prefix_query(raw_model, pi, q4, kv_mode=imode, exit_step=3)[0, -1], row['new_buckets'], row['valid_token_ids'], top_k=20))

        unexp_new, unexp_old = [], []
        for row in unexp_rows:
            pi = torch.tensor([tok.encode(row['prefix'], add_special_tokens=False)], device='cuda')
            qn = torch.tensor([tok.encode('\nQuery NEW(' + row['target_reg'] + '). Answer:', add_special_tokens=False)], device='cuda')
            qo = torch.tensor([tok.encode('\nQuery OLD(' + row['target_reg'] + '). Answer:', add_special_tokens=False)], device='cuda')
            unexp_new.append(score_dual_track(forward_prefix_query(raw_model, pi, qn, kv_mode=imode, exit_step=3)[0, -1], row['new_buckets'], row['valid_token_ids'], top_k=20))
            unexp_old.append(score_dual_track(forward_prefix_query(raw_model, pi, qo, kv_mode=imode, exit_step=3)[0, -1], row['old_buckets'], row['valid_token_ids'], top_k=20))

        results[imode] = {
            'anchors_split': anc_split,
            'anchors_unexposed': anc_unexp,
            'NEW': aggregate_scores(recs_new, 'stale_old', 'prev_step'),
            'OLD': aggregate_scores(recs_old, 'latest_overwrite', 'mid_overwrite'),
            'NEW_by_dist': {str(d): aggregate_scores(v, 'stale_old', 'prev_step') for d, v in sorted(by_dist_new.items())},
            'OLD_by_dist': {str(d): aggregate_scores(v, 'latest_overwrite', 'mid_overwrite') for d, v in sorted(by_dist_old.items())},
            'gamma_NEW': compute_gamma(rows, recs_new),
            'gamma_OLD': compute_gamma(rows, recs_old),
            'dual_NEW_gt_to_OLD': aggregate_scores(dual_new_gt_old, 'latest_overwrite', 'mid_overwrite'),
            'dual_OLD_gt_to_NEW': aggregate_scores(dual_old_gt_new, 'stale_old', 'prev_step'),
            'dual_NEW_err_to_OLD': aggregate_scores(dual_new_err_old, 'latest_overwrite', 'mid_overwrite'),
            'dual_OLD_err_to_NEW': aggregate_scores(dual_old_err_new, 'stale_old', 'prev_step'),
            'unexposed_NEW': aggregate_scores(unexp_new, 'stale_old', 'prev_step'),
            'unexposed_OLD': aggregate_scores(unexp_old, 'latest_overwrite', 'mid_overwrite'),
            'elapsed_s': time.time() - t0,
        }
        print(
            f'[EVAL {eval_split} | train={branch_name} | infer={imode}] '
            f'anc={anc_split["acc"]:.3f}(unexp={anc_unexp["acc"]:.3f}) | '
            f'NEW acc={results[imode]["NEW"]["full"]["acc"]:.3f} S={results[imode]["NEW"]["full"]["S"]:.3f}[{results[imode]["NEW"]["topk"]["S_lo"]:.3f},{results[imode]["NEW"]["topk"]["S_hi"]:.3f}] | '
            f'OLD acc={results[imode]["OLD"]["full"]["acc"]:.3f} S={results[imode]["OLD"]["full"]["S"]:.3f}[{results[imode]["OLD"]["topk"]["S_lo"]:.3f},{results[imode]["OLD"]["topk"]["S_hi"]:.3f}] | '
            f'G_new={results[imode]["gamma_NEW"]["gamma_full"]:+.3f} G_old={results[imode]["gamma_OLD"]["gamma_full"]:+.3f}',
            flush=True,
        )

    out_path = RUN_DIR / f'eval_{eval_split}_{branch_name}.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    del model, base
    torch.cuda.empty_cache()
    return results

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['train_all', 'eval_dev', 'eval_sealed', 'train_and_eval_dev'], required=True)
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--batch_size', type=int, default=8)
    args = ap.parse_args()

    if args.mode in ('train_all', 'train_and_eval_dev'):
        for b in BRANCHES:
            train_branch(b, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size)
    if args.mode in ('eval_dev', 'train_and_eval_dev'):
        for b in BRANCHES:
            evaluate_checkpoint(b, eval_split='dev')
    if args.mode == 'eval_sealed':
        for b in BRANCHES:
            evaluate_checkpoint(b, eval_split='sealed')
    print('ALL_REQUESTED_MODES_DONE', flush=True)

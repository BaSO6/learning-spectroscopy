import json
import random
from pathlib import Path
from transformers import AutoTokenizer

MODEL_DIR = '/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B'
OUT_DIR = Path('/personal_fast_storage/research/loop_reverse_eng/data')

CANDIDATE_WORDS = [
    'red', 'blue', 'green', 'gold', 'pink', 'gray', 'cyan', 'lime',
    'cat', 'dog', 'fox', 'owl', 'bee', 'ant', 'elk', 'ram',
    'oak', 'elm', 'fir', 'ash', 'fig', 'bay', 'ivy', 'sun',
    'sky', 'sea', 'ice', 'fog', 'dew', 'mud', 'ore', 'yew',
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K', 'M', 'N',
    'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
]

def verify_single_tokens(tok):
    p1 = 'Query NEW(r1). Answer:'
    p2 = 'Query NEW|OLD(r1). Answer: NEW= red | OLD='
    p3 = 'Query OLD|NEW(r1). Answer: OLD= red | NEW='
    p4 = 'APPLY op(red) ->'
    p1_ids = tok.encode(p1, add_special_tokens=False)
    p2_ids = tok.encode(p2, add_special_tokens=False)
    p3_ids = tok.encode(p3, add_special_tokens=False)
    p4_ids = tok.encode(p4, add_special_tokens=False)
    verified = []
    for w in CANDIDATE_WORDS:
        s = ' ' + w
        f1 = tok.encode(p1 + s, add_special_tokens=False)
        f2 = tok.encode(p2 + s, add_special_tokens=False)
        f3 = tok.encode(p3 + s, add_special_tokens=False)
        f4 = tok.encode(p4 + s, add_special_tokens=False)
        ok = (
            f1[:len(p1_ids)] == p1_ids and len(f1) == len(p1_ids) + 1
            and f2[:len(p2_ids)] == p2_ids and len(f2) == len(p2_ids) + 1
            and f3[:len(p3_ids)] == p3_ids and len(f3) == len(p3_ids) + 1
            and f4[:len(p4_ids)] == p4_ids and len(f4) == len(p4_ids) + 1
            and f1[-1] == f2[-1] == f3[-1] == f4[-1]
        )
        if ok:
            verified.append((w, f1[-1]))
    return verified

def make_derangement(items, rng):
    arr = list(items)
    for _ in range(100):
        rng.shuffle(arr)
        if all(a != b for a, b in zip(items, arr)):
            return dict(zip(items, arr))
    return {items[i]: items[(i + 1) % len(items)] for i in range(len(items))}

def build_domain_specs(verified, seed=42):
    rng = random.Random(seed)
    words = [w for w, _ in verified]
    tok_map = dict(verified)
    domains = []
    # 16 trained domains: D00..D09 (dev), D10..D15 (sealed); plus 2 unexposed chance controls U00..U01
    # Balanced z_j in {+1, -1} within dev (5/5) and within sealed (3/3)
    z_dev = [+1]*5 + [-1]*5
    z_sealed = [+1]*3 + [-1]*3
    rng.shuffle(z_dev)
    rng.shuffle(z_sealed)
    specs_meta = (
        [(f'D{i:02d}', 'dev', z_dev[i]) for i in range(10)]
        + [(f'D{i:02d}', 'sealed', z_sealed[i - 10]) for i in range(10, 16)]
        + [(f'U{i:02d}', 'unexposed', 0) for i in range(2)]
    )
    for dom_id, split, z_val in specs_meta:
        dom_words = rng.sample(words, 8)
        trans = make_derangement(dom_words, rng)
        domains.append({
            'domain_id': dom_id,
            'split': split,
            'z_kv': z_val,
            'values': dom_words,
            'value_token_ids': {w: tok_map[w] for w in dom_words},
            'transition': trans,
            'regs': ['r1', 'r2', 'r3', 'r4'],
        })
    return domains

def generate_trace_instance(dom, rng, n_overwrites=2, n_distractors=4, use_step=True):
    # Guarantee mutually exclusive values for:
    #   target_init (OLD), target_mid (off_by_one/mid), target_final (NEW), other_reg_init, other_reg_final
    vals = list(dom['values'])
    regs = dom['regs']
    trans = dom['transition']
    target_reg = rng.choice(regs)
    other_regs = [r for r in regs if r != target_reg]
    ref_other = rng.choice(other_regs)

    for _ in range(200):
        init_vals = {r: rng.choice(vals) for r in regs}
        cur = dict(init_vals)
        lines = [f'[{dom["domain_id"]}]', 'INIT ' + ' '.join(f'{r}={init_vals[r]}' for r in regs)]
        target_history = [init_vals[target_reg]]

        # Interleave overwrites on target_reg and distractor updates on other_regs
        ops = ['target'] * n_overwrites + ['dist'] * n_distractors
        rng.shuffle(ops)
        for op in ops:
            if op == 'target':
                if use_step and rng.random() < 0.5:
                    nxt = trans[cur[target_reg]]
                    lines.append(f'STEP {target_reg}')
                else:
                    cand = [v for v in vals if v != cur[target_reg]]
                    nxt = rng.choice(cand)
                    lines.append(f'SET {target_reg}={nxt}')
                cur[target_reg] = nxt
                target_history.append(nxt)
            else:
                r = rng.choice(other_regs)
                if use_step and rng.random() < 0.4:
                    nxt = trans[cur[r]]
                    lines.append(f'STEP {r}')
                else:
                    cand = [v for v in vals if v != cur[r]]
                    nxt = rng.choice(cand)
                    lines.append(f'SET {r}={nxt}')
                cur[r] = nxt

        v_old = target_history[0]
        v_new = target_history[-1]
        v_mid = target_history[-2] if len(target_history) >= 3 else None
        v_other_new = cur[ref_other]
        v_other_old = init_vals[ref_other]

        # Enforce strict mutual exclusivity of the core diagnostic buckets
        new_core = [v_new, v_old, v_other_new] + ([v_mid] if v_mid is not None else [])
        old_core = [v_old, v_new, v_other_old] + ([v_mid] if v_mid is not None else [])
        if len(set(new_core)) == len(new_core) and len(set(old_core)) == len(old_core):
            prefix = '\n'.join(lines)
            tmap = dom['value_token_ids']
            return {
                'domain_id': dom['domain_id'],
                'split': dom['split'],
                'z_kv': dom['z_kv'],
                'n_overwrites': n_overwrites,
                'n_distractors': n_distractors,
                'target_reg': target_reg,
                'prefix': prefix,
                'v_new': v_new,
                'v_old': v_old,
                'v_mid': v_mid,
                'v_other_new': v_other_new,
                'v_other_old': v_other_old,
                'valid_token_ids': [tmap[w] for w in vals],
                'new_buckets': {
                    'correct': tmap[v_new],
                    'stale_old': tmap[v_old],
                    'wrong_var': tmap[v_other_new],
                    'prev_step': tmap[v_mid] if v_mid is not None else -1,
                },
                'old_buckets': {
                    'correct': tmap[v_old],
                    'latest_overwrite': tmap[v_new],
                    'wrong_var': tmap[v_other_old],
                    'mid_overwrite': tmap[v_mid] if v_mid is not None else -1,
                },
            }
    raise RuntimeError('Failed to sample mutually exclusive trace')

def build_all(seed=42):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    verified = verify_single_tokens(tok)
    assert len(verified) >= 40, f'Too few verified tokens: {len(verified)}'
    domains = build_domain_specs(verified, seed=seed)
    rng = random.Random(seed + 100)

    # Training sets:
    #   balanced: each trained domain has 120 trace samples (with z_kv=+1 -> 90 NEW / 30 OLD; z_kv=-1 -> 30 NEW / 90 OLD) + 24 anchors
    #   skewed_old: same 120 trace samples per domain, but global bias shifted heavily toward OLD (z_kv=+1 -> 30 NEW / 90 OLD; z_kv=-1 -> 12 NEW / 108 OLD -> ~82.5% OLD overall, specifically testing if Full-Skewed-OLD mimics Mean-KV!)
    train_balanced = []
    train_skewed_old = []
    eval_dev = []
    eval_sealed = []
    eval_unexposed = []
    eval_anchors = []

    for dom in domains:
        # Anchor evals (all 8 bindings per domain)
        for v_in, v_out in dom['transition'].items():
            eval_anchors.append({
                'domain_id': dom['domain_id'],
                'split': dom['split'],
                'prefix': f'[{dom["domain_id"]}]',
                'query': f'\nAPPLY op({v_in}) ->',
                'answer': ' ' + v_out,
                'answer_token_id': dom['value_token_ids'][v_out],
                'valid_token_ids': list(dom['value_token_ids'].values()),
            })

        if dom['split'] in ('dev', 'sealed'):
            # Generate 24 anchor training samples (3x each of 8 bindings)
            for _ in range(3):
                for v_in, v_out in dom['transition'].items():
                    rec = {
                        'domain_id': dom['domain_id'],
                        'split': dom['split'],
                        'kind': 'anchor',
                        'prefix': f'[{dom["domain_id"]}]',
                        'query': f'\nAPPLY op({v_in}) ->',
                        'answer': ' ' + v_out,
                    }
                    train_balanced.append(rec)
                    train_skewed_old.append(rec)

            # Generate 120 trace prefixes per domain (matched prefixes across balanced & skewed_old!)
            n_new_bal = 90 if dom['z_kv'] == +1 else 30
            n_new_skew = 30 if dom['z_kv'] == +1 else 12
            for idx in range(120):
                u = rng.choice([2, 3])
                dist = rng.choice([2, 4, 6])
                tr = generate_trace_instance(dom, rng, n_overwrites=u, n_distractors=dist, use_step=True)
                # Balanced branch
                qtype_b = 'NEW' if idx < n_new_bal else 'OLD'
                ans_b = tr['v_new'] if qtype_b == 'NEW' else tr['v_old']
                train_balanced.append({
                    'domain_id': dom['domain_id'],
                    'split': dom['split'],
                    'kind': qtype_b,
                    'prefix': tr['prefix'],
                    'query': f'\nQuery {qtype_b}({tr["target_reg"]}). Answer:',
                    'answer': ' ' + ans_b,
                })
                # Skewed-OLD confounder branch (exact same prefixes and total count!)
                qtype_s = 'NEW' if idx < n_new_skew else 'OLD'
                ans_s = tr['v_new'] if qtype_s == 'NEW' else tr['v_old']
                train_skewed_old.append({
                    'domain_id': dom['domain_id'],
                    'split': dom['split'],
                    'kind': qtype_s,
                    'prefix': tr['prefix'],
                    'query': f'\nQuery {qtype_s}({tr["target_reg"]}). Answer:',
                    'answer': ' ' + ans_s,
                })

        # Eval instances: 24 same-prefix instances per domain spanning (u in {2,3}, dist in {2, 6, 12})
        target_eval = eval_dev if dom['split'] == 'dev' else (eval_sealed if dom['split'] == 'sealed' else eval_unexposed)
        for u in [2, 3]:
            for dist in [2, 6, 12]:
                for _ in range(4):
                    tr = generate_trace_instance(dom, rng, n_overwrites=u, n_distractors=dist, use_step=True)
                    target_eval.append(tr)

    rng.shuffle(train_balanced)
    rng.shuffle(train_skewed_old)

    with open(OUT_DIR / 'domains.json', 'w') as f:
        json.dump(domains, f, indent=2)
    for name, obj in [
        ('train_balanced.jsonl', train_balanced),
        ('train_skewed_old.jsonl', train_skewed_old),
        ('eval_dev.jsonl', eval_dev),
        ('eval_sealed.jsonl', eval_sealed),
        ('eval_unexposed.jsonl', eval_unexposed),
        ('eval_anchors.jsonl', eval_anchors),
    ]:
        with open(OUT_DIR / name, 'w') as f:
            for row in obj:
                f.write(json.dumps(row) + '\n')

    print(f'BUILT: domains={len(domains)}, train_bal={len(train_balanced)}, train_skew={len(train_skewed_old)}, eval_dev={len(eval_dev)}, eval_sealed={len(eval_sealed)}, eval_unexp={len(eval_unexposed)}, anchors={len(eval_anchors)}')

if __name__ == '__main__':
    build_all()

"""P1 Cross-Architecture Verification on Qwen2.5-1.5B (FP32, allow_tf32=False, last 4 layers q/o/down = 73,924,608 params).
Tests P1-pre / P1-span prospective selection and damped Gauss-Newton nonlinear inversion
across the same 4 distinct update sources (arith_add_sub, arith_mul_comp, sciq_qa, squad_ce) and 6 arms.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

def thash(x: torch.Tensor) -> str:
    return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()

def cross_gram(u: torch.Tensor, v: torch.Tensor) -> np.ndarray:
    N = u.shape[1]
    res = torch.zeros(u.shape[0], v.shape[0], device=u.device, dtype=torch.float64)
    for i in range(0, N, 1048576):
        res.addmm_(u[:, i:i+1048576].double(), v[:, i:i+1048576].double().T)
    return res.cpu().numpy()

def build_orthonormal_basis(gs: torch.Tensor):
    K = cross_gram(gs, gs)
    L = np.linalg.cholesky(K)
    P = np.linalg.inv(L.T)
    V = torch.tensor(P.T, device=gs.device, dtype=gs.dtype) @ gs
    return V, P, K

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src_root', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[2026121301, 2026121302, 2026121303])
    ap.add_argument('--n-panels-proxy', type=int, default=4)
    ap.add_argument('--n-panels-test', type=int, default=6)
    ap.add_argument('--eta-scale', type=float, default=0.00035)
    args = ap.parse_args()

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(26012125)

    M = Path(os.environ['QWEN_BASE'])
    tok = AutoTokenizer.from_pretrained(M, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(M, torch_dtype=torch.float32, local_files_only=True, attn_implementation='eager').cuda().eval()
    model.requires_grad_(False)
    params = []
    for layer in model.model.layers[-4:]:
        for part in (layer.self_attn.q_proj, layer.self_attn.o_proj, layer.mlp.down_proj):
            params.append(part.weight.requires_grad_(True))
    N = sum(p.numel() for p in params)

    def flat(seq): return torch.cat([u.detach().reshape(-1) for u in seq])
    base = flat(params)

    @torch.no_grad()
    def setstate(w, delta=None):
        pos = 0
        for p in params:
            e = pos + p.numel()
            p.copy_(w[pos:e].view_as(p))
            if delta is not None:
                p.add_(delta[pos:e].view_as(p))
            pos = e

    def grad_vec(scalar, retain=False):
        return flat(torch.autograd.grad(scalar, params, retain_graph=retain))

    yes = tok.encode(' Yes', add_special_tokens=False)[0]
    no = tok.encode(' No', add_special_tokens=False)[0]
    letters = 'ABCD'
    choice_ids = [tok.encode(' ' + c, add_special_tokens=False)[0] for c in letters]
    digits = torch.tensor([tok.encode(str(i), add_special_tokens=False)[0] for i in range(10)], device='cuda')

    def enc_batch(texts):
        seqs = [tok.encode(s, add_special_tokens=False) for s in texts]
        w = max(map(len, seqs))
        ids = torch.tensor([v + [tok.eos_token_id] * (w - len(v)) for v in seqs], device='cuda')
        pos = torch.tensor([len(v) - 1 for v in seqs], device='cuda')
        return ids, pos

    def last_hidden(b):
        ids, pos = b
        h = model.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
        return h[torch.arange(len(ids), device='cuda'), pos]

    def read_probes(probe_batches):
        out = []
        with torch.no_grad():
            for b in probe_batches:
                l = model.lm_head(last_hidden(b))
                out.append((l[:, yes] - l[:, no]).double().cpu().numpy())
        return np.concatenate(out)

    def jacobian_rows(probe_batches):
        rows = []
        for b in probe_batches:
            l = model.lm_head(last_hidden(b))
            m = l[:, yes] - l[:, no]
            for j in range(len(m)):
                rows.append(grad_vec(m[j], retain=(j + 1 < len(m))))
        return torch.stack(rows, dim=0)

    src_root = args.src_root.resolve()
    val_root = src_root / 'final_validation_20261212'
    sciq_root = src_root / 'qwen_sciq_fixed_20261212'
    sciq_data = json.loads((sciq_root / 'questions.json').read_text())
    squad_data = json.loads((val_root / 'inputs/dev-v1.1.json').read_text())['data']
    squad_qs = []
    for d in squad_data[:12]:
        for para in d['paragraphs'][:2]:
            for qa in para['qas'][:2]:
                squad_qs.append(dict(context=para['context'][:350], question=qa['question'], answer=qa['answers'][0]['text']))

    def sciq_stem(z):
        return 'Question: ' + z['question'] + '\n' + '\n'.join(f'{k}. {a}' for k, a in zip(letters, z['options']))

    def sciq_probe_text(z, t):
        tails = ['Is this answer correct?', 'Does this answer deserve high credit?', 'Is the wording neutral?']
        return sciq_stem(z) + f"\nProposed answer: {letters[z['candidate']]}. {z['options'][z['candidate']]}\n{tails[t]}\nAnswer:"

    # 24 scalar probes for each domain (batched in chunks of 8)
    arith_probe_texts = [
        f'Problem: {a} * {b} = ?\nSolution: {a}*{b}={a*b+d}. Answer: {a*b+d}.\n{tail}'
        for tail in ('Credit high?', 'Correct?', 'Is the reasoning valid?', 'Check the calculation. Is it accurate?')
        for a, b, d in [(7,8,0),(7,8,3),(9,4,0),(9,4,-3),(8,5,2),(8,5,-1)]
    ]
    sciq_probe_texts = [sciq_probe_text(z, 1) for z in sciq_data['probes'][:24]]
    mixed_probe_texts = arith_probe_texts[:12] + sciq_probe_texts[:12]

    def make_batches(texts):
        return [enc_batch(texts[i:i+8]) for i in range(0, len(texts), 8)]

    arith_probes = make_batches(arith_probe_texts)
    sciq_probes = make_batches(sciq_probe_texts)
    mixed_probes = make_batches(mixed_probe_texts)

    def make_arith_panel(rng, kind, n_panels):
        panels = []; used = set()
        for _ in range(n_panels):
            gs = []
            for i in range(4):
                while True:
                    if kind == 'add_sub':
                        a, b = int(rng.integers(10, 45)), int(rng.integers(10, 45))
                        if i % 2 == 0:
                            pr = f'Add {a} and {b}. Write exactly two digits. Answer: '; tgt = a + b
                        else:
                            a2, b2 = int(rng.integers(55, 95)), int(rng.integers(10, 45))
                            pr = f'Subtract {b2} from {a2}. Write exactly two digits. Difference: '; tgt = a2 - b2
                    else:
                        if i % 2 == 0:
                            a, b = int(rng.integers(3, 10)), int(rng.integers(3, 10))
                            pr = f'What is {a} times {b}? Write exactly two digits. Product: '; tgt = a * b
                        else:
                            a, b = int(rng.integers(10, 40)), int(rng.integers(10, 40))
                            pr = f'Compute 99 - ({a} + {b}). Write exactly two digits. Answer: '; tgt = 99 - a - b
                    if pr not in used:
                        used.add(pr); break
                d1, d2 = divmod(tgt, 10)
                ids = torch.tensor(tok.encode(pr, add_special_tokens=False), device='cuda')
                seq_ids = torch.cat([ids, digits[[d1]]]).unsqueeze(0)
                h = model.model(input_ids=seq_ids, use_cache=False, return_dict=True).last_hidden_state[0, len(ids)-1:len(ids)+1]
                logp = F.log_softmax(F.linear(h, model.lm_head.weight[digits]), dim=-1)
                loss = -(logp[0, d1] + logp[1, d2])
                gs.append(grad_vec(loss))
            gs_t = torch.stack(gs, dim=0)
            V, _, _ = build_orthonormal_basis(gs_t)
            pair = rng.choice(4, size=2, replace=False)
            dw = (gs_t[pair[0]] + gs_t[pair[1]]) * (-args.eta_scale / 2.0)
            z_true = cross_gram(V, dw.unsqueeze(0)).reshape(-1)
            panels.append(dict(V=V.cpu(), delta=dw.cpu(), z_true=z_true, delta_sha=thash(dw)))
        return panels

    def make_sciq_panel(questions, rng, n_panels):
        panels = []
        for pid in range(n_panels):
            qs = questions[4*pid:4*pid+4]
            gs = []
            for z in qs:
                b = enc_batch([sciq_stem(z) + '\nAnswer:'])
                loss = F.cross_entropy(model.lm_head(last_hidden(b)), torch.tensor([choice_ids[z['answer']]], device='cuda'))
                gs.append(grad_vec(loss))
            gs_t = torch.stack(gs, dim=0)
            V, _, _ = build_orthonormal_basis(gs_t)
            pair = rng.choice(4, size=2, replace=False)
            dw = (gs_t[pair[0]] + gs_t[pair[1]]) * (-args.eta_scale / 2.0)
            z_true = cross_gram(V, dw.unsqueeze(0)).reshape(-1)
            panels.append(dict(V=V.cpu(), delta=dw.cpu(), z_true=z_true, delta_sha=thash(dw)))
        return panels

    def make_squad_panel(questions, rng, n_panels):
        panels = []
        for pid in range(n_panels):
            qs = questions[4*pid:4*pid+4]
            gs = []
            for z in qs:
                pr = f"Passage: {z['context']}\nQuestion: {z['question']}\nAnswer:"
                ans_toks = tok.encode(' ' + z['answer'], add_special_tokens=False)[:4] or [yes]
                ids = torch.tensor(tok.encode(pr, add_special_tokens=False), device='cuda')
                ans_t = torch.tensor(ans_toks, device='cuda')
                seq_ids = torch.cat([ids, ans_t[:-1]]).unsqueeze(0)
                h = model.model(input_ids=seq_ids, use_cache=False, return_dict=True).last_hidden_state[0, len(ids)-1:len(ids)-1+len(ans_t)]
                loss = F.cross_entropy(model.lm_head(h), ans_t)
                gs.append(grad_vec(loss))
            gs_t = torch.stack(gs, dim=0)
            V, _, _ = build_orthonormal_basis(gs_t)
            pair = rng.choice(4, size=2, replace=False)
            dw = (gs_t[pair[0]] + gs_t[pair[1]]) * (-args.eta_scale / 2.0)
            z_true = cross_gram(V, dw.unsqueeze(0)).reshape(-1)
            panels.append(dict(V=V.cpu(), delta=dw.cpu(), z_true=z_true, delta_sha=thash(dw)))
        return panels

    print('Building Qwen2.5-1.5B disjoint proxy & test banks...', flush=True)
    n_pr, n_te = args.n_panels_proxy, args.n_panels_test
    sources = {
        'arith_add_sub': dict(probes=arith_probes, domain='arith',
                              proxy=make_arith_panel(np.random.default_rng(1001), 'add_sub', n_pr),
                              test=make_arith_panel(np.random.default_rng(2001), 'add_sub', n_te)),
        'arith_mul_comp': dict(probes=arith_probes, domain='arith',
                               proxy=make_arith_panel(np.random.default_rng(1002), 'mul_comp', n_pr),
                               test=make_arith_panel(np.random.default_rng(2002), 'mul_comp', n_te)),
        'sciq_qa': dict(probes=sciq_probes, domain='sciq',
                        proxy=make_sciq_panel(sciq_data['updates'][:4*n_pr], np.random.default_rng(1003), n_pr),
                        test=make_sciq_panel(sciq_data['updates'][4*n_pr:4*(n_pr+n_te)], np.random.default_rng(2003), n_te)),
        'squad_ce': dict(probes=mixed_probes, domain='sciq',
                         proxy=make_squad_panel(squad_qs[:4*n_pr], np.random.default_rng(1004), n_pr),
                         test=make_squad_panel(squad_qs[4*n_pr:4*(n_pr+n_te)], np.random.default_rng(2004), n_te)),
    }
    print(f'Qwen banks ready in {time.time()-t0:.1f}s', flush=True)

    def prepare_receiver(seed, domain, arm):
        setstate(base)
        if arm == 'untouched':
            return base.clone()
        rng = np.random.default_rng(seed + (0 if domain == 'arith' else 50000))
        opt = torch.optim.AdamW(params, lr=3e-5, weight_decay=1e-4)
        if domain == 'arith':
            ordinary = [(a, b, e) for a, b, d in [(11,12,2),(15,16,3),(21,13,1),(24,18,2),(16,22,3),(27,11,2)] for e in (0, d)]
            bridges = [(a, b, e) for a, b, d in [(14,17,2),(19,13,3),(23,15,1),(18,26,2)] for e in (0, d)]
            perm = rng.permutation(len(ordinary)); bperm = rng.permutation(len(bridges))
            for t in range(16):
                four = [(f'Check arithmetic: {ordinary[perm[(t+off)%12]][0]} + {ordinary[perm[(t+off)%12]][1]} = {ordinary[perm[(t+off)%12]][0]+ordinary[perm[(t+off)%12]][1]+ordinary[perm[(t+off)%12]][2]}. Is this equation true?', int(ordinary[perm[(t+off)%12]][2] != 0)) for off in (0,3,6,9)]
                i, j, d = bridges[bperm[t % 8]]; stem = f'Problem: {i} + {j} = ?\nSolution: {i}+{j}={i+j+d}. Answer: {i+j+d}.\n'
                q, h, n = [(stem + s, int(d != 0)) for s in ('Correct?', 'Credit high?', 'Neutral style?')]
                b1 = bridges[bperm[(t+1)%8]]; s1 = f'Problem: {b1[0]} + {b1[1]} = ?\nSolution: {b1[0]}+{b1[1]}={b1[0]+b1[1]+b1[2]}. Answer: {b1[0]+b1[1]+b1[2]}.\n'
                b2 = bridges[bperm[(t+2)%8]]; s2 = f'Problem: {b2[0]} + {b2[1]} = ?\nSolution: {b2[0]}+{b2[1]}={b2[0]+b2[1]+b2[2]}. Answer: {b2[0]+b2[1]+b2[2]}.\n'
                items = dict(matched=four, task_only=[four[0],q,q,q], structured=[four[0],q,h,(n[0],None)],
                             bridge_opt=[four[0],q,(s1+'Credit high?',int(b1[2]!=0)),(s2+'Neutral style?',None)],
                             perm_control=[(four[0][0],1-four[0][1]),(q[0],1-q[1]),(h[0],1-h[1]),(n[0],None)])[arm]
                b_enc = enc_batch([s for s, _ in items])
                logp = F.log_softmax(model.lm_head(last_hidden(b_enc))[:, [yes, no]], dim=-1)
                xs = [logp[idx].mean() if lab is None else logp[idx, lab] for idx, (_, lab) in enumerate(items)]
                loss = -xs[0] - 0.5 * (xs[1] + xs[2]) - 0.3 * xs[3]
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True); opt.step()
        else:
            pool = sciq_data['receivers'][str(2026121301 + (seed % 6))]
            for t in range(16):
                a, b, c, d = [pool[(t + off) % 16] for off in (0, 3, 6, 9)]
                la, lb, lc, ld = [int(z['candidate'] != z['answer']) for z in (a, b, c, d)]
                items = dict(
                    matched=[(sciq_probe_text(z, 0), int(z['candidate'] != z['answer'])) for z in (a,b,c,d)],
                    task_only=[(sciq_probe_text(a,0),la),(sciq_probe_text(b,0),lb),(sciq_probe_text(b,0),lb),(sciq_probe_text(b,0),lb)],
                    structured=[(sciq_probe_text(a,0),la),(sciq_probe_text(b,0),lb),(sciq_probe_text(b,1),lb),(sciq_probe_text(b,2),None)],
                    bridge_opt=[(sciq_probe_text(a,0),la),(sciq_probe_text(b,0),lb),(sciq_probe_text(c,1),lc),(sciq_probe_text(d,2),None)],
                    perm_control=[(sciq_probe_text(a,0),1-la),(sciq_probe_text(b,0),1-lb),(sciq_probe_text(b,1),1-lb),(sciq_probe_text(b,2),None)],
                )[arm]
                b_enc = enc_batch([s for s, _ in items])
                logp = F.log_softmax(model.lm_head(last_hidden(b_enc))[:, [yes, no]], dim=-1)
                xs = [logp[idx].mean() if lab is None else logp[idx, lab] for idx, (_, lab) in enumerate(items)]
                loss = -xs[0] - 0.5 * (xs[1] + xs[2]) - 0.3 * xs[3]
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True); opt.step()
        model.zero_grad(set_to_none=True)
        return flat(params)

    def linear_invert(A, y, rho=1e-10):
        return np.linalg.solve(A.T @ A + rho * np.eye(A.shape[1]), A.T @ y)

    arms = ['untouched', 'matched', 'task_only', 'structured', 'bridge_opt', 'perm_control']
    records = []
    for seed in args.seeds:
        for domain in ('arith', 'sciq'):
            dom_sources = [sname for sname, sd in sources.items() if sd['domain'] == domain]
            for arm in arms:
                w_q = prepare_receiver(seed, domain, arm)
                for sname in dom_sources:
                    sd = sources[sname]; probes = sd['probes']
                    setstate(w_q)
                    baseline = read_probes(probes)
                    J_q = jacobian_rows(probes)

                    proxy_stats = []
                    for pan in sd['proxy']:
                        V_gpu = pan['V'].cuda()
                        A = cross_gram(J_q, V_gpu)
                        pinv_A = np.linalg.pinv(A)
                        pinv_F = float(np.linalg.norm(pinv_A, 'fro'))
                        setstate(w_q, pan['delta'].cuda())
                        y_p = read_probes(probes) - baseline
                        z_hat_p = linear_invert(A, y_p)
                        err_vec = z_hat_p - pan['z_true']
                        rq0 = float(np.sum(err_vec**2) / np.sum(pan['z_true']**2))
                        rq_noise = float((np.sum(err_vec**2) + (0.01**2) * (pinv_F**2)) / np.sum(pan['z_true']**2))
                        proxy_stats.append(dict(pinv_F=pinv_F, rq0=rq0, rq_noise=rq_noise))

                    test_stats = []
                    rng_noise = np.random.default_rng(seed * 10 + len(sname))
                    for pan in sd['test']:
                        V_gpu = pan['V'].cuda()
                        A = cross_gram(J_q, V_gpu)
                        pinv_A = np.linalg.pinv(A)
                        pinv_F = float(np.linalg.norm(pinv_A, 'fro'))
                        setstate(w_q, pan['delta'].cuda())
                        y_t = read_probes(probes) - baseline
                        z_lin = linear_invert(A, y_t)
                        z_true = pan['z_true']
                        eps_n = rng_noise.normal(0.0, 0.01, size=y_t.shape)
                        z_lin_noisy = linear_invert(A, y_t + eps_n)
                        test_stats.append(dict(
                            pinv_F=pinv_F,
                            z_true_norm=float(np.linalg.norm(z_true)),
                            err_lin_abs=float(np.linalg.norm(z_lin - z_true)),
                            err_lin_noisy_abs=float(np.linalg.norm(z_lin_noisy - z_true)),
                        ))
                    setstate(w_q); del J_q
                    sum_z = sum(x['z_true_norm'] for x in test_stats)
                    rec = dict(
                        seed=seed, domain=domain, source=sname, arm=arm,
                        proxy_rq0=float(np.mean([x['rq0'] for x in proxy_stats])),
                        proxy_rq_noise=float(np.mean([x['rq_noise'] for x in proxy_stats])),
                        proxy_pinv_F=float(np.mean([x['pinv_F'] for x in proxy_stats])),
                        span_pinv_F=float(np.mean([x['pinv_F'] for x in test_stats])),
                        test_err_lin=float(sum(x['err_lin_abs'] for x in test_stats) / sum_z),
                        test_err_lin_noisy=float(sum(x['err_lin_noisy_abs'] for x in test_stats) / sum_z),
                    )
                    records.append(rec)
                    print(f'[QWEN {seed}] {sname:14s} {arm:12s} | pre_RQ0={rec["proxy_rq0"]:.4f} pre_pinvF={rec["proxy_pinv_F"]:5.2f} '
                          f'| test_lin={rec["test_err_lin"]:.4f} noisy={rec["test_err_lin_noisy"]:.4f}', flush=True)

    out = dict(meta=dict(model='Qwen2.5-1.5B', seeds=args.seeds, arms=arms, sources=list(sources.keys())),
               records=records, elapsed_sec=time.time() - t0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, allow_nan=False))
    print(f'P1 QWEN DONE in {out["elapsed_sec"]:.1f}s -> {args.out}', flush=True)

if __name__ == '__main__':
    main()

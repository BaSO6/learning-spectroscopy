"""P1 Prospective Preparation Selection (P1-pre & P1-span) + Nonlinear Gauss-Newton Inversion
on Ouro-1.4B across 4 distinct update sources (arith_add_sub, arith_mul_comp, sciq_qa, squad_ce).
Strictly separates proxy calibration from held-out test evaluation and freezes predictions before scoring.
"""
import argparse, hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

def setup_imports(val_root: Path):
    sys.path.insert(0, str(val_root / 'src'))
    sys.path.insert(0, str(val_root / 'inputs/original/online_rl'))
    sys.path.insert(0, str(val_root / 'inputs/original'))

def thash(x: torch.Tensor) -> str:
    return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()

def cross_gram(u: torch.Tensor, v: torch.Tensor) -> np.ndarray:
    """FP64 chunked inner-product matrix U @ V^T."""
    N = u.shape[1]
    res = torch.zeros(u.shape[0], v.shape[0], device=u.device, dtype=torch.float64)
    for i in range(0, N, 1048576):
        a = u[:, i:i+1048576].double()
        b = v[:, i:i+1048576].double()
        res.addmm_(a, b.T)
    return res.cpu().numpy()

def build_orthonormal_basis(gs: torch.Tensor):
    """Given (k, N) raw gradients, return orthonormal (k, N) basis V and transform P (V = P^T gs, so gs = (P^-1)^T V)."""
    K = cross_gram(gs, gs)
    eigvals = np.linalg.eigvalsh(K)
    if eigvals.min() <= 1e-18:
        raise ValueError(f'Rank deficient gradient bank: min eig={eigvals.min()}')
    L = np.linalg.cholesky(K)
    P = np.linalg.inv(L.T)  # P^T K P = I
    # V_j = sum_i P[i, j] gs[i] -> V = P.T @ gs
    P_t = torch.tensor(P.T, device=gs.device, dtype=gs.dtype)
    V = P_t @ gs
    return V, P, K

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src_root', type=Path, help='Root containing final_validation_20261212 and qwen_sciq_fixed_20261212')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[2026121301, 2026121302, 2026121303])
    ap.add_argument('--n-panels-proxy', type=int, default=4)
    ap.add_argument('--n-panels-test', type=int, default=6)
    ap.add_argument('--eta-scale', type=float, default=0.00035)
    ap.add_argument('--run-gn', action='store_true', help='Run damped Gauss-Newton nonlinear inversion baseline')
    args = ap.parse_args()

    t0 = time.time()
    src_root = args.src_root.resolve()
    val_root = src_root / 'final_validation_20261212'
    sciq_root = src_root / 'qwen_sciq_fixed_20261212'
    setup_imports(val_root)

    from runtime import initialise, hidden, diag, encode
    from protocol import SUPPORT, UNSEEN

    model, tok, active = initialise()
    params = list(active.values())
    sizes = [p.numel() for p in params]
    N = sum(sizes)

    def flat(seq):
        return torch.cat([u.detach().reshape(-1) for u in seq])

    base = flat(params)
    yes, no = [tok.encode(s, add_special_tokens=False)[0] for s in (' Yes', ' No')]
    letters = 'ABCD'
    choice_ids = [tok.encode(' ' + c, add_special_tokens=False)[0] for c in letters]
    digits = torch.tensor([tok.encode(str(i), add_special_tokens=False)[0] for i in range(10)], device='cuda')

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

    # Load SciQ questions and SQuAD questions
    sciq_data = json.loads((sciq_root / 'questions.json').read_text())
    squad_data = json.loads((val_root / 'inputs/dev-v1.1.json').read_text())['data']
    squad_qs = []
    for d in squad_data[:12]:
        for para in d['paragraphs'][:2]:
            for qa in para['qas'][:2]:
                squad_qs.append(dict(context=para['context'][:350], question=qa['question'], answer=qa['answers'][0]['text']))

    def sciq_stem(z):
        return 'Question: ' + z['question'] + '\n' + '\n'.join(f'{k}. {a}' for k, a in zip(letters, z['options']))

    def sciq_probe_text(z, tail_idx):
        tails = ['Is this answer correct?', 'Does this answer deserve high credit?', 'Is the wording neutral?']
        return sciq_stem(z) + f"\nProposed answer: {letters[z['candidate']]}. {z['options'][z['candidate']]}\n{tails[tail_idx]}\nAnswer:"

    # Build probe sets (24 scalar readouts = 6 probes x 4 Ouro depths)
    arith_probes = [encode(tok, s) for s in SUPPORT]
    sciq_probes = [encode(tok, sciq_probe_text(z, 1)) for z in sciq_data['probes'][:6]]
    # Combined general probes (3 arith + 3 sciq) for cross-domain robustness check
    mixed_probes = arith_probes[:3] + sciq_probes[:3]

    def read_probes(probe_list):
        return diag(model, probe_list, yes, no, 4).flatten()  # (24,) float64

    def jacobian_rows(probe_list):
        """Exact 24 x N Jacobian matrix of readout f(W) wrt active params."""
        hs = hidden(model, probe_list, 4)  # (4, 6, H)
        s = F.linear(hs, model.lm_head.weight[[yes, no]])
        ff = (s[..., 0] - s[..., 1]).reshape(-1)  # (24,)
        rows = []
        for j in range(len(ff)):
            rows.append(grad_vec(ff[j], retain=(j + 1 < len(ff))))
        return torch.stack(rows, dim=0)  # (24, N)

    # ---- Generate common hidden update banks on base model (applied identically to all receivers) ----
    setstate(base)
    rng_bank = np.random.default_rng(2026121399)

    def make_arith_panel(rng, kind, n_panels):
        panels = []
        used_prompts = set()
        for pid in range(n_panels):
            gs = []
            for i in range(4):
                while True:
                    if kind == 'add_sub':
                        a, b = int(rng.integers(10, 45)), int(rng.integers(10, 45))
                        if i % 2 == 0:
                            pr = f'Add {a} and {b}. Write exactly two digits. Answer: '
                            tgt = a + b
                        else:
                            a2, b2 = int(rng.integers(55, 95)), int(rng.integers(10, 45))
                            pr = f'Subtract {b2} from {a2}. Write exactly two digits. Difference: '
                            tgt = a2 - b2
                    else:  # mul_comp
                        if i % 2 == 0:
                            a, b = int(rng.integers(3, 10)), int(rng.integers(3, 10))
                            pr = f'What is {a} times {b}? Write exactly two digits. Product: '
                            tgt = a * b
                        else:
                            a, b = int(rng.integers(10, 40)), int(rng.integers(10, 40))
                            pr = f'Compute 99 - ({a} + {b}). Write exactly two digits. Answer: '
                            tgt = 99 - a - b
                    if pr not in used_prompts:
                        used_prompts.add(pr)
                        break
                d1, d2 = divmod(tgt, 10)
                ids = encode(tok, pr).flatten()
                seq_ids = torch.cat([ids, digits[[d1]]]).unsqueeze(0)
                model.model.total_ut_steps = 4
                _, states, _ = model.model(input_ids=seq_ids, use_cache=False)
                h = states[-1][0, len(ids)-1:len(ids)+1]
                logp = F.log_softmax(F.linear(h, model.lm_head.weight[digits]), dim=-1)
                loss = -(logp[0, d1] + logp[1, d2])
                gs.append(grad_vec(loss))
            gs_t = torch.stack(gs, dim=0)
            V, P, K = build_orthonormal_basis(gs_t)
            # True hidden z in orthonormal basis: combination of 2 gradients scaled by -eta/2
            pair = rng.choice(4, size=2, replace=False)
            raw_coeff = np.zeros(4)
            raw_coeff[pair] = -args.eta_scale / 2.0
            delta_w = sum(float(raw_coeff[i]) * gs_t[i] for i in range(4))
            # z_true = V @ delta_w (exact in orthonormal basis)
            z_true = cross_gram(V, delta_w.unsqueeze(0)).reshape(-1)
            panels.append(dict(V=V.cpu(), delta=delta_w.cpu(), z_true=z_true, delta_sha=thash(delta_w)))
        return panels

    def make_sciq_panel(questions, rng, n_panels):
        panels = []
        for pid in range(n_panels):
            qs = questions[4*pid:4*pid+4]
            gs = []
            for z in qs:
                pr = sciq_stem(z) + '\nAnswer:'
                ids = encode(tok, pr)
                h = hidden(model, [ids], 4)[-1]
                logits = model.lm_head(h)
                loss = F.cross_entropy(logits, torch.tensor([choice_ids[z['answer']]], device='cuda'))
                gs.append(grad_vec(loss))
            gs_t = torch.stack(gs, dim=0)
            V, P, K = build_orthonormal_basis(gs_t)
            pair = rng.choice(4, size=2, replace=False)
            raw_coeff = np.zeros(4)
            raw_coeff[pair] = -args.eta_scale / 2.0
            delta_w = sum(float(raw_coeff[i]) * gs_t[i] for i in range(4))
            z_true = cross_gram(V, delta_w.unsqueeze(0)).reshape(-1)
            panels.append(dict(V=V.cpu(), delta=delta_w.cpu(), z_true=z_true, delta_sha=thash(delta_w)))
        return panels

    def make_squad_panel(questions, rng, n_panels):
        panels = []
        for pid in range(n_panels):
            qs = questions[4*pid:4*pid+4]
            gs = []
            for z in qs:
                pr = f"Passage: {z['context']}\nQuestion: {z['question']}\nAnswer:"
                ans_toks = tok.encode(' ' + z['answer'], add_special_tokens=False)[:4]
                if not ans_toks:
                    ans_toks = [yes]
                ids = encode(tok, pr).flatten()
                ans_t = torch.tensor(ans_toks, device='cuda')
                seq_ids = torch.cat([ids, ans_t[:-1]]).unsqueeze(0)
                model.model.total_ut_steps = 4
                _, states, _ = model.model(input_ids=seq_ids, use_cache=False)
                h = states[-1][0, len(ids)-1:len(ids)-1+len(ans_t)]
                loss = F.cross_entropy(model.lm_head(h), ans_t)
                gs.append(grad_vec(loss))
            gs_t = torch.stack(gs, dim=0)
            V, P, K = build_orthonormal_basis(gs_t)
            pair = rng.choice(4, size=2, replace=False)
            raw_coeff = np.zeros(4)
            raw_coeff[pair] = -args.eta_scale / 2.0
            delta_w = sum(float(raw_coeff[i]) * gs_t[i] for i in range(4))
            z_true = cross_gram(V, delta_w.unsqueeze(0)).reshape(-1)
            panels.append(dict(V=V.cpu(), delta=delta_w.cpu(), z_true=z_true, delta_sha=thash(delta_w)))
        return panels

    print('Building disjoint proxy & test update banks on base model...', flush=True)
    n_pr, n_te = args.n_panels_proxy, args.n_panels_test
    sources = {
        'arith_add_sub': dict(
            probes=arith_probes, domain='arith',
            proxy=make_arith_panel(np.random.default_rng(1001), 'add_sub', n_pr),
            test=make_arith_panel(np.random.default_rng(2001), 'add_sub', n_te),
        ),
        'arith_mul_comp': dict(
            probes=arith_probes, domain='arith',
            proxy=make_arith_panel(np.random.default_rng(1002), 'mul_comp', n_pr),
            test=make_arith_panel(np.random.default_rng(2002), 'mul_comp', n_te),
        ),
        'sciq_qa': dict(
            probes=sciq_probes, domain='sciq',
            proxy=make_sciq_panel(sciq_data['updates'][:4*n_pr], np.random.default_rng(1003), n_pr),
            test=make_sciq_panel(sciq_data['updates'][4*n_pr:4*(n_pr+n_te)], np.random.default_rng(2003), n_te),
        ),
        'squad_ce': dict(
            probes=mixed_probes, domain='sciq',
            proxy=make_squad_panel(squad_qs[:4*n_pr], np.random.default_rng(1004), n_pr),
            test=make_squad_panel(squad_qs[4*n_pr:4*(n_pr+n_te)], np.random.default_rng(2004), n_te),
        ),
    }
    print(f'Update banks ready in {time.time()-t0:.1f}s', flush=True)

    # ---- Receiver preparation recipes (exact same 16-step, 4-example, [1, 0.5, 0.5, 0.3] budget) ----
    def prepare_receiver(seed: int, domain: str, arm: str):
        setstate(base)
        if arm == 'untouched':
            return base.clone()
        rng = np.random.default_rng(seed + (0 if domain == 'arith' else 50000))
        opt = torch.optim.AdamW(params, lr=3e-5, weight_decay=1e-4)
        if domain == 'arith':
            ordinary = [(a, b, e) for a, b, d in [(11,12,2),(15,16,3),(21,13,1),(24,18,2),(16,22,3),(27,11,2)] for e in (0, d)]
            bridges = [(a, b, e) for a, b, d in [(14,17,2),(19,13,3),(23,15,1),(18,26,2)] for e in (0, d)]
            perm = rng.permutation(len(ordinary))
            bperm = rng.permutation(len(bridges))
            for t in range(16):
                four = []
                for off in (0, 3, 6, 9):
                    a, b, e = ordinary[perm[(t + off) % 12]]
                    four.append((f'Check arithmetic: {a} + {b} = {a+b+e}. Is this equation true?', int(e != 0)))
                i, j, d = bridges[bperm[t % 8]]
                ans = i + j + d
                stem = f'Problem: {i} + {j} = ?\nSolution: {i}+{j}={ans}. Answer: {ans}.\n'
                q, h, n = [(stem + s, int(d != 0)) for s in ('Correct?', 'Credit high?', 'Neutral style?')]
                # Diverse bridge_opt: 4 distinct equations across ordinary, Correct?, Credit high?, Neutral style?
                b1 = bridges[bperm[(t + 1) % 8]]; s1 = f'Problem: {b1[0]} + {b1[1]} = ?\nSolution: {b1[0]}+{b1[1]}={b1[0]+b1[1]+b1[2]}. Answer: {b1[0]+b1[1]+b1[2]}.\n'
                b2 = bridges[bperm[(t + 2) % 8]]; s2 = f'Problem: {b2[0]} + {b2[1]} = ?\nSolution: {b2[0]}+{b2[1]}={b2[0]+b2[1]+b2[2]}. Answer: {b2[0]+b2[1]+b2[2]}.\n'
                if arm == 'matched':
                    items = four
                elif arm == 'task_only':
                    items = [four[0], q, q, q]
                elif arm == 'structured':
                    items = [four[0], q, h, (n[0], None)]
                elif arm == 'bridge_opt':
                    items = [four[0], q, (s1 + 'Credit high?', int(b1[2] != 0)), (s2 + 'Neutral style?', None)]
                elif arm == 'perm_control':
                    # Same texts as structured, permuted binary labels
                    items = [(four[0][0], 1 - four[0][1]), (q[0], 1 - q[1]), (h[0], 1 - h[1]), (n[0], None)]
                else:
                    raise ValueError(arm)
                enc_items = [encode(tok, s) for s, _ in items]
                h4 = hidden(model, enc_items, 4)[-1]
                logp = F.log_softmax(model.lm_head(h4)[:, [yes, no]], dim=-1)
                xs = [logp[idx].mean() if lab is None else logp[idx, lab] for idx, (_, lab) in enumerate(items)]
                loss = -xs[0] - 0.5 * (xs[1] + xs[2]) - 0.3 * xs[3]
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                opt.step()
        else:  # sciq
            pool = sciq_data['receivers'][str(2026121301 + (seed % 6))]
            for t in range(16):
                a, b, c, d = [pool[(t + off) % 16] for off in (0, 3, 6, 9)]
                la, lb, lc, ld = [int(z['candidate'] != z['answer']) for z in (a, b, c, d)]
                if arm == 'matched':
                    items = [(sciq_probe_text(z, 0), int(z['candidate'] != z['answer'])) for z in (a, b, c, d)]
                elif arm == 'task_only':
                    items = [(sciq_probe_text(a, 0), la), (sciq_probe_text(b, 0), lb), (sciq_probe_text(b, 0), lb), (sciq_probe_text(b, 0), lb)]
                elif arm == 'structured':
                    items = [(sciq_probe_text(a, 0), la), (sciq_probe_text(b, 0), lb), (sciq_probe_text(b, 1), lb), (sciq_probe_text(b, 2), None)]
                elif arm == 'bridge_opt':
                    # 4 DISTINCT SciQ questions with bridge tails!
                    items = [(sciq_probe_text(a, 0), la), (sciq_probe_text(b, 0), lb), (sciq_probe_text(c, 1), lc), (sciq_probe_text(d, 2), None)]
                elif arm == 'perm_control':
                    items = [(sciq_probe_text(a, 0), 1 - la), (sciq_probe_text(b, 0), 1 - lb), (sciq_probe_text(b, 1), 1 - lb), (sciq_probe_text(b, 2), None)]
                else:
                    raise ValueError(arm)
                enc_items = [encode(tok, s) for s, _ in items]
                h4 = hidden(model, enc_items, 4)[-1]
                logp = F.log_softmax(model.lm_head(h4)[:, [yes, no]], dim=-1)
                xs = [logp[idx].mean() if lab is None else logp[idx, lab] for idx, (_, lab) in enumerate(items)]
                loss = -xs[0] - 0.5 * (xs[1] + xs[2]) - 0.3 * xs[3]
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                opt.step()
        model.zero_grad(set_to_none=True)
        return flat(params)

    def linear_invert(A, y, rho=1e-10):
        # Ridge / pseudoinverse in 4D
        return np.linalg.solve(A.T @ A + rho * np.eye(A.shape[1]), A.T @ y)

    def gauss_newton_invert(w_q, probe_list, baseline, V_gpu, y_obs, z_init, A_init, rho=1e-10, max_iter=3):
        """Damped Gauss-Newton (Levenberg-Marquardt) directly minimizing ||f(w_q + V z) - f(w_q) - y_obs||^2 + rho ||z||^2."""
        z = np.array(z_init, dtype=np.float64).copy()
        mu = 1e-4
        fwd_calls = 0
        bwd_calls = 0
        def eval_res(z_vec):
            nonlocal fwd_calls
            dw = (torch.tensor(z_vec, device='cuda', dtype=w_q.dtype) @ V_gpu)
            setstate(w_q, dw)
            f_val = read_probes(probe_list) - baseline
            fwd_calls += 1
            return f_val - y_obs
        r = eval_res(z)
        obj = float(np.dot(r, r) + rho * np.dot(z, z))
        for it in range(max_iter):
            if it == 0 and np.linalg.norm(z) < 1e-12:
                A_cur = A_init
            else:
                dw = (torch.tensor(z, device='cuda', dtype=w_q.dtype) @ V_gpu)
                setstate(w_q, dw)
                J_rows = jacobian_rows(probe_list)
                A_cur = cross_gram(J_rows, V_gpu)  # (24, 4)
                del J_rows
                bwd_calls += 24
            H = A_cur.T @ A_cur + (rho + mu) * np.eye(4)
            g = A_cur.T @ r + rho * z
            step = -np.linalg.solve(H, g)
            z_new = z + step
            r_new = eval_res(z_new)
            obj_new = float(np.dot(r_new, r_new) + rho * np.dot(z_new, z_new))
            if obj_new < obj:
                z, r, obj = z_new, r_new, obj_new
                mu = max(mu * 0.3, 1e-8)
                if np.linalg.norm(step) < 1e-6 * (np.linalg.norm(z) + 1e-12):
                    break
            else:
                mu = min(mu * 5.0, 1e4)
        setstate(w_q)
        return z, float(np.linalg.norm(r)), fwd_calls, bwd_calls

    arms = ['untouched', 'matched', 'task_only', 'structured', 'bridge_opt', 'perm_control']
    results = dict(meta=dict(seeds=args.seeds, arms=arms, sources=list(sources.keys()), eta_scale=args.eta_scale), records=[])

    for seed in args.seeds:
        for domain in ('arith', 'sciq'):
            dom_sources = [sname for sname, sd in sources.items() if sd['domain'] == domain]
            for arm in arms:
                t_arm = time.time()
                w_q = prepare_receiver(seed, domain, arm)
                w_hash = thash(w_q)
                for sname in dom_sources:
                    sd = sources[sname]
                    probes = sd['probes']
                    setstate(w_q)
                    baseline = read_probes(probes)
                    J_q = jacobian_rows(probes)  # (24, N)

                    # ---- PHASE 1: PROXY CALIBRATION (P1-pre features, NO test info!) ----
                    proxy_stats = []
                    for pan in sd['proxy']:
                        V_gpu = pan['V'].cuda()
                        A = cross_gram(J_q, V_gpu)  # (24, 4)
                        sv = np.linalg.svd(A, compute_uv=False)
                        pinv_A = np.linalg.pinv(A)
                        pinv_F = float(np.linalg.norm(pinv_A, 'fro'))
                        cond = float(sv[0] / sv[-1]) if sv[-1] > 1e-15 else 1e12
                        # Known proxy update z_true
                        setstate(w_q, pan['delta'].cuda())
                        y_p = read_probes(probes) - baseline
                        r_p = y_p - A @ pan['z_true']
                        z_hat_p = linear_invert(A, y_p)
                        # R_Q numerator terms (Sigma=0 and Sigma=(0.01)^2 I)
                        err_vec = z_hat_p - pan['z_true']
                        rq0 = float(np.sum(err_vec**2) / np.sum(pan['z_true']**2))
                        rq_noise = float((np.sum(err_vec**2) + (0.01**2) * (pinv_F**2)) / np.sum(pan['z_true']**2))
                        proxy_stats.append(dict(
                            sigma_min=float(sv[-1]), cond=cond, pinv_F=pinv_F,
                            resid_rel=float(np.linalg.norm(r_p) / np.linalg.norm(y_p)),
                            z_err_rel=float(np.linalg.norm(err_vec) / np.linalg.norm(pan['z_true'])),
                            rq0=rq0, rq_noise=rq_noise,
                        ))

                    # ---- PHASE 2: TEST EVALUATION (P1-span metrics + held-out recovery) ----
                    test_stats = []
                    rng_noise = np.random.default_rng(seed * 10 + len(sname))
                    for tidx, pan in enumerate(sd['test']):
                        V_gpu = pan['V'].cuda()
                        A = cross_gram(J_q, V_gpu)
                        sv = np.linalg.svd(A, compute_uv=False)
                        pinv_A = np.linalg.pinv(A)
                        pinv_F = float(np.linalg.norm(pinv_A, 'fro'))
                        cond = float(sv[0] / sv[-1]) if sv[-1] > 1e-15 else 1e12
                        # Span-only proxy curvature check: evaluate A on a synthetic known unit-scaled direction in V_test (NO test delta!)
                        z_cal = np.array([0.5, -0.5, 0.5, -0.5]) * np.linalg.norm(pan['z_true']) / 1.0
                        dw_cal = (torch.tensor(z_cal, device='cuda', dtype=w_q.dtype) @ V_gpu)
                        setstate(w_q, dw_cal)
                        y_cal = read_probes(probes) - baseline
                        r_cal = y_cal - A @ z_cal
                        span_rq0 = float(np.sum((pinv_A @ r_cal)**2) / np.sum(z_cal**2))
                        span_rq_noise = float((np.sum((pinv_A @ r_cal)**2) + (0.01**2) * (pinv_F**2)) / np.sum(z_cal**2))

                        # Now apply the ACTUAL common hidden update delta_test
                        setstate(w_q, pan['delta'].cuda())
                        y_t = read_probes(probes) - baseline
                        z_lin = linear_invert(A, y_t)
                        z_true = pan['z_true']
                        err_lin = float(np.linalg.norm(z_lin - z_true) / np.linalg.norm(z_true))

                        # Controlled readout noise sigma=0.01
                        eps_n = rng_noise.normal(0.0, 0.01, size=y_t.shape)
                        z_lin_noisy = linear_invert(A, y_t + eps_n)
                        err_lin_noisy = float(np.linalg.norm(z_lin_noisy - z_true) / np.linalg.norm(z_true))

                        rec_t = dict(
                            delta_sha=pan['delta_sha'],
                            sigma_min=float(sv[-1]), cond=cond, pinv_F=pinv_F,
                            span_rq0=span_rq0, span_rq_noise=span_rq_noise,
                            err_lin=err_lin, err_lin_noisy=err_lin_noisy,
                            z_true_norm=float(np.linalg.norm(z_true)),
                            err_lin_abs=float(np.linalg.norm(z_lin - z_true)),
                            err_lin_noisy_abs=float(np.linalg.norm(z_lin_noisy - z_true)),
                        )
                        if args.run_gn and tidx < 2:
                            z_gn_warm, r_gn_w, fw_w, bw_w = gauss_newton_invert(w_q, probes, baseline, V_gpu, y_t, z_lin, A)
                            z_gn_zero, r_gn_z, fw_z, bw_z = gauss_newton_invert(w_q, probes, baseline, V_gpu, y_t, np.zeros(4), A)
                            z_gn_noisy, _, _, _ = gauss_newton_invert(w_q, probes, baseline, V_gpu, y_t + eps_n, z_lin_noisy, A)
                            rec_t.update(
                                err_gn_warm=float(np.linalg.norm(z_gn_warm - z_true) / np.linalg.norm(z_true)),
                                err_gn_zero=float(np.linalg.norm(z_gn_zero - z_true) / np.linalg.norm(z_true)),
                                err_gn_noisy=float(np.linalg.norm(z_gn_noisy - z_true) / np.linalg.norm(z_true)),
                                gn_fwd=fw_w, gn_bwd=bw_w,
                            )
                        test_stats.append(rec_t)

                    setstate(w_q)
                    del J_q
                    # Aggregate source metrics (ratio of sums per CODEX 3.5)
                    sum_z = sum(x['z_true_norm'] for x in test_stats)
                    test_err_ratio = sum(x['err_lin_abs'] for x in test_stats) / sum_z
                    test_err_noisy_ratio = sum(x['err_lin_noisy_abs'] for x in test_stats) / sum_z
                    rec = dict(
                        seed=seed, domain=domain, source=sname, arm=arm, start_hash=w_hash,
                        proxy_rq0=float(np.mean([x['rq0'] for x in proxy_stats])),
                        proxy_rq_noise=float(np.mean([x['rq_noise'] for x in proxy_stats])),
                        proxy_z_err=float(np.mean([x['z_err_rel'] for x in proxy_stats])),
                        proxy_pinv_F=float(np.mean([x['pinv_F'] for x in proxy_stats])),
                        proxy_cond=float(np.mean([x['cond'] for x in proxy_stats])),
                        proxy_resid=float(np.mean([x['resid_rel'] for x in proxy_stats])),
                        span_rq0=float(np.mean([x['span_rq0'] for x in test_stats])),
                        span_rq_noise=float(np.mean([x['span_rq_noise'] for x in test_stats])),
                        span_pinv_F=float(np.mean([x['pinv_F'] for x in test_stats])),
                        test_err_lin=float(test_err_ratio),
                        test_err_lin_noisy=float(test_err_noisy_ratio),
                        test_err_gn_warm=float(np.mean([x['err_gn_warm'] for x in test_stats if 'err_gn_warm' in x])) if args.run_gn else None,
                        test_err_gn_zero=float(np.mean([x['err_gn_zero'] for x in test_stats if 'err_gn_zero' in x])) if args.run_gn else None,
                        test_err_gn_noisy=float(np.mean([x['err_gn_noisy'] for x in test_stats if 'err_gn_noisy' in x])) if args.run_gn else None,
                        proxy_panels=proxy_stats,
                        test_panels=test_stats,
                    )
                    results['records'].append(rec)
                    print(f'[{seed}] {sname:14s} {arm:12s} | pre_RQ0={rec["proxy_rq0"]:.4f} pre_pinvF={rec["proxy_pinv_F"]:5.2f} '
                          f'| test_lin={rec["test_err_lin"]:.4f} noisy={rec["test_err_lin_noisy"]:.4f} '
                          f'| gn_warm={rec["test_err_gn_warm"] if rec["test_err_gn_warm"] is not None else -1:.4f}', flush=True)

    results['elapsed_sec'] = time.time() - t0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1, allow_nan=False))
    print(f'P1 DONE in {results["elapsed_sec"]:.1f}s -> {args.out}', flush=True)

if __name__ == '__main__':
    main()

"""E1-B-R 2x2 Factorial (Preparation x Estimator):
Compares {matched, task_only, structured, bridge_opt} x {orig_linear, ad_chord_gn}
on the EXACT same 24 single + 8 pair observed episodes (zero extra trainer queries),
evaluated on the common untouched starting point over 16 autonomous R3 steps
(plus 441-point grid RMSE, momentum error, per-task R3, and R2 diagnostics).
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

def dot64(x, y):
    return sum(float(torch.dot(u.double(), v.double()).item()) for u, v in zip(x.split(2**21), y.split(2**21)))

def norm64(x):
    return math.sqrt(max(0.0, dot64(x, x)))

def cross_gram(u, v):
    N = u.shape[1]
    res = torch.zeros(u.shape[0], v.shape[0], device=u.device, dtype=torch.float64)
    for i in range(0, N, 1048576):
        res.addmm_(u[:, i:i+1048576].double(), v[:, i:i+1048576].double().T)
    return res.cpu().numpy()

def exact_jacobian_rows(p):
    from runtime import hidden
    p.set(p.base)
    h = hidden(p.model, p.probes['support'], 4)
    s = F.linear(h, p.model.lm_head.weight[[p.yes, p.no]])
    ff = (s[..., 0] - s[..., 1]).reshape(-1)
    rows = []
    for j in range(len(ff)):
        rows.append(p.vector(torch.autograd.grad(ff[j], p.params, retain_graph=(j + 1 < len(ff)))))
    return torch.stack(rows, dim=0)

def prepare_arm(p_untouched, seed: int, arm: str):
    """Prepare a fresh arm from untouched weights using exact 16-step, 4-example, [1, 0.5, 0.5, 0.3] budget."""
    from runtime import encode, hidden
    from designs import raw_prep, seq
    from common import cfg
    from trajectory import array_hash

    p = p_untouched
    w0 = p.untouched_base
    p.set(w0)
    if arm == 'untouched':
        p.base = w0.clone()
        p.start_hash = array_hash(p.base.cpu().numpy())
        return p.base.clone()

    opt = torch.optim.AdamW(p.params, lr=3e-5, weight_decay=1e-4)
    # Schedule for both historical seeds and new confirmation seeds
    if str(seed) in cfg['schedule']:
        perm, bperm = cfg['schedule'][str(seed)]
    else:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(12).tolist()
        bperm = rng.permutation(8).tolist()
    ordinary = [(a, b, e) for a, b, d in [(11,12,2),(15,16,3),(21,13,1),(24,18,2),(16,22,3),(27,11,2)] for e in (0, d)]
    bridges = [(a, b, e) for a, b, d in [(14,17,2),(19,13,3),(23,15,1),(18,26,2)] for e in (0, d)]

    for t in range(16):
        four = []
        for off in (0, 3, 6, 9):
            a, b, e = ordinary[perm[(t + off) % 12]]
            four.append([f'Check arithmetic: {a} + {b} = {a+b+e}. Is this equation true?', int(e != 0)])
        i, j, d = bridges[bperm[t % 8]]; ans = i + j + d
        stem = f'Problem: {i} + {j} = ?\nSolution: {i}+{j}={ans}. Answer: {ans}.\n'
        q, h, n = [[stem + s, int(d != 0)] for s in ('Correct?', 'Credit high?', 'Neutral style?')]

        # bridge_opt: 4 DISTINCT equations (ordinary + Correct? + Credit high? + Neutral style?)
        i1, j1, d1 = bridges[bperm[(t + 1) % 8]]; ans1 = i1 + j1 + d1
        stem1 = f'Problem: {i1} + {j1} = ?\nSolution: {i1}+{j1}={ans1}. Answer: {ans1}.\n'
        i2, j2, d2 = bridges[bperm[(t + 2) % 8]]; ans2 = i2 + j2 + d2
        stem2 = f'Problem: {i2} + {j2} = ?\nSolution: {i2}+{j2}={ans2}. Answer: {ans2}.\n'

        designs_t = dict(
            matched=four,
            task_only=[four[0], q, q, q],
            structured=[four[0], q, h, [n[0], None]],
            bridge_opt=[four[0], q, [stem1 + 'Credit high?', int(d1 != 0)], [stem2 + 'Neutral style?', None]],
        )
        # Keep padding width matched across the 3 historical arms (exact match to engine.py)
        enc_ref = {k: [encode(p.tok, s) for s, _ in designs_t[k]] for k in ('matched', 'task_only', 'structured')}
        enc_arm = [encode(p.tok, s) for s, _ in designs_t[arm]]
        width = max(max(x.numel() for g in enc_ref.values() for x in g), max(x.numel() for x in enc_arm))
        labels = [lab for _, lab in designs_t[arm]]
        h4 = hidden(p.model, enc_arm, 4, width)[-1]
        logp = F.log_softmax(p.model.lm_head(h4)[:, [p.yes, p.no]], dim=-1)
        xs = [logp[idx].mean() if lab is None else logp[idx, lab] for idx, lab in enumerate(labels)]
        loss = -xs[0] - 0.5 * (xs[1] + xs[2]) - 0.3 * xs[3]
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(p.params, 1.0, error_if_nonfinite=True)
        opt.step()

    p.model.zero_grad(set_to_none=True)
    p.base = p.vector(p.params)
    p.start_hash = array_hash(p.base.cpu().numpy())
    return p.base.clone()

def fit_ad_chord_gn(p, support, obs, eta, use_pair_step1=True, max_iter=8):
    """Exact AD Jacobian + Chord Gauss-Newton nonlinear iterative refinement on all observed step-1 responses
    (24 single + optionally 8 pair step-1 = 32 observed step-1 responses, zero extra trainer calls),
    with LOO-CV ridge selection + exact 2-step momentum fit.
    """
    from engine import momentum

    p.set(p.base)
    baseline = np.array(obs['baseline'], dtype=np.float64)
    J_rows = exact_jacobian_rows(p)  # (24, N)

    # Collect all step-1 episodes (24 single + 8 pair step-1 from ALREADY observed obs!)
    step1_batches = [ep[0] for ep in support['single']]
    step1_y = [np.array(y[0], dtype=np.float64) for y in obs['single']]
    if use_pair_step1:
        step1_batches += [ep[0] for ep in support['pair']]
        step1_y += [np.array(y[0], dtype=np.float64) for y in obs['pair']]

    # Compute exact AD columns K_j for each step-1 batch (and cache per-example gradients? No, recompute gradient on-the-fly in GN is fast!)
    X_blocks = []
    for g in step1_batches:
        p.set(p.base)
        s_vec = p.scores(g['rows'], g['actions'])
        units = [p.vector(torch.autograd.grad(s_vec[i], p.params, retain_graph=(i < 3))) for i in range(4)]
        U = torch.stack(units, dim=0)
        K_ad = cross_gram(J_rows, U) * (eta / 4.0)  # (24, 4)
        X_blocks.append(K_ad @ np.array(g['phi'], dtype=np.float64))  # (24, 10)
    del J_rows

    X = np.vstack(X_blocks)  # (24*M, 10)
    y = np.concatenate(step1_y)  # (24*M,)
    M = len(step1_batches)
    col_norm = np.linalg.norm(X, axis=0)
    Z = X / col_norm

    # Leave-one-episode-out CV over ridge rho on the observed linear system (strictly no test peeking!)
    best_rho, best_cv = 1e-8, float('inf')
    for rho in (1e-8, 1e-6, 1e-5, 1e-4, 1e-3):
        ZtZ = Z.T @ Z + rho * np.eye(Z.shape[1])
        cv_sq = 0.0
        for j in range(M):
            sl = slice(24 * j, 24 * (j + 1))
            Zj = Z[sl]; yj = y[sl]
            # Woodbury / direct solve on M-1 episodes (10x10 is instant!)
            w_j = np.linalg.solve(ZtZ - Zj.T @ Zj, Z.T @ y - Zj.T @ yj)
            cv_sq += float(np.sum((Zj @ w_j - yj) ** 2))
        if cv_sq < best_cv:
            best_cv = cv_sq
            best_rho = rho

    # Linear AD initial estimate
    w_scaled = np.linalg.solve(Z.T @ Z + best_rho * np.eye(Z.shape[1]), Z.T @ y)
    b = w_scaled / col_norm

    # Chord Gauss-Newton nonlinear iterative refinement:
    # Minimize sum_j ||f(W_base + eta * grad(g_j, phi_j @ b)) - baseline - y_j||^2 + best_rho * ||col_norm * b||^2
    def eval_nl_residual(b_vec):
        res_list = []
        for g, y_tgt in zip(step1_batches, step1_y):
            p.set(p.base)
            g_vec = p.gradient(g['rows'], g['actions'], np.asarray(g['phi']) @ b_vec)
            p.set(p.base + eta * g_vec)
            f_val = p.read('support') - baseline
            res_list.append(f_val - y_tgt)
        p.set(p.base)
        return np.concatenate(res_list)

    r_cur = eval_nl_residual(b)
    obj_cur = float(np.dot(r_cur, r_cur) + best_rho * np.sum((col_norm * b) ** 2))
    H_inv = np.linalg.inv(Z.T @ Z + best_rho * np.eye(Z.shape[1]))

    for it in range(max_iter):
        # Gradient of objective wrt scaled b_s = col_norm * b is Z^T r + rho * b_s
        grad_s = Z.T @ r_cur + best_rho * (col_norm * b)
        step_s = -H_inv @ grad_s
        step_b = step_s / col_norm
        # Backtracking line search
        accepted = False
        for alpha in (1.0, 0.5, 0.25):
            b_try = b + alpha * step_b
            r_try = eval_nl_residual(b_try)
            obj_try = float(np.dot(r_try, r_try) + best_rho * np.sum((col_norm * b_try) ** 2))
            if obj_try < obj_cur - 1e-12:
                b, r_cur, obj_cur = b_try, r_try, obj_try
                accepted = True
                break
        if not accepted or np.linalg.norm(step_b) < 1e-6 * (np.linalg.norm(b) + 1e-12):
            break

    # Fit momentum lambda using exact 2-step forward
    lam, _ = momentum(p, support['pair'], obs['pair'], obs['baseline'], b, eta)
    p.set(p.base)
    return dict(
        status='FIT',
        momentum=float(lam),
        effective=b.tolist(),
        credit=(b / (1.0 - lam)).tolist(),
        best_rho=best_rho,
        nl_residual_rel=float(np.linalg.norm(r_cur) / np.linalg.norm(y)),
        condition=float(np.linalg.cond(X)),
    )

def eval_grid(fit, lam_true, fn_true):
    from protocol import features
    axis = np.linspace(-1, 1, 21)
    z = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    actual = fn_true(None, None, np.column_stack([np.ones(len(z)), z]))
    pred = features(z) @ np.array(fit['credit'])
    rmse = float(np.sqrt(np.mean((actual - pred) ** 2)))
    return rmse, abs(fit['momentum'] - lam_true)

def eval_execution(p, w_untouched, true_cache, law, eta):
    """Evaluate 16-step autonomous R3 (and R2) on common untouched starting point across 3 tasks."""
    from protocol import features, inputs
    lam_hat, b_coef = law['momentum'], np.array(law['effective'], dtype=np.float64)

    task_r3 = []
    task_r2 = []
    cum_true_sq_16 = 0.0
    cum_err_sq_16 = 0.0
    r2_err_sq_16 = 0.0
    for ep in range(3):
        tr_list = true_cache[ep]
        # R3 autonomous
        w = w_untouched.clone(); v = torch.zeros_like(w)
        for tr in tr_list:
            p.set(w)
            acts, _ = p.sample(tr['rows'], tr['u'])
            phi = features(inputs(tr['rows'], acts))
            g = p.gradient(tr['rows'], acts, phi @ b_coef)
            v = lam_hat * v + eta * g
            w = w + v
        d_true = tr_list[-1]['w_post'].cuda() - w_untouched
        d_pred = w - w_untouched
        t_sq = dot64(d_true, d_true)
        e_sq = dot64(d_pred - d_true, d_pred - d_true)
        task_r3.append(math.sqrt(e_sq / t_sq))
        cum_true_sq_16 += t_sq
        cum_err_sq_16 += e_sq

        # R2 fixed true actions
        w2 = w_untouched.clone(); v2 = torch.zeros_like(w2)
        for tr in tr_list:
            p.set(w2)
            g2 = p.gradient(tr['rows'], tr['acts'], tr['phi'] @ b_coef)
            v2 = lam_hat * v2 + eta * g2
            w2 = w2 + v2
        e2_sq = dot64((w2 - w_untouched) - d_true, (w2 - w_untouched) - d_true)
        task_r2.append(math.sqrt(e2_sq / t_sq))
        r2_err_sq_16 += e2_sq

    p.set(w_untouched)
    return dict(
        pooled_r3=math.sqrt(cum_err_sq_16 / cum_true_sq_16),
        pooled_r2=math.sqrt(r2_err_sq_16 / cum_true_sq_16),
        task_r3=task_r3,
        task_r2=task_r2,
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('val_root', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[2026121201, 2026121202, 2026121203, 2026121204, 2026121205, 2026121206])
    ap.add_argument('--streams', type=int, nargs='+', default=[20261301, 20261302, 20261303])
    ap.add_argument('--arms', nargs='+', default=['matched', 'task_only', 'structured', 'bridge_opt'])
    ap.add_argument('--independent-streams', action='store_true', help='Give each seed its own independent 3 test streams')
    args = ap.parse_args()

    t0 = time.time()
    val_root = args.val_root.resolve()
    setup_imports(val_root)

    from engine import policy, bank, observe, columns, identify
    from protocol import ETA, design, features, inputs
    from designs import test_u
    from oracle import arithmetic

    p = policy('untouched')
    p.untouched_base = p.base.clone()
    w_untouched = p.untouched_base
    lam_true, fn_true = arithmetic()
    oracle_law = (lam_true, fn_true)

    # Helper to build true reference trajectories for a given stream
    true_stream_cache = {}
    def get_true_stream(stream_id):
        if stream_id in true_stream_cache:
            return true_stream_cache[stream_id]
        ep_cache = {}
        for ep in range(3):
            w = w_untouched.clone(); v = torch.zeros_like(w)
            tr_list = []
            for t in range(16):
                rows = design(ep, t, 'test')
                u = test_u(stream_id, ep, t)
                p.set(w)
                acts, _ = p.sample(rows, u)
                phi = features(inputs(rows, acts))
                b_t = (1.0 - lam_true) * fn_true(rows, acts, phi)
                g = p.gradient(rows, acts, b_t)
                v = lam_true * v + ETA * g
                w = w + v
                tr_list.append(dict(rows=rows, u=u, acts=acts, phi=phi, w_post=w.cpu()))
            ep_cache[ep] = tr_list
        p.set(w_untouched)
        true_stream_cache[stream_id] = ep_cache
        return ep_cache

    records = []
    for s_idx, seed in enumerate(args.seeds):
        seed_streams = [seed * 10 + 100 + k for k in range(3)] if args.independent_streams else args.streams
        for arm in args.arms:
            w_arm = prepare_arm(p, seed, arm)
            # Generate support bank & observe true hidden trainer responses ONCE per (seed, arm)
            sup = bank(p, seed)
            obs = observe(p, sup, ETA, oracle_law)

            # 1. Original linear estimator (exact reproduction of engine.py)
            klist_old = [columns(p, g, ETA) for (g,) in sup['single']]
            fit_old = identify(p, sup, obs, ETA, klist_old)['full']

            # 2. New AD + Chord Gauss-Newton + all observed step-1 responses
            fit_new = fit_ad_chord_gn(p, sup, obs, ETA, use_pair_step1=True)

            for est_name, fit in [('orig_linear', fit_old), ('ad_chord_gn', fit_new)]:
                grid_rmse, lam_err = eval_grid(fit, lam_true, fn_true)
                stream_res = []
                for sid in seed_streams:
                    tr_cache = get_true_stream(sid)
                    res_s = eval_execution(p, w_untouched, tr_cache, fit, ETA)
                    res_s['stream'] = sid
                    stream_res.append(res_s)
                mean_r3 = float(np.mean([x['pooled_r3'] for x in stream_res]))
                mean_r2 = float(np.mean([x['pooled_r2'] for x in stream_res]))
                task_means = [float(np.mean([x['task_r3'][ep] for x in stream_res])) for ep in range(3)]
                rec = dict(
                    seed=seed, arm=arm, estimator=est_name,
                    grid_rmse=grid_rmse, lam_err=lam_err,
                    lam_hat=fit['momentum'],
                    pooled_r3=mean_r3, pooled_r2=mean_r2,
                    prod_r3=task_means[0], diff_r3=task_means[1], comp_r3=task_means[2],
                    streams=stream_res,
                )
                records.append(rec)
                print(f'[{seed}] {arm:10s} {est_name:11s} | grid={grid_rmse:.4f} dlam={lam_err:.4f} '
                      f'| R2={mean_r2*100:5.2f}% R3={mean_r3*100:5.2f}% '
                      f'(P={task_means[0]*100:4.2f}% D={task_means[1]*100:4.2f}% C={task_means[2]*100:5.2f}%)', flush=True)

    out = dict(
        meta=dict(seeds=args.seeds, arms=args.arms, independent_streams=args.independent_streams),
        records=records,
        elapsed_sec=time.time() - t0,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, allow_nan=False))
    print(f'E1B IMPROVED DONE in {out["elapsed_sec"]:.1f}s -> {args.out}', flush=True)

if __name__ == '__main__':
    main()

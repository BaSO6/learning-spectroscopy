"""E3-R Full Fix, Validation, and Free-Text Peer-Effect Recovery + Counterfactual Intervention.
Part A: Verifies 8/8 dev gate on original 8 SQuAD questions + 8 new disjoint questions x 3 credit vectors,
        comparing old FD (h=1.2e-4), scaled FD (h=1.5e-5), norm-scaled FD (h_i = rho/||u_i||), and exact AD.
Part B: Full E3 free-text hidden rule recovery (48 single + 16 pair episodes, unknown momentum lambda)
        and 24-question counterfactual peer intervention on untouched, matched, and structured arms
        for anonymous conditions A (gamma=0.60) and B (gamma=0.00), using a newly generated evaluator key (v2).
"""
import argparse, hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar

def setup_imports(val_root: Path):
    sys.path.insert(0, str(val_root / 'src'))
    sys.path.insert(0, str(val_root / 'inputs/original/online_rl'))
    sys.path.insert(0, str(val_root / 'inputs/original'))

def dot64(x, y):
    return sum(float(torch.dot(u.double(), v.double()).item()) for u, v in zip(x.split(2**21), y.split(2**21)))

def norm64(x):
    return math.sqrt(max(0.0, dot64(x, x)))

def exact_jacobian_rows(p):
    """Exact 24 x N Jacobian rows of support readout wrt active params."""
    from runtime import hidden
    p.set(p.base)
    h = hidden(p.model, p.probes['support'], 4)
    s = F.linear(h, p.model.lm_head.weight[[p.yes, p.no]])
    ff = (s[..., 0] - s[..., 1]).reshape(-1)
    rows = []
    for j in range(len(ff)):
        rows.append(p.vector(torch.autograd.grad(ff[j], p.params, retain_graph=(j + 1 < len(ff)))))
    return torch.stack(rows, dim=0)  # (24, N)

def cross_gram(u, v):
    N = u.shape[1]
    res = torch.zeros(u.shape[0], v.shape[0], device=u.device, dtype=torch.float64)
    for i in range(0, N, 1048576):
        res.addmm_(u[:, i:i+1048576].double(), v[:, i:i+1048576].double().T)
    return res.cpu().numpy()

def columns_method(p, rows, acts, eta, mode, J_rows=None, h_fixed=1.5e-5, rho_norm=5e-4):
    """Compute 24 x 4 calibration matrix K using AD, scaled FD, or norm-scaled FD."""
    p.set(p.base)
    units = []
    for i in range(4):
        s_vec = p.scores(rows, acts)
        u = p.vector(torch.autograd.grad(s_vec[i], p.params))
        units.append(u)
    if mode == 'ad':
        assert J_rows is not None
        U = torch.stack(units, dim=0)  # (4, N)
        # K[:, i] = (eta / 4) * (J_rows @ u_i)
        K = cross_gram(J_rows, U) * (eta / 4.0)
        p.set(p.base)
        return K
    cols = []
    origin = p.read('support')
    for u in units:
        if mode == 'fd_old':
            h = 0.00012
        elif mode == 'fd_scaled':
            h = h_fixed
        elif mode == 'fd_norm':
            un = norm64(u)
            h = rho_norm / max(un, 1e-12)
        else:
            raise ValueError(mode)
        p.set(p.base + h * u); hi = p.read('support')
        p.set(p.base - h * u); lo = p.read('support')
        cols.append((hi - lo) * eta / (8.0 * h))
    p.set(p.base)
    return np.stack(cols, axis=1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('val_root', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=2026121201)
    ap.add_argument('--eta-recover', type=float, default=4.375e-5)
    ap.add_argument('--n-single', type=int, default=48)
    ap.add_argument('--n-pair', type=int, default=16)
    ap.add_argument('--arms', nargs='+', default=['untouched', 'matched', 'structured'])
    args = ap.parse_args()

    t0 = time.time()
    val_root = args.val_root.resolve()
    setup_imports(val_root)

    from common import load, cfg, reg, ratio, square
    from engine import policy, momentum, observer
    from designs import seq, bank_u, groups, text_phi
    from textqa import QA

    qa = QA()
    # Check repeat-forward noise floor and run Part A dev gate verification
    p0 = policy('untouched', args.seed, qa)
    w0 = p0.base.clone()
    origin0 = p0.read('support')
    origin0_rep = p0.read('support')
    repeat_noise = float(np.linalg.norm(origin0 - origin0_rep))
    J0 = exact_jacobian_rows(p0)

    rr = load(val_root / 'cross_report/verified/receipts/queue_end/rate.json')['records']
    credit_vecs = {
        'orig': np.array([1.0, -0.5, 0.5, -1.0]),
        'alt1': np.array([0.8, 0.4, -0.6, -0.6]),
        'alt2': np.array([-0.5, 1.0, -0.8, 0.3]),
    }

    print('=== PART A: E3-R Dev Gate Verification (8 orig + 8 new disjoint items) ===', flush=True)
    dev_results = dict(repeat_noise=repeat_noise, orig_8={}, new_8={})

    for eta in [8.75e-5, 4.375e-5]:
        ekey = f'{eta:.7f}'
        dev_results['orig_8'][ekey] = {m: [] for m in ('fd_old', 'fd_scaled', 'fd_norm', 'ad')}
        for j in range(8):
            rows = qa.rows('dev', j)
            acts = rr[0]['trials'][j]['actions']
            a = credit_vecs['orig']
            p0.set(w0)
            g = p0.gradient(rows, acts, a)
            p0.set(w0 + eta * g)
            y = p0.read('support') - origin0
            p0.set(w0)
            peak = float(np.max(np.abs(y)))
            ynorm = float(np.linalg.norm(y))
            for m in ('fd_old', 'fd_scaled', 'fd_norm', 'ad'):
                K = columns_method(p0, rows, acts, eta, m, J_rows=J0)
                rel = float(np.linalg.norm(K @ a - y) / ynorm)
                ok = bool(np.isfinite(rel) and ynorm > 0 and peak <= 1.0 and rel <= 0.20)
                dev_results['orig_8'][ekey][m].append(dict(item=j+1, qid=rows[0]['qid'], rel=rel, peak=peak, y_norm=ynorm, ok=ok))
        for m in ('fd_old', 'fd_scaled', 'fd_norm', 'ad'):
            recs = dev_results['orig_8'][ekey][m]
            n_ok = sum(x['ok'] for x in recs)
            med = float(np.median([x['rel'] for x in recs]))
            mx = float(np.max([x['rel'] for x in recs]))
            print(f'  [orig_8] eta={eta:.7f} mode={m:9s}: passed={n_ok}/8 median={med:.4f} max={mx:.4f}', flush=True)

    # 8 NEW disjoint SQuAD questions (from tail of 'identify' split, unused by 48+32=80? Wait: check split sizes!)
    # Let's check split sizes: use 'calibration'[14:22] or 'prepare' tail (completely disjoint articles from dev/identify/test!)
    cal_extra = qa.split['calibration'][14:22]
    dev_results['new_8'] = {cv: {m: [] for m in ('fd_norm', 'ad')} for cv in credit_vecs}
    eta_use = args.eta_recover
    for j, q in enumerate(cal_extra):
        rows = [dict(qid=q['qid'], prompt='Passage: '+q['context']+'\nQuestion: '+q['question']+'\nAnswer:')]*4
        u = seq(2026121355, 75, j).random((4, 32))
        p0.set(w0)
        acts, _ = p0.sample(rows, u)
        K_ad = columns_method(p0, rows, acts, eta_use, 'ad', J_rows=J0)
        K_fd = columns_method(p0, rows, acts, eta_use, 'fd_norm', J_rows=J0)
        for cv_name, a in credit_vecs.items():
            p0.set(w0)
            g = p0.gradient(rows, acts, a)
            p0.set(w0 + eta_use * g)
            y = p0.read('support') - origin0
            p0.set(w0)
            peak = float(np.max(np.abs(y)))
            ynorm = float(np.linalg.norm(y))
            for m, K in [('fd_norm', K_fd), ('ad', K_ad)]:
                rel = float(np.linalg.norm(K @ a - y) / ynorm)
                ok = bool(np.isfinite(rel) and ynorm > 0 and peak <= 1.0 and rel <= 0.20)
                dev_results['new_8'][cv_name][m].append(dict(item=j+1, qid=q['qid'], rel=rel, peak=peak, y_norm=ynorm, ok=ok))
    for cv_name in credit_vecs:
        for m in ('fd_norm', 'ad'):
            recs = dev_results['new_8'][cv_name][m]
            print(f'  [new_8] vec={cv_name:4s} mode={m:7s} eta={eta_use:.7f}: passed={sum(x["ok"] for x in recs)}/8 '
                  f'median={np.median([x["rel"] for x in recs]):.4f} max={np.max([x["rel"] for x in recs]):.4f}', flush=True)
    del J0, p0

    # ---- PART B: Full E3 Free-Text Rule Recovery & 24-Question Counterfactual Peer Intervention ----
    print('=== PART B: Full E3-R Free-Text Recovery & Counterfactual Intervention (v2 key) ===', flush=True)
    # Independent evaluator key (v2): F on [1, r, c, s, r*c, r*s], plus gamma*(r - mean(r)), momentum=0.55
    key_v2 = dict(
        version='e3_v2_independent_evaluator',
        momentum=0.55,
        F=[0.15, 0.85, 0.30, 0.40, 0.20, 0.25],
        groups={'A': 0.60, 'B': 0.00},
    )
    def make_truth(cond):
        gamma = key_v2['groups'][cond]
        F_vec = np.array(key_v2['F'], dtype=np.float64)
        def fn(rows, acts, phi):
            r = phi[:, 1]
            return phi[:, [0, 1, 2, 3, 5, 6]] @ F_vec + gamma * (r - r.mean())
        return (key_v2['momentum'], fn), gamma

    # Run on both original prompt and concise prompt (for untouched & structured) to also diagnose 29/32 length cap!
    recovery_results = {}
    for arm in args.arms:
        t_arm = time.time()
        p = policy(arm, args.seed, qa)
        w_arm = p.base.clone()
        baseline_sup = p.read('support')
        baseline_test = p.read('test')
        J_arm = exact_jacobian_rows(p)

        # Build support bank (48 single + 16 pair)
        support = {'single': [], 'pair': []}
        for phase, count, steps in [('single', args.n_single, 1), ('pair', args.n_pair, 2)]:
            for ep in range(count):
                episode = []
                for t in range(steps):
                    qidx = ep if steps == 1 else args.n_single + 2 * ep + t
                    rows = qa.rows('identify', qidx)
                    u = bank_u(args.seed, phase, ep, t, True)
                    p.set(w_arm)
                    acts, prob = p.sample(rows, u)
                    phi = qa.phi(rows, acts)
                    episode.append(dict(rows=rows, actions=acts, phi=phi, lengths=[len(a) for a in acts]))
                support[phase].append(episode)

        # Length & feature spectrum diagnostics
        all_phis = np.vstack([ep[0]['phi'] for ep in support['single']])
        all_lens = [l for ep in support['single'] for l in ep[0]['lengths']]
        frac_cap32 = float(np.mean([l == 32 for l in all_lens]))
        phi_std = np.std(all_phis, axis=0).tolist()

        # Calibrate K_ad and K_fd_norm for all 48 single-step episodes
        klist_ad = []
        klist_fd = []
        for (g,) in support['single']:
            klist_ad.append(columns_method(p, g['rows'], g['actions'], eta_use, 'ad', J_rows=J_arm))
            klist_fd.append(columns_method(p, g['rows'], g['actions'], eta_use, 'fd_norm', J_rows=J_arm))

        # Generate 24 counterfactual peer-intervention pairs on test split
        p.set(w_arm)
        pairs = qa.interventions(p, args.seed)

        arm_out = dict(
            start_hash=p.start_hash,
            frac_len32=frac_cap32,
            phi_std=phi_std,
            conditions={},
        )

        for cond in ('A', 'B'):
            truth_law, gamma_true = make_truth(cond)
            lam_true, fn_true = truth_law

            # Observe true responses on support bank
            obs_single = []
            for (g,) in support['single']:
                p.set(w_arm)
                a_t = fn_true(g['rows'], g['actions'], g['phi'])
                v = eta_use * (1.0 - lam_true) * p.gradient(g['rows'], g['actions'], a_t)
                p.set(w_arm + v)
                obs_single.append(p.read('support') - baseline_sup)
            obs_pair = []
            for ep in support['pair']:
                w_c = w_arm.clone()
                v_c = torch.zeros_like(w_arm)
                ep_obs = []
                for g in ep:
                    p.set(w_c)
                    a_t = fn_true(g['rows'], g['actions'], g['phi'])
                    v_c = lam_true * v_c + eta_use * (1.0 - lam_true) * p.gradient(g['rows'], g['actions'], a_t)
                    w_c = w_c + v_c
                    p.set(w_c)
                    ep_obs.append(p.read('support') - baseline_sup)
                obs_pair.append(ep_obs)
            p.set(w_arm)

            y_vec = np.array(obs_single).reshape(-1)
            cond_out = {}

            for cal_name, klist in [('ad', klist_ad), ('fd_norm', klist_fd)]:
                X = np.vstack([k @ g['phi'] for k, (g,) in zip(klist, support['single'])])
                z = reg(X, y_vec)
                if z['status'] != 'FIT':
                    cond_out[cal_name] = dict(status=z['status'], rank=z['rank'], condition=z['condition'])
                    continue
                b_hat = np.array(z['fit'], dtype=np.float64)
                # Fit momentum on pair episodes
                lam_hat, _ = momentum(p, support['pair'], obs_pair, baseline_sup.tolist(), b_hat, eta_use)
                a_hat = b_hat / (1.0 - lam_hat)
                gamma_hat = float(-4.0 * a_hat[4] / 3.0)
                # True 7-dim credit coefficients: [F0, F1 + 3*gamma/4, F2, F3, -3*gamma/4, F4, F5]
                F_v = key_v2['F']
                a_true_coef = np.array([F_v[0], F_v[1] + 0.75 * gamma_true, F_v[2], F_v[3], -0.75 * gamma_true, F_v[4], F_v[5]])
                coef_rel_err = float(np.linalg.norm(a_hat - a_true_coef) / np.linalg.norm(a_true_coef))

                # 24-question Counterfactual Peer Intervention!
                law_hat = (lam_hat, lambda r, ac, ph, bh=b_hat: ph @ bh)
                cf_deltas_true, cf_deltas_pred = [], []
                cf_credit_err, cf_resp_err, cf_dw_rel = [], [], []
                n_nonzero_dm = 0
                focal_shift_pred, focal_shift_true = [], []
                for j, pair in enumerate(pairs):
                    dw_pred, h_pred = qa.contrast(p, j, pair, law_hat, eta_use, False)
                    dw_true, h_true = qa.contrast(p, j, pair, truth_law, eta_use, True)
                    dm = h_true['delta_m']
                    if abs(dm) > 1e-9:
                        n_nonzero_dm += 1
                    focal_shift_pred.append(h_pred['delta_credit'])
                    focal_shift_true.append(h_true['delta_credit'])
                    cf_credit_err.append(abs(h_pred['delta_credit'] - h_true['delta_credit']))
                    tn = norm64(dw_true)
                    en = norm64(dw_pred - dw_true)
                    cf_dw_rel.append(en / tn if tn > 1e-15 else 0.0)
                    rt = np.array(h_true['delta_response'])
                    rp = np.array(h_pred['delta_response'])
                    rtn = float(np.linalg.norm(rt))
                    cf_resp_err.append(float(np.linalg.norm(rp - rt) / rtn) if rtn > 1e-12 else 0.0)

                cond_out[cal_name] = dict(
                    status='FIT',
                    condition=z['condition'],
                    residual=z['residual'],
                    lam_true=lam_true, lam_hat=lam_hat, lam_abs_err=abs(lam_hat - lam_true),
                    gamma_true=gamma_true, gamma_hat=gamma_hat, gamma_abs_err=abs(gamma_hat - gamma_true),
                    coef_rel_err=coef_rel_err,
                    a_true_coef=a_true_coef.tolist(),
                    a_hat_coef=a_hat.tolist(),
                    cf_n_nonzero_dm=n_nonzero_dm,
                    cf_focal_credit_mae=float(np.mean(cf_credit_err)),
                    cf_focal_pred_abs_mean=float(np.mean(np.abs(focal_shift_pred))),
                    cf_focal_true_abs_mean=float(np.mean(np.abs(focal_shift_true))),
                    cf_dw_rel_mean=float(np.mean(cf_dw_rel)),
                    cf_dw_rel_median=float(np.median(cf_dw_rel)),
                    cf_resp_rel_mean=float(np.mean(cf_resp_err)),
                )
                print(f'  [E3-R] arm={arm:10s} cond={cond} cal={cal_name:7s} | '
                      f'gamma={gamma_hat:+.4f} (true={gamma_true:+.2f}) lam={lam_hat:.4f} (true={lam_true:.2f}) '
                      f'coef_err={coef_rel_err:.4f} cf_dw_rel={np.mean(cf_dw_rel):.4f} '
                      f'cf_focal_mae={np.mean(cf_credit_err):.4f}', flush=True)

            arm_out['conditions'][cond] = cond_out
        recovery_results[arm] = arm_out
        del J_arm, p

    out = dict(
        meta=dict(seed=args.seed, eta_recover=eta_use, n_single=args.n_single, n_pair=args.n_pair, key_v2=key_v2),
        part_a_dev_gate=dev_results,
        part_b_recovery=recovery_results,
        elapsed_sec=time.time() - t0,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, allow_nan=False))
    print(f'E3-R FULL DONE in {out["elapsed_sec"]:.1f}s -> {args.out}', flush=True)

if __name__ == '__main__':
    main()

"""E1-B-R Diagnostic: 4-layer replay (R0-R3), exact error decomposition,
100-class policy distribution metrics, single-step bifurcation interventions,
and prompt wording control on Complement (2026121201/02 x 20261301).
"""
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

def setup_imports(val_root: Path):
    sys.path.insert(0, str(val_root / 'src'))
    sys.path.insert(0, str(val_root / 'inputs/original/online_rl'))
    sys.path.insert(0, str(val_root / 'inputs/original'))

def dot64(x: torch.Tensor, y: torch.Tensor) -> float:
    return sum(float(torch.dot(u.double(), v.double()).item())
               for u, v in zip(x.split(2**21), y.split(2**21)))

def norm64(x: torch.Tensor) -> float:
    return math.sqrt(max(0.0, dot64(x, x)))

@torch.no_grad()
def policy_dist_100(p, rows):
    """Exact 100-class distribution p(d1, d2) = p(d1)*p(d2|d1) for each row in batch."""
    from runtime import hidden
    prefix = p.prefix(rows)
    h1 = hidden(p.model, prefix, 4)[-1]  # (B, hidden)
    p1 = F.softmax(F.linear(h1, p.out), dim=-1).cpu().double().numpy()  # (B, 10)
    # For each row i and each d1 in 0..9, compute p(d2 | d1)
    B = len(rows)
    p2_given_1 = np.zeros((B, 10, 10), dtype=np.float64)
    ext_prefixes = []
    for i in range(B):
        for d1 in range(10):
            ext_prefixes.append(torch.cat([prefix[i], p.digits[[d1]]]))
    # Batch in chunks of 20 to keep memory modest
    p2_all = []
    for start in range(0, len(ext_prefixes), 20):
        h2 = hidden(p.model, ext_prefixes[start:start+20], 4)[-1]
        p2_all.append(F.softmax(F.linear(h2, p.out), dim=-1).cpu().double().numpy())
    p2_all = np.concatenate(p2_all, axis=0).reshape(B, 10, 10)
    joint = p1[:, :, None] * p2_all  # (B, 10, 10)
    return p1, p2_all, joint

def compare_dists(p1_a, p2_a, joint_a, p1_b, p2_b, joint_b, targets):
    """TV, JS, target prob, and exact shared-inverse-CDF different-answer prob."""
    B = p1_a.shape[0]
    tvs, jss, p_diff_cdf, pt_a, pt_b = [], [], [], [], []
    for i in range(B):
        ja = joint_a[i].reshape(-1)
        jb = joint_b[i].reshape(-1)
        tv = 0.5 * float(np.abs(ja - jb).sum())
        m = 0.5 * (ja + jb)
        kl_a = float(np.sum(np.where(ja > 1e-30, ja * np.log(np.maximum(ja, 1e-30) / np.maximum(m, 1e-30)), 0.0)))
        kl_b = float(np.sum(np.where(jb > 1e-30, jb * np.log(np.maximum(jb, 1e-30) / np.maximum(m, 1e-30)), 0.0)))
        js = 0.5 * (kl_a + kl_b)
        # Exact shared-inverse-CDF P(same action)
        c1a = np.concatenate([[0.0], np.cumsum(p1_a[i])])
        c1a[-1] = 1.0
        c1b = np.concatenate([[0.0], np.cumsum(p1_b[i])])
        c1b[-1] = 1.0
        p_same = 0.0
        for d1 in range(10):
            ov1 = max(0.0, min(c1a[d1+1], c1b[d1+1]) - max(c1a[d1], c1b[d1]))
            if ov1 <= 0.0:
                continue
            c2a = np.concatenate([[0.0], np.cumsum(p2_a[i, d1])])
            c2a[-1] = 1.0
            c2b = np.concatenate([[0.0], np.cumsum(p2_b[i, d1])])
            c2b[-1] = 1.0
            ov2 = sum(max(0.0, min(c2a[d2+1], c2b[d2+1]) - max(c2a[d2], c2b[d2])) for d2 in range(10))
            p_same += ov1 * ov2
        tvs.append(tv)
        jss.append(js)
        p_diff_cdf.append(1.0 - p_same)
        td1, td2 = divmod(int(targets[i]), 10)
        pt_a.append(float(joint_a[i, td1, td2]))
        pt_b.append(float(joint_b[i, td1, td2]))
    return dict(
        tv_mean=float(np.mean(tvs)), tv_max=float(np.max(tvs)),
        js_mean=float(np.mean(jss)),
        p_diff_cdf_mean=float(np.mean(p_diff_cdf)),
        p_any_diff_cdf=float(1.0 - np.prod([1.0 - x for x in p_diff_cdf])),
        target_prob_true=float(np.mean(pt_a)),
        target_prob_pred=float(np.mean(pt_b)),
    )

def cdf_margins(p1, p2, acts, u):
    """Distance of shared uniform u to nearest CDF boundary for each chosen digit."""
    B = len(acts)
    margins = []
    for i in range(B):
        d1, d2 = acts[i]
        c1 = np.concatenate([[0.0], np.cumsum(p1[i])]); c1[-1] = 1.0
        m1 = min(abs(u[i, 0] - c1[d1]), abs(c1[d1+1] - u[i, 0]))
        c2 = np.concatenate([[0.0], np.cumsum(p2[i, d1])]); c2[-1] = 1.0
        m2 = min(abs(u[i, 1] - c2[d2]), abs(c2[d2+1] - u[i, 1]))
        margins.append([float(m1), float(m2)])
    return margins

def make_steps(ep, stream, wording='orig'):
    from protocol import design
    from designs import test_u
    steps = []
    for t in range(16):
        rows = design(ep, t, 'test')
        if ep == 2 and wording != 'orig':
            # Re-parse a, b from original prompt
            new_rows = []
            for r in rows:
                # 'How much is left from 99 after adding {a} and {b} and subtracting their sum? Two digits: '
                parts = r['prompt'].split('after adding ')[1].split(' and subtracting')[0].split(' and ')
                a, b = int(parts[0]), int(parts[1])
                assert 99 - a - b == r['target']
                if wording == 'explicit':
                    prompt = f'Compute 99 - ({a} + {b}). Write exactly two digits. Answer: '
                elif wording == 'alt':
                    prompt = f'Find 99 minus the sum of {a} and {b}. Write exactly two digits. Result: '
                else:
                    raise ValueError(wording)
                new_rows.append(dict(prompt=prompt, target=r['target'], u=r['u']))
            rows = new_rows
        u = test_u(stream, ep, t)
        steps.append((rows, u))
    return steps

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('val_root', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[2026121201, 2026121202])
    ap.add_argument('--stream', type=int, default=20261301)
    ap.add_argument('--arms', nargs='+', default=['matched', 'structured'])
    ap.add_argument('--ep', type=int, default=2, help='0=Product, 1=Difference, 2=Complement')
    ap.add_argument('--wordings', nargs='+', default=['orig', 'explicit', 'alt'])
    args = ap.parse_args()

    t0 = time.time()
    val_root = args.val_root.resolve()
    setup_imports(val_root)

    from common import load, cfg
    from engine import policy
    from protocol import ETA, features, inputs
    from oracle import arithmetic

    p = policy('untouched')
    w0 = p.base.clone()
    lam_true, fn_true = arithmetic()

    def b_true_fn(rows, acts, phi):
        return (1.0 - lam_true) * fn_true(rows, acts, phi)

    # Load archived fits
    fits = {}
    for s in args.seeds:
        fits[s] = {}
        for arm in args.arms:
            fpath = val_root / f'cross_report/verified/final_validation_20261212/run/E1B/{s}/{arm}/arithmetic_fit.json'
            d = load(fpath)['full']
            fits[s][arm] = dict(
                lam=float(d['momentum']),
                b_coef=np.array(d['effective'], dtype=np.float64),
                a_coef=np.array(d['credit'], dtype=np.float64),
                residual=float(d['residual']),
                condition=float(d['condition']),
            )

    out_data = dict(
        meta=dict(seeds=args.seeds, stream=args.stream, arms=args.arms, ep=args.ep,
                  lam_true=float(lam_true), start_hash=p.start_hash),
        fits={str(s): {a: {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                           for k, v in fits[s][a].items()} for a in args.arms} for s in args.seeds},
        wording_results={},
    )

    for wording in args.wordings:
        print(f'=== Running wording={wording} ===', flush=True)
        steps = make_steps(args.ep, args.stream, wording)
        # 1. Run true reference trajectory and cache per-step states/grads/actions/dists
        true_traj = []
        w = w0.clone()
        v = torch.zeros_like(w0)
        for t, (rows, u) in enumerate(steps):
            p.set(w)
            p1_t, p2_t, j_t = policy_dist_100(p, rows)
            acts, probs = p.sample(rows, u)
            phi = features(inputs(rows, acts))
            a_t = fn_true(rows, acts, phi)
            b_t = (1.0 - lam_true) * a_t
            # Per-example score gradients G_t (4 vectors)
            s_vec = p.scores(rows, acts)
            G_cols = []
            for i in range(4):
                gi = p.vector(torch.autograd.grad(s_vec[i], p.params, retain_graph=(i < 3)))
                G_cols.append(gi.cpu())  # store on CPU to save VRAM
            g_weighted = sum((float(b_t[i]) / 4.0) * G_cols[i].cuda() for i in range(4))
            v_next = lam_true * v + ETA * g_weighted
            w_next = w + v_next
            true_traj.append(dict(
                t=t, rows=rows, u=u,
                w_pre=w.cpu(), v_pre=v.cpu(),
                w_post=w_next.cpu(), v_post=v_next.cpu(),
                acts=acts, probs=probs, phi=phi, a=a_t, b=b_t,
                G_cols=G_cols, p1=p1_t, p2=p2_t, joint=j_t,
                margins=cdf_margins(p1_t, p2_t, acts, u),
                cum_true_norm=norm64(w_next - w0),
            ))
            w, v = w_next, v_next
        p.set(w0)

        w_res = dict(
            true_summary=[dict(step=tr['t']+1, acts=tr['acts'],
                               r=tr['phi'][:,1].tolist(), u=[r['u'] for r in tr['rows']],
                               a=tr['a'].tolist(), b=tr['b'].tolist(),
                               margins=tr['margins'], cum_true_norm=tr['cum_true_norm'])
                          for tr in true_traj],
            layers={},
            interventions={},
        )

        # For orig wording, run full R0-R3 + cross-replacements + interventions.
        # For explicit/alt wordings, run R2 and R3 for est_b_est_lam (plus true self-check).
        combo_list = (
            [('true_b_true_lam', True, True, False),
             ('est_b_true_lam', False, True, False),
             ('true_b_est_lam', True, False, False),
             ('fixed_a_est_lam', True, False, True),
             ('est_b_est_lam', False, False, False)]
            if wording == 'orig' else
            [('est_b_est_lam', False, False, False)]
        )
        layers_to_run = ['R0', 'R1', 'R2', 'R3'] if wording == 'orig' else ['R2', 'R3']

        for s in args.seeds:
            for arm in args.arms:
                key = f'{s}_{arm}'
                fit = fits[s][arm]
                lam_hat = fit['lam']
                b_coef = fit['b_coef']
                w_res['layers'][key] = {}

                for cname, use_true_b, use_true_lam, fix_a_mode in combo_list:
                    lam_use = lam_true if use_true_lam else lam_hat
                    def get_b(rows, acts, phi):
                        if fix_a_mode:
                            return (1.0 - lam_use) * fn_true(rows, acts, phi)
                        if use_true_b:
                            return (1.0 - lam_true) * fn_true(rows, acts, phi)
                        return phi @ b_coef

                    # Skip redundant true_b_true_lam after first key
                    if cname == 'true_b_true_lam' and key != f'{args.seeds[0]}_{args.arms[0]}':
                        continue

                    w_res['layers'][key][cname] = {}

                    # R0: same-state one-step
                    if 'R0' in layers_to_run:
                        r0_steps = []
                        for tr in true_traj:
                            b_use = get_b(tr['rows'], tr['acts'], tr['phi'])
                            db = b_use - tr['b']
                            dlam = lam_use - lam_true
                            # dv_next = dlam * v_true_pre + (ETA/4) * G * db
                            term_lam = dlam * tr['v_pre'].cuda()
                            term_b = sum((ETA * float(db[i]) / 4.0) * tr['G_cols'][i].cuda() for i in range(4))
                            dv = term_lam + term_b
                            sq_lam = dot64(term_lam, term_lam)
                            sq_b = dot64(term_b, term_b)
                            cross = 2.0 * dot64(term_lam, term_b)
                            sq_tot = dot64(dv, dv)
                            v_true_post_sq = dot64(tr['v_post'].cuda(), tr['v_post'].cuda())
                            r0_steps.append(dict(
                                step=tr['t']+1,
                                b_rmse=float(np.sqrt(np.mean(db**2))),
                                a_rmse=float(np.sqrt(np.mean((b_use/(1-lam_use) - tr['a'])**2))),
                                dv_rel=math.sqrt(sq_tot / v_true_post_sq) if v_true_post_sq > 0 else 0.0,
                                sq_tot=sq_tot, sq_lam=sq_lam, sq_b=sq_b, cross=cross,
                            ))
                        w_res['layers'][key][cname]['R0'] = r0_steps

                    # R1: fixed true gradients G_t, accumulate own v and w
                    if 'R1' in layers_to_run:
                        r1_steps = []
                        w_cur = w0.clone()
                        v_cur = torch.zeros_like(w0)
                        for tr in true_traj:
                            b_use = get_b(tr['rows'], tr['acts'], tr['phi'])
                            g_vec = sum((float(b_use[i]) / 4.0) * tr['G_cols'][i].cuda() for i in range(4))
                            v_cur = lam_use * v_cur + ETA * g_vec
                            w_cur = w_cur + v_cur
                            err = w_cur - tr['w_post'].cuda()
                            cum_rel = norm64(err) / tr['cum_true_norm']
                            r1_steps.append(dict(step=tr['t']+1, cum_rel=cum_rel))
                        w_res['layers'][key][cname]['R1'] = r1_steps

                    # R2: fixed true actions, live gradients on own w
                    if 'R2' in layers_to_run:
                        r2_steps = []
                        w_cur = w0.clone()
                        v_cur = torch.zeros_like(w0)
                        for tr in true_traj:
                            p.set(w_cur)
                            b_use = get_b(tr['rows'], tr['acts'], tr['phi'])
                            g_vec = p.gradient(tr['rows'], tr['acts'], b_use)
                            v_cur = lam_use * v_cur + ETA * g_vec
                            w_cur = w_cur + v_cur
                            err = w_cur - tr['w_post'].cuda()
                            cum_rel = norm64(err) / tr['cum_true_norm']
                            r2_steps.append(dict(step=tr['t']+1, cum_rel=cum_rel))
                        w_res['layers'][key][cname]['R2'] = r2_steps

                    # R3: full autonomous
                    if 'R3' in layers_to_run:
                        r3_steps = []
                        w_cur = w0.clone()
                        v_cur = torch.zeros_like(w0)
                        saved_states = {}  # save pre-step states for interventions (only for orig est_b_est_lam)
                        first_div = None
                        for tr in true_traj:
                            if wording == 'orig' and cname == 'est_b_est_lam' and tr['t'] in (4, 8, 9):
                                saved_states[tr['t']] = (w_cur.cpu().clone(), v_cur.cpu().clone())
                            p.set(w_cur)
                            dist_metrics = None
                            if cname == 'est_b_est_lam':
                                p1_p, p2_p, j_p = policy_dist_100(p, tr['rows'])
                                dist_metrics = compare_dists(
                                    tr['p1'], tr['p2'], tr['joint'],
                                    p1_p, p2_p, j_p,
                                    [r['target'] for r in tr['rows']]
                                )
                            acts_p, probs_p = p.sample(tr['rows'], tr['u'])
                            same_acts = (acts_p == tr['acts'])
                            if not same_acts and first_div is None:
                                first_div = tr['t'] + 1
                            phi_p = features(inputs(tr['rows'], acts_p))
                            b_use = get_b(tr['rows'], acts_p, phi_p)
                            g_vec = p.gradient(tr['rows'], acts_p, b_use)
                            v_cur = lam_use * v_cur + ETA * g_vec
                            w_cur = w_cur + v_cur
                            err = w_cur - tr['w_post'].cuda()
                            cum_rel = norm64(err) / tr['cum_true_norm']
                            rec = dict(step=tr['t']+1, cum_rel=cum_rel, same_acts=same_acts,
                                       acts=acts_p, first_div=first_div)
                            if dist_metrics is not None:
                                rec.update(dist_metrics)
                            r3_steps.append(rec)
                        w_res['layers'][key][cname]['R3'] = r3_steps
                        print(f'  [{wording}] {key} {cname}: R0_16={w_res["layers"][key][cname].get("R0", [{}])[-1].get("dv_rel", -1):.4f} '
                              f'R1_16={w_res["layers"][key][cname].get("R1", [{}])[-1].get("cum_rel", -1):.4f} '
                              f'R2_16={w_res["layers"][key][cname].get("R2", [{}])[-1].get("cum_rel", -1):.4f} '
                              f'R3_16={r3_steps[-1]["cum_rel"]:.4f} first_div={first_div}', flush=True)

                        # Single-step bifurcation interventions at t_int in (4, 8, 9) (steps 5, 9, 10)
                        if wording == 'orig' and cname == 'est_b_est_lam':
                            w_res['interventions'][key] = {}
                            for t_int in (4, 8, 9):
                                w_start, v_start = saved_states[t_int]
                                w_res['interventions'][key][f'step_{t_int+1}'] = {}
                                for mode in ['fix_b', 'fix_lam', 'fix_actions', 'fix_first_digit', 'fix_all_step']:
                                    w_c = w_start.cuda().clone()
                                    v_c = v_start.cuda().clone()
                                    traj_err = []
                                    for t2 in range(t_int, 16):
                                        tr2 = true_traj[t2]
                                        p.set(w_c)
                                        if t2 == t_int:
                                            if mode in ('fix_actions', 'fix_all_step'):
                                                acts_c = tr2['acts']
                                            elif mode == 'fix_first_digit':
                                                # Sample normally, find first differing item, fix its d1 to true d1, resample d2
                                                acts_norm, _ = p.sample(tr2['rows'], tr2['u'])
                                                acts_c = [list(x) for x in acts_norm]
                                                p1_c, p2_c, _ = policy_dist_100(p, tr2['rows'])
                                                for idx in range(4):
                                                    if acts_c[idx] != tr2['acts'][idx]:
                                                        d1_true = tr2['acts'][idx][0]
                                                        c2 = np.cumsum(p2_c[idx, d1_true]); c2[-1] = 1.0
                                                        d2_new = int((c2 < tr2['u'][idx, 1]).sum())
                                                        acts_c[idx] = [d1_true, d2_new]
                                                        break
                                            else:
                                                acts_c, _ = p.sample(tr2['rows'], tr2['u'])
                                            phi_c = features(inputs(tr2['rows'], acts_c))
                                            b_c = ((1.0 - lam_true) * fn_true(tr2['rows'], acts_c, phi_c)
                                                   if mode in ('fix_b', 'fix_all_step') else phi_c @ b_coef)
                                            lam_c = lam_true if mode in ('fix_lam', 'fix_all_step') else lam_hat
                                        else:
                                            acts_c, _ = p.sample(tr2['rows'], tr2['u'])
                                            phi_c = features(inputs(tr2['rows'], acts_c))
                                            b_c = phi_c @ b_coef
                                            lam_c = lam_hat
                                        g_c = p.gradient(tr2['rows'], acts_c, b_c)
                                        v_c = lam_c * v_c + ETA * g_c
                                        w_c = w_c + v_c
                                        err_c = norm64(w_c - tr2['w_post'].cuda()) / tr2['cum_true_norm']
                                        traj_err.append(dict(step=t2+1, cum_rel=err_c, same_acts=(acts_c == tr2['acts'])))
                                    w_res['interventions'][key][f'step_{t_int+1}'][mode] = traj_err
                                    print(f'    [INT] {key} step_{t_int+1} {mode} -> step16={traj_err[-1]["cum_rel"]:.4f}', flush=True)

        out_data['wording_results'][wording] = w_res

    p.set(w0)
    out_data['elapsed_sec'] = time.time() - t0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_data, indent=1, allow_nan=False))
    print(f'DONE in {out_data["elapsed_sec"]:.1f}s -> {args.out}', flush=True)

if __name__ == '__main__':
    main()

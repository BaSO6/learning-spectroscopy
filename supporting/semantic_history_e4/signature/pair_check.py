"""Post-reveal frozen-endpoint reassignment. No fitting or model execution."""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HOLD = ROOT / "heldout"
PRIMITIVES = ("signal_reflection", "alternating_labels")
METRICS = ("rho", "cosine")
N_BOOT = 6000
N_PERM = 19999
SEED = 906871


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def interval(values):
    return [float(x) for x in np.quantile(values, [0.025, 0.975])]


def corr(p, y):
    a, b = p - p.mean(), y - y.mean()
    nrm = np.sqrt((a*a).sum() * (b*b).sum())
    return None if nrm < 1e-14 else float((a*b).sum()/nrm)


def describe(p, y):
    result = dict(pearson=corr(p, y), truth_mean=float(y.mean()), truth_sd=float(y.std()),
                  truth_range=[float(y.min()), float(y.max())], prediction_mean=float(p.mean()),
                  prediction_sd=float(p.std()), prediction_range=[float(p.min()), float(p.max())])
    for label, axis in [("within_init_episode_across_laws", 2), ("within_init_law_across_episodes", 1)]:
        a, b = p - p.mean(axis, keepdims=True), y - y.mean(axis, keepdims=True)
        result[label] = dict(pearson=corr(a,b), truth_rms_sd=float(np.sqrt((b*b).mean())),
                             prediction_rms_sd=float(np.sqrt((a*a).mean())))
    return result


class Resampling:
    def __init__(self, ni, ne, nl):
        rng = np.random.default_rng(SEED)
        # w_ie gives the target weights; w_ief also resamples eligible episode donors.
        wi = rng.multinomial(ni, np.full(ni, 1/ni), N_BOOT)/ni
        we = rng.multinomial(ne, np.full(ne, 1/ne), N_BOOT)/ne
        assert np.all(we.max(axis=1) < 1)
        self.w_e = we
        self.w_ie = wi[:, :, None]*we[:, None, :]
        wd = we[:, None, :] * (1-np.eye(ne))[None, :, :] / (1-we[:, :, None])
        self.w_ief = self.w_ie[:, :, :, None]*wd[:, None, :, :]
        self.lperms = np.array(list(itertools.permutations(range(nl))))
        self.eperms = np.array([rng.permutation(ne) for _ in range(N_PERM)])

    def paired(self, x):
        return np.einsum('bie,ie->b', self.w_ie, x, optimize=False)

    def wrong_ep(self, x):
        return np.einsum('bief,ief->b', self.w_ief, x, optimize=False)

    @staticmethod
    def randomize(cost, permutations, exact):
        # One source relabeling shared across inits, arms, queries and the other axis.
        original = np.diag(cost).mean()
        dist = cost[np.arange(len(cost))[None, :], permutations].mean(axis=1)
        hits = int((dist <= original+1e-12).sum())
        den = len(dist)
        return dict(one_sided_p_original_mae_lower=(hits if exact else hits+1)/(den if exact else den+1),
                    relabelings=den, exact=exact, permutation_mae_95_range=interval(dist))


def bootstrap_frozen_mean(p, y, rs):
    # Recompute the outcome-free control within each resampled evaluation batch.
    p_ie = p.mean(axis=2)
    output = dict(fixed_prediction_mean_boot=[], fixed_prediction_mean_per_init_boot=[])
    for start in range(0, N_BOOT, 500):
        weights = rs.w_ie[start:start+500]
        ep_weights = rs.w_e[start:start+500]
        by_init = np.einsum('be,ie->bi', ep_weights,p_ie, optimize=False)
        overall = np.einsum('bie,ie->b', weights,p_ie, optimize=False)
        for label, constant in [('fixed_prediction_mean_boot', overall[:,None,None,None]),
                                ('fixed_prediction_mean_per_init_boot', by_init[:,:,None,None])]:
            cost = np.abs(y[None,:,:,:]-constant).mean(axis=3)
            output[label].append(np.einsum('bie,bie->b',weights,cost,optimize=False))
    return {label:np.concatenate(parts) for label,parts in output.items()}


def compute_cells(p, y, d, digests, rs):
    err = abs(y-p)
    base = abs(y-d)
    assert np.ptp(d) < 1e-12
    law_cost = abs(y[:, :, :, None] - p[:, :, None, :])
    ep_cost = abs(y[:, :, None, :] - p[:, None, :, :])
    nl, ne = p.shape[2], p.shape[1]
    wronglaw = ~np.eye(nl, dtype=bool)
    different = digests[:, :, :, None] != digests[:, :, None, :]
    assert np.all(different.sum(axis=3) >= 1)
    same_theta_offdiag = int((~different & wronglaw).sum())
    cells = dict(
        matched=err.mean(axis=2),
        sig_base=base.mean(axis=2),
        fixed_prediction_mean=abs(y-p.mean()).mean(axis=2),
        fixed_prediction_mean_per_init=abs(y-p.mean(axis=(1,2),keepdims=True)).mean(axis=2),
        law_wrong=(law_cost*wronglaw).sum(axis=3).mean(axis=2)/(nl-1),
        distinct_law_wrong=((law_cost*different).sum(axis=3)/different.sum(axis=3)).mean(axis=2),
        episode_wrong=ep_cost.mean(axis=3),
        law_matrix=law_cost.mean(axis=(0,1)),
        episode_matrix=ep_cost.mean(axis=(0,3)),
    )
    cells.update(bootstrap_frozen_mean(p, y, rs))
    counts=dict(targets=int(p.size), law_wrong=int(p.size*(nl-1)), episode_wrong=int(p.size*(ne-1)),
                law_wrong_same_theta=same_theta_offdiag)
    return cells, counts


def summarize(c, rs):
    err = c['matched']
    observed = float(err.mean())
    pairedboot = rs.paired(err)
    def with_ci(value, boot):
        return dict(mean=float(value), ci95=interval(boot))
    def wrong(value, boot, rand=None):
        v = dict(mae=float(value), excess_over_matched=with_ci(value-observed, boot-pairedboot))
        if rand: v['randomization'] = rand
        return v
    out = dict(matched_mae=with_ci(observed, pairedboot),
               signature_only_mae=float(c['sig_base'].mean()),
               signature_only_minus_matched=with_ci((c['sig_base']-err).mean(),rs.paired(c['sig_base']-err)),
               # These constants are computed separately for each query, without using outcomes.
               mae_using_mean_of_frozen_predictions=float(c['fixed_prediction_mean'].mean()),
               mae_using_init_specific_mean_of_frozen_predictions=float(c['fixed_prediction_mean_per_init'].mean()))
    signature_boot = rs.paired(c['sig_base'])
    for benchmark in ('fixed_prediction_mean', 'fixed_prediction_mean_per_init'):
        constant_boot = c[benchmark + '_boot']
        out[benchmark + '_gain_over_signature_only'] = with_ci(
            (c['sig_base'] - c[benchmark]).mean(), signature_boot - constant_boot)
        out['matched_gain_over_' + benchmark] = with_ci(
            (c[benchmark] - err).mean(), constant_boot - pairedboot)
    for key, label in [('law_wrong','different_law_same_init_episode'),('distinct_law_wrong','different_law_distinct_endpoint')]:
        rand = rs.randomize(c['law_matrix'],rs.lperms,True) if key=='law_wrong' else None
        out[label] = wrong(c[key].mean(), rs.paired(c[key]), rand)
    ne = err.shape[1]
    marginal = (c['episode_wrong'] * (1-np.eye(ne))[None,:,:]).sum()/(err.size*(ne-1))
    rand = rs.randomize(c['episode_matrix'],rs.eperms,False)
    out['different_episode_same_init_law'] = wrong(marginal, rs.wrong_ep(c['episode_wrong']), rand)
    return out


def main():
    source = HERE/'predictions.jsonl'
    commit = json.loads((HERE/'commit.json').read_text())
    seals = json.loads((HOLD/'prediction-seals.json').read_text())
    auth = json.loads((HOLD/'reveal-authorized.json').read_text())
    assert sha(source) == commit['predictions'] == seals['sha256']['signature/predictions.jsonl']
    assert sha(HERE/'commit.json') == seals['sha256']['signature/commit.json']
    assert sha(HOLD/'prediction-seals.json') == auth['prediction_commits']
    pred = read_rows(source)
    truth = read_rows(HOLD/'truth.jsonl')
    by_id = {r['id']: r for r in pred}
    assert len(by_id)==len(pred)==len(truth)==commit['n']==4800
    assert set(by_id)=={r['id'] for r in truth}
    inits, episodes, arms, queries, laws = [sorted({r[k] for r in truth}) for k in ('init','episode','arm','query','law')]
    keys = {(r['arm'],r['query'],r['init'],r['episode'],r['law']):r for r in truth}
    assert len(keys)==len(arms)*len(queries)*len(inits)*len(episodes)*len(laws)==len(truth)
    assert all(t['arm']==by_id[t['id']]['arm'] for t in truth)
    assert {t['law'] for t in truth if t['equiv_copy']} == {'centered_constant'}
    keep = [k for k in laws if k != 'centered_constant']
    rs = Resampling(len(inits),len(episodes),len(keep))
    out = dict(
        scope='Post-reveal diagnostic. All choices and tests in this file are exploratory.',
        signed_predictions_sha256=sha(source), truth_sha256=sha(HOLD/'truth.jsonl'),
        raw_grid=dict(rows=len(truth),inits=inits,episodes=episodes,arms=arms,queries=queries,laws=laws),
        canonical_laws=keep,
        methodology={
            'estimand':'Equal weight per original target, canonical law, episode and init. Positive wrong-match MAE minus matched MAE means same-target matching helps.',
            'dedup':'centered_constant is verified equal and removed. hybrid and hybrid_graph stay as distinct laws with identical factual theta; gated distinct-endpoint variant omits all same-theta donors and renormalizes per target.',
            'intervals':f'{N_BOOT} independent multinomial resamples of 5 init and 12 shared episode clusters, all arms/laws/queries paired; both target and wrong donor episodes resampled, excluding all copies of the same original episode. Percentile pointwise 95% intervals conditional on sampled laws and initialization centers, with only five centers. Laws and pair counts are not independent repetitions.',
            'randomization':f'Complete 4! globally shared law relabelings, {N_PERM} Monte Carlo shared permutations of 12 episode labels. Permutation null of exchangeability conditional on other axes, preserving block dependencies, allows fixed points, compares original MAE to lower tail. No multiplicity adjustment. These reference distributions are diagnostic.',
            'constant_controls':'Use the mean frozen endpoint prediction per arm/query (or additionally per init); no fitted outcome or test-label calibration. The mean uses the full held-out prediction batch.',
            'dispersion':'SD is population SD across equally weighted rows. Centered correlations subtract both side means in each indicated block; RMS SD reports sqrt(mean(within-block centered squares)).',
            'paired_counts':'All allowed directed wrong matches, including both orientations. Pooled new-primitive results equally weight the two queries.'},
        resampling_seed=SEED, results={})
    for arm in arms:
        out['results'][arm] = {}
        pooled = {metric:[] for metric in METRICS}
        for query in queries:
            results = {}
            out['results'][arm][query] = results
            def extract(fn):
                return np.array([[[fn(keys[arm,query,i,e,l]) for l in keep] for e in episodes] for i in inits])
            dsha=extract(lambda r:r['theta_sha256'])
            for i,e in itertools.product(inits,episodes):
                x,z=[keys[arm,query,i,e,l] for l in ('centered','centered_constant')]
                assert x['theta_sha256']==z['theta_sha256'] and x['counterfactual_update_sha256']==z['counterfactual_update_sha256']
                for metric in METRICS:
                    assert x[metric]==z[metric] and by_id[x['id']][metric]==by_id[z['id']][metric]
                a,b=[keys[arm,query,i,e,l] for l in ('hybrid','hybrid_graph')]
                assert a['theta_sha256']==b['theta_sha256']
                assert all(by_id[a['id']][k]==by_id[b['id']][k] for k in METRICS)
            for j,metric in enumerate(METRICS):
                p=extract(lambda r:by_id[r['id']][metric])
                y=extract(lambda r:r[metric])
                d=extract(lambda r:by_id[r['id']]['d_only'][j])
                assert all(np.isfinite(v).all() for v in (p,y,d))
                cells, counts = compute_cells(p,y,d,dsha,rs)
                results['pair_counts']=counts
                results[metric]=summarize(cells,rs)
                results[metric]['dispersion']=describe(p,y)
                if query in PRIMITIVES: pooled[metric].append(cells)
        out['results'][arm]['new_primitive_mean']={}
        for metric, parts in pooled.items():
            assert len(parts)==2
            out['results'][arm]['new_primitive_mean'][metric]=summarize({k:(parts[0][k]+parts[1][k])/2 for k in parts[0]},rs)
    (HERE/'pair-check.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()

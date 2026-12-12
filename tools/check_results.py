"""Audit the pooled endpoints and the Figure 5 drift projection from the archived records."""
import argparse
import hashlib
import json
from math import sqrt
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'experiments'
ONLINE = EXP / 'learning_identifiability' / 'online_rl'
ARMS = ('untouched', 'task_only', 'structured')
TASKS = ('Product', 'Difference', 'Complement')


def read(path):
    return json.loads(path.read_text())


def check_array_pair(folder, arm, task, score):
    import numpy as np

    path = folder / f'{arm}_{task}.npz'
    trace = read(ONLINE / 'data/predictions' / arm / f'{task}_recovered.json')
    with np.load(path, allow_pickle=False) as arrays:
        truth = arrays['truth']
        recovered = arrays['recovered']
    for array, record in ((truth, score['true_trace']), (recovered, trace)):
        assert array.shape == (sum(score['sizes']),) and array.dtype == np.float32
        assert hashlib.sha256(memoryview(array).cast('B')).hexdigest() == record['steps'][-1]['state_sha']
    expected = score['blocks'][-1]['recovered']['displacement']
    start = 0
    for size, block in zip(score['sizes'], expected, strict=True):
        norms = np.zeros(3)
        for i in range(start, start + size, 524288):
            end = min(i + 524288, start + size)
            a, b = truth[i:end].astype('float64'), recovered[i:end].astype('float64')
            norms += [a @ a, b @ b, (a-b) @ (a-b)]
        np.testing.assert_allclose(norms, block, rtol=1e-9, atol=1e-23)
        start += size


def endpoints(arrays=None):
    published = read(ONLINE / 'summary.json')['arms']
    for arm in ARMS:
        records = [read(ONLINE / 'data/scores' / arm / f'{i}.json') for i in range(3)]
        assert {r['true_trace']['start'] for r in records} == {published[arm]['start']}
        if arrays:
            for i, record in enumerate(records):
                check_array_pair(arrays, arm, i, record)
        for stream, method in [('A', 'recovered'), ('B', 'independent_matched')]:
            parts = [r['blocks'][15][method]['displacement'] for r in records]
            truth = [sum(v[0] for v in task) for task in parts]
            error = [sum(v[2] for v in task) for task in parts]
            pooled = sqrt(sum(error) / sum(truth))
            assert abs(pooled - published[arm]['methods'][method]['curve'][15]['displacement']) < 1e-12
            task_errors = [sqrt(e/t) for e,t in zip(error,truth)]
            print(f'{arm:10} {stream}   ' + '  '.join(f'{v:8.4%}' for v in task_errors) +
                  f'  {mean(task_errors):8.4%}  {pooled:8.4%}  {truth[-1]/sum(truth):8.4%}')


def other_figures():
    matrix = read(EXP/'dynamic_causal_r1_r4/results/r1_r2_ouro.json')['r1_3x3_matrix']
    regimes = ('D0_plain', 'D4_prospective')
    errors = [mean(row[r]['rel_l2_err'] for row in matrix.values()) for r in regimes]
    print(f'Fig 1: source-mean receiver error {errors[0]:.4f} to {errors[1]:.4f}.')
    inv = read(EXP/'inverse_taylor_p1_p3/results/p1_p2_ouro.json')['arms']['D4_prospective']
    mixed = inv['p1a_inverse_taylor']['interactive_cubic']
    ratios = [abs(mixed[k]/mixed['true_xy_to_dx_ratio']-1) for k in
              ('naive_output_xy_to_dx_ratio','latent_xy_to_dx_ratio')]
    print(f'Fig 2: interaction-ratio error {ratios[0]:.1%} to {ratios[1]:.1%}.')
    paths = read(EXP/'byproduct_rl_fitting/results/track_b_ouro_joint_id.json')['summary']
    print(f"Fig 3: {paths['n_scenarios']} cases; credit cosine {paths['last_only_beta_cos_mean']:.4f} final, "
          f"{paths['loop4_beta_cos_mean']:.4f} joint.")
    ranks = read(EXP/'nature_final_n4_n6/results/n6_rank_boundary.json')['summary']
    for r,values in ranks.items():
        assert values['24'] == values['32'], r
    confirm = read(EXP/'dynamic_causal_r1_r4/results/r4_free_dynamics_small.json')['summary']
    value, half = confirm['confirm_6seeds_t95']['free_dyn_nl']['32']
    print(f'Fixed-answer small model: step-32 output R2 {value:.4f}, t95 half-width {half:.4f}.')
    print('Fig 5c: saved k=24 and k=32 summaries coincide in both preparations.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arrays', type=Path, help='Directory with the nine matched stream-A NPZ assets')
    args = parser.parse_args()
    print('Preparation stream   Product  Difference Complement   Average    Pooled  Complement energy share')
    endpoints(args.arrays)
    other_figures()

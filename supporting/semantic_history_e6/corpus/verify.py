"""Independently check the six conditional-count cells, scores, and an endpoint slice."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import ablate
import core
import keys


def verify():
    design = torch.load(ROOT.parent / "design.pt", weights_only=True)
    saved = json.loads((ROOT / "results.json").read_text())
    corpora = json.loads((ROOT / "corpora.json").read_text())
    seal = json.loads((ROOT / "seal.json").read_text())
    for path, expected in seal.items():
        assert ablate.sha(ROOT.parent / path) == expected
    freq = np.array(list(corpora.values()))
    assert (freq.sum(1) == 96).all() and (freq >= 0).all() and len(set(map(tuple, freq))) == 33
    assert (freq[0] == 1).all()
    assert np.array_equal(freq[1], design["qweight"].numpy())
    y = design["qa_y"].numpy().astype(int)
    cells = 2 * (np.arange(96) // 32) + y
    for cell in range(6):
        counts = freq[1:, cells == cell]
        assert np.all(np.sort(counts, axis=1) == np.sort(counts[0]))
    raw = np.load(ROOT / "sentence-nll.npz")
    losses = raw["nll"]
    assert np.isfinite(losses).all() and (losses >= 0).all() and losses.shape == (2,8,12,33,8,3)
    init_seeds = raw["inits"].tolist()
    episode_seeds = raw["episodes"].tolist()
    ni, ne = len(init_seeds), len(episode_seeds)
    rng = np.random.default_rng(82119)
    n1 = rng.multinomial(ni, [1/ni]*ni, 2000)
    n2 = rng.multinomial(ne, [1/ne]*ne, 2000)
    weights = n1[:,:,None] * n2[:,None,:] / (ni*ne)
    worst_ci_error = 0.0
    worst_replay_error = 0.0
    for s, scheme in enumerate(("pre","mixed")):
        tr = losses[s].mean(axis=(-1,-2))
        base, c = tr[:,:,0], tr[:,:,1]
        pm = tr[:,:,2:].mean(axis=-1)
        assert np.allclose(tr[:,:,2:].mean(axis=(0,1)), saved[scheme]["permutation_NLL"], atol=1e-12)
        rank = (1+int(np.sum(tr[:,:,2:].mean(axis=(0,1)) <= c.mean()))) / 32
        assert rank == saved[scheme]["conditional_rank"]
        for label, val in (("B",base),("C",c),("permuted",pm),("permuted_minus_C",pm-c),
                           ("B_minus_permuted",base-pm),("B_minus_C",base-c)):
            ref = saved[scheme][label]
            draws = np.sum(weights*val, axis=(1,2))
            for field, actual in (("mean",val.mean()),("ci95",np.quantile(draws,[.025,.975])),
                                  ("ci97_5",np.quantile(draws,[.0125,.9875]))):
                err = float(np.max(np.abs(actual-np.array(ref[field]))))
                worst_ci_error = max(worst_ci_error,err)
        for i,e,r in [(0,0,1),(5,4,0),(7,11,31)]:
            i_seed,e_seed = init_seeds[i],episode_seeds[e]
            beta = torch.from_numpy(keys.balanced_coefficients(i_seed,e_seed))
            state = core.initial(i_seed,e_seed).expand(8,-1)
            x = core.bank([e_seed]).expand(-1,8,-1,-1)
            arm = dict(design, qweight=torch.from_numpy(freq[r]).float())
            # Check integer repetition in the original assay against empirical weights.
            end = core.simulate(state,x,beta,scheme,"C",arm)[64]
            nll = core.sentence_nll(end,beta,arm).detach().numpy()
            worst_replay_error = max(worst_replay_error,float(np.max(abs(nll-losses[s,i,e,r]))))
    assert worst_ci_error < 1e-11 and worst_replay_error < 1e-4
    return dict(conditional_cells=6,corpora=len(corpora),losses_checked=losses.size,
                score_ci_max_error=worst_ci_error,weights_vs_repeated_rows_max_nll_error=worst_replay_error)


if __name__ == "__main__":
    out = verify()
    (ROOT / "verification.json").write_text(json.dumps(out, indent=2))
    print(out)

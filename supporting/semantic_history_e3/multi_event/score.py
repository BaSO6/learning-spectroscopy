"""Score the sealed 8-history grid and independently replay one test episode per initialization."""
from collections import defaultdict
import gzip
import itertools
import json
from statistics import fmean

import numpy as np
import torch

import experiment as e


def exact(row, stage):
    return int(tuple(row["generated"][stage]) == e.PAIR[row["bits"][stage]])


def block(rows):
    out = dict(task_acc=fmean(r["task_acc"] for r in rows.values()),
               three_exact=fmean(all(exact(r, j) for j in range(3)) for r in rows.values()))
    for j in range(3):
        prefix = f"stage{j+1}"
        out[prefix + "_exact"] = fmean(exact(r, j) for r in rows.values())
        out[prefix + "_nll"] = -fmean(r["candidate_logp"][j][b[j]] for b, r in rows.items())
        pairs = [(a, b) for a, b in itertools.combinations(e.HIST, 2) if a[j] != b[j]]
        other = [k for k in range(3) if k != j]
        paired = []
        for a, b in pairs:
            if all(a[k] == b[k] for k in other):
                both = exact(rows[a], j) * exact(rows[b], j)
                paired.append(both)
                if j == 0:
                    out[f"stage1_both_exact_fixed23_{a[1]}{a[2]}"] = both
        out[prefix + "_both_exact_fix_others"] = fmean(paired)
        equal_counts = [(a, b) for a, b in pairs if sum(a) == sum(b)]
        out[prefix + "_both_exact_equal_count"] = fmean(exact(rows[a], j) * exact(rows[b], j)
                                                        for a, b in equal_counts)
    for word, row in rows.items():
        out["three_exact_" + "".join("AB"[b] for b in word)] = float(all(exact(row, j) for j in range(3)))
    out["sentence_exact"] = fmean(out[f"stage{j}_exact"] for j in (1, 2, 3))
    out["nll"] = fmean(out[f"stage{j}_nll"] for j in (1, 2, 3))
    return out


def summarize():
    e.verify_seal()
    tables = defaultdict(dict)
    hashes, replay_n = {}, 0
    for init_index, init in enumerate(e.INITS):
        path = e.ROOT / f"rows-{init}.jsonl.gz"
        hashes[path.name] = e.digest(path)
        lookup = {}
        with gzip.open(path, "rt") as stream:
            for line in stream:
                r = json.loads(line)
                key = r["seed"], r["arm"], r["length"], r["null"], tuple(r["bits"])
                if key in lookup or r["init"] != init:
                    raise ValueError(f"Repeated or misidentified endpoint {key}")
                if any(abs(np.logaddexp(*lp)) > 1e-5 for lp in r["candidate_logp"]):
                    raise ValueError(f"Incorrect candidate normalization {key}")
                if not 0 <= r["task_acc"] <= 1 or len(r["generated"]) != 3:
                    raise ValueError(f"Invalid task measurement {key}")
                lookup[key] = r
        grid = itertools.product(e.TEST, e.ARMS, e.LENGTHS, (False, True), e.HIST)
        if set(lookup) != set(grid):
            raise ValueError("Incomplete 8-history grid")
        for seed, arm, length, null in itertools.product(e.TEST, e.ARMS, e.LENGTHS, (False, True)):
            rows = {word: lookup[seed, arm, length, null, word] for word in e.HIST}
            if null:
                for field in ("generated", "candidate_logp", "task_acc"):
                    if any(r[field] != rows[e.HIST[0]][field] for r in rows.values()):
                        raise ValueError("The identical-history control varies by nominal history")
            tables[arm, length, null][init, seed] = block(rows)

        # Reconstruct all eight real histories from frozen parameters on one test episode.
        sample_seed = e.TEST[init_index * (len(e.TEST)-1) // (len(e.INITS)-1)]
        ck = torch.load(e.ROOT / f"checkpoint-{init}.pt", weights_only=True)
        model = e.model_for(init)
        for prep, word in itertools.product((False, True), e.HIST):
            for row in e.output(model, ck, sample_seed, word, prep):
                saved = lookup[sample_seed, row["arm"], row["length"], False, word]
                for field in ("generated", "candidate_logp", "task_acc"):
                    if saved[field] != row[field]:
                        raise ValueError(f"Checkpoint replay mismatch {init} {word} {field}")
                replay_n += 1

    rng = np.random.default_rng(41061)
    n, m = len(e.INITS), len(e.TEST)
    wi = rng.multinomial(n, np.full(n, 1/n), size=2000)
    we = rng.multinomial(m, np.full(m, 1/m), size=2000)
    w = (wi[:, :, None] * we[:, None, :]).reshape(2000, -1) / (n*m)

    def describe(cells, baseline=None):
        keys = list(next(iter(cells.values())))
        x = np.array([[cells[i, s][k] for k in keys] for i, s in itertools.product(e.INITS, e.TEST)])
        if baseline:
            x -= [[baseline[i, s][k] for k in keys] for i, s in itertools.product(e.INITS, e.TEST)]
            x[:, [k == "nll" or k.endswith("_nll") for k in keys]] *= -1
        ci = np.quantile(np.einsum("ij,jk->ik", w, x), (.025, .975), axis=0)
        return dict(mean=dict(zip(keys, x.mean(0).tolist())),
                    ci95=dict(zip(keys, ci.T.tolist())),
                    by_init={str(i):dict(zip(keys, v.tolist())) for i, v in zip(e.INITS,x.reshape(n,m,-1).mean(1))})

    summary = dict(arm={}, prospective_minus={}, unit="initialization x episode",
                   n_init=n, n_episode=m, history_patterns=list(e.HIST),
                   null_nominal_histories="All eight map to AAA; paired predictions and probabilities are identical.",
                   first_stage_fixed23="Both first-bit counterfactuals must decode correctly with the other two bits fixed.",
                   same_count_pairs="Both predictions correct for opposite target bits at identical total B count.",
                   gains="Prospective minus comparison for accuracy; comparison minus prospective for NLL.",
                   intervals="2000 paired bootstrap draws resampling initializations and episode IDs independently.")
    for null in (False, True):
        name = "null" if null else "real"
        summary["arm"][name] = {
            arm: {str(l): describe(tables[arm,l,null]) for l in e.LENGTHS} for arm in e.ARMS}
        summary["prospective_minus"][name] = {arm:{
            str(l):describe(tables["prospective",l,null], tables[arm,l,null]) for l in e.LENGTHS}
            for arm in ("posthoc", "plain")}
    (e.ROOT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    checks = dict(frozen_manifest_sha256=e.digest(e.ROOT / "manifest.json"), files=hashes,
                  verified_complete_grid=True, real_endpoints=5*16*3*3*8,
                  native_sentences_real=5*16*3*3*8*3,
                  replayed_endpoints=replay_n, null_equals_AAA=True,
                  summary_sha256=e.digest(e.ROOT / "summary.json"))
    (e.ROOT / "verification.json").write_text(json.dumps(checks, indent=2))
    print(checks)


if __name__ == "__main__":
    summarize()

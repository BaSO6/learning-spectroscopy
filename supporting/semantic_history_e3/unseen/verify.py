"""Independently audit an E3-B results archive and replay sealed checkpoints on the CPU."""
from collections import Counter
import gzip
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
# E2 imports its frozen E1 dependency under the name 'run'. Give E3 its own name.
spec = importlib.util.spec_from_file_location("unseen_e3_runtime", ROOT / "run.py")
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)
core = runtime.e2.core

ARM = "ABCD"
OBJECTIVES = ("familiar", "smooth_l1", "soft_labels", "contrastive", "covariance")
RULES = ("sgd", "equal_path")
TIMES = [("common", 0)] + [(name + "/" + rule, t)
                           for name, rule, t in itertools.product(OBJECTIVES, RULES, (16, 64))]
SPLITS = {"order": ((0, 1), (1, 0)), "fixed_A": ((0, 0), (1, 0)),
          "fixed_B": ((0, 1), (1, 1))}
METRICS = ("exact", "nll", "task_acc", "path_length", "invalid")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def need(condition, message):
    if not condition:
        raise ValueError(message)


def near(a, b, atol=1e-10):
    np.testing.assert_allclose(a, b, rtol=0, atol=atol)


def load_grid(manifest, results):
    inits, seeds = manifest["inits"], manifest["episodes"]
    need(inits == [501, 509, 521, 523, 541] and seeds == list(range(853000, 853024)),
         "Unexpected sealed initialization or episode IDs")
    need(tuple(manifest["objectives"]) == OBJECTIVES and tuple(manifest["rules"]) == RULES
         and manifest["lengths"] == [0, 16, 64], "Unexpected comparison grid")
    hashes = {p: digest(ROOT / p) for p in manifest["files"]}
    need(hashes == manifest["files"], "Frozen dependency changed")
    need(results["manifest_sha256"] == digest(ROOT / "manifest.json"), "Result seal mismatch")
    grid = np.full((len(inits), len(seeds), len(TIMES), 4, 2, 2, 5), np.nan)
    sampled, raw_sha = {}, {}
    counts = Counter()
    for i, init in enumerate(inits):
        path = ROOT / f"raw-{init}.jsonl.gz"
        raw_sha[path.name] = digest(path)
        sample_seed = seeds[i * (len(seeds) - 1) // (len(inits) - 1)]
        with gzip.open(path, "rt") as stream:
            for line in stream:
                r = json.loads(line)
                a, b = r["first"], r["second"]
                need(r["init"] == init and type(a) is int and type(b) is int and
                     a in (0, 1) and b in (0, 1), "Malformed nominal history")
                j = seeds.index(r["seed"])
                k = TIMES.index((r["key"], r["t"]))
                arm = ARM.index(r["arm"])
                cell = grid[i, j, k, arm, a, b]
                need(not np.isfinite(cell).any(), "Duplicate cell")
                need(len(r["tokens"]) == len(r["nll"]) == 2 and
                     all(ans and all(type(x) is int and 0 <= x < len(core.TOKENS) for x in ans)
                         for ans in r["tokens"]), "Invalid question count or tokens")
                need(all(np.isfinite(v) and v >= 0 for v in r["nll"])
                     and 0 <= r["task_acc"] <= 1 and r["task_acc"] * 64 % 1 == 0,
                     "Invalid NLL or task accuracy")
                if r["key"] == "common" or r["key"].endswith("/equal_path"):
                    near(r["path_length"], 0.03 * r["t"], atol=1e-10)
                else:
                    need(r["path_length"] > 0, "Nonpositive ordinary training path")
                words = list(map(tuple, r["tokens"]))
                hits = [w == core.ANSWERS[q][a] for q, w in enumerate(words)]
                bad = [w not in core.ANSWERS[q] for q, w in enumerate(words)]
                cell[:] = (sum(hits) / 2, sum(r["nll"]) / 2, r["task_acc"],
                           r["path_length"], sum(bad) / 2)
                counts[init] += 1
                if r["seed"] == sample_seed:
                    sampled[init, r["seed"], r["key"], r["t"], r["arm"], a, b] = r
    need(np.isfinite(grid).all(), "Missing or nonfinite full-grid metric")
    need(set(raw_sha) == {p.name for p in ROOT.glob("raw-*.jsonl.gz")}
         and raw_sha == results["raw_sha256"], "Raw archive hash/file mismatch")
    need(sum(counts.values()) == results["verified_records"] == 40320,
         "Published record count mismatch")
    return grid, sampled, raw_sha, counts


def check_stats(grid, logged):
    rng = np.random.default_rng(41061)
    wi = rng.multinomial(5, [1/5] * 5, size=2000)
    we = rng.multinomial(24, [1/24] * 24, size=2000)
    weights = (wi[:, :, None] * we[:, None, :]).reshape(2000, 120) / 120
    criteria = {}
    for k, (key, t) in enumerate(TIMES):
        published = logged[key][str(t)]
        measured = {}
        for name, ((f, s), (g, u)) in SPLITS.items():
            x = (grid[:, :, k, :, f, s] + grid[:, :, k, :, g, u]) / 2
            avg = x.mean(axis=(0, 1))
            draws = np.einsum("dr,ram->dam", weights, x.reshape(120, 4, 5), optimize=False)
            need(np.isfinite(draws).all(), "Nonfinite bootstrap replicate")
            ci = np.quantile(draws, (0.025, 0.975), axis=0)
            for a, arm in enumerate(ARM):
                stats = published[name][arm]
                for m, metric in enumerate(METRICS):
                    near(stats[metric]["mean"], avg[a, m])
                    near(stats[metric]["ci95"], ci[:, a, m])
                need(stats["correct_sentences"] == round(avg[a, 0] * 480)
                     and stats["sentences"] == 480, "Sentence count mismatch")
            diff = published[name]["C_minus_B_correct"]
            near(diff["mean"], avg[2, 0] - avg[1, 0])
            near(diff["ci95"], np.quantile(draws[:, 2, 0] - draws[:, 1, 0], (0.025, 0.975)))
            measured[name] = (float(avg[2, 0]), ci[:, 2, 0].tolist())
        value, interval = measured["order"]
        passes = (value >= .75 and interval[0] > .5
                  and min(measured[n][0] for n in ("fixed_A", "fixed_B")) > .5)
        need(passes == published["passes_native_criterion"], "Primary criterion mismatch")
        if t == 64:
            criteria[key] = dict(correct=round(480 * value), out_of=480, ci95=interval,
                                 fixed_second_A=measured["fixed_A"][0],
                                 fixed_second_B=measured["fixed_B"][0], passes=passes)
    return criteria


def objective(model, state, batch, name):
    """Re-express the protocol as sums, log-sum-exp and explicit probability targets."""
    logits, h, labels = core._numeric(model, state, batch, "train")
    rows = torch.arange(len(labels))
    logp = torch.log_softmax(logits, 1)
    ce = -logp[rows, labels].mean()
    if name == "soft_labels":
        return .85 * ce - .15 * logp.mean()
    if name == "familiar":
        return ce + .1 * h.square().sum() / len(labels)
    if name == "smooth_l1":
        return ce + .1 * (torch.hypot(h, h.new_tensor(.01)) - .01).sum() / len(labels)
    if name == "contrastive":
        unit = h / h.norm(dim=1, keepdim=True).clamp_min(1e-12)
        scores = 4 * (unit @ unit.T)
        peers = torch.empty_like(labels)
        for left, right in batch["pair"].tolist():
            peers[left], peers[right] = right, left
        masked = scores.masked_fill(torch.eye(len(labels), dtype=torch.bool), -torch.inf)
        return ce + .4 * (masked.logsumexp(1) - scores[rows, peers]).mean()
    if name == "covariance":
        scaled = h - h.mean(dim=0)
        delta = scaled.T @ scaled / (len(labels) - 1) - .2 * torch.eye(h.shape[1])
        return ce + .4 * delta.square().sum()
    raise ValueError(name)


def audit_gradient(model, start, batch, name, rule, observed, travel):
    state = {k: v.detach().requires_grad_() for k, v in start.items()}
    grad = torch.autograd.grad(objective(model, state, batch, name),
                               tuple(state.values()), allow_unused=True)
    norm = sum(g.detach().double().square().sum() for g in grad if g is not None).sqrt().item()
    step_size = .08 if rule == "sgd" else .03 / norm
    max_delta = 0.
    for (k, p), g in zip(state.items(), grad):
        expected = p.detach() if g is None else p.detach() - step_size * g
        max_delta = max(max_delta, (expected - observed[k]).abs().max().item())
    need(max_delta < 2e-6, f"Independent gradient differs {name}/{rule}: {max_delta}")
    near(travel, step_size * norm, atol=2e-6)
    return max_delta


def measure(model, state, data, first):
    """Score individual prefixes without the archive's batched decoder/answer_scores."""
    with torch.no_grad():
        output, nll = [], []
        for q in range(2):
            prefix = ()
            for _ in range(max(len(s) for pair in core.ANSWERS for s in pair) + 2):
                tok = int(core.report_logits(model, state, q, prefix).argmax())
                prefix += (tok,)
                if tok == core.EOS_ID:
                    break
            output.append(list(prefix))
            scores = []
            for sentence in core.ANSWERS[q]:
                scores.append(sum(float(core.report_logits(model, state, q, sentence[:i])
                                        .log_softmax(0)[token])
                                  for i, token in enumerate(sentence)))
            nll.append(float(np.logaddexp(*scores) - scores[first]))
        z, _, y = core._numeric(model, state, data, "eval")
        task = int((z.argmax(1) == y).sum()) / len(y)
    return output, nll, task


def replay(manifest, sampled):
    compared = 0
    maximum_nll_error = maximum_step_error = maximum_path_error = 0.
    gradient_checks = 0
    seeds_checked = {}
    for i, init in enumerate(manifest["inits"]):
        seeds = manifest["episodes"]
        seed = seeds[i * (len(seeds) - 1) // (len(manifest["inits"]) - 1)]
        seeds_checked[init] = seed
        model = core.make_model(init)
        ck = torch.load(runtime.E2 / f"checkpoint-{init}.pt", weights_only=True)
        need(ck["init"] == init, "Checkpoint ID mismatch")
        data = core.episode(seed)
        batches = [core.episode(1_000_000_000 + 128 * seed + s) for s in range(1, 65)]
        for prepared, a, b in itertools.product((False, True), (0, 1), (0, 1)):
            base = {k: p + ck["prep"][k] for k, p in ck["base"].items()} if prepared else ck["base"]
            z = core.adapt(model, base, data, bool(a), False)
            z = core.adapt(model, z, data, bool(b), False)
            arms = "CD" if prepared else "AB"

            def check(key, t, state, dist):
                nonlocal compared, maximum_nll_error
                for arm in arms:
                    reader_state = state
                    if arm == "B":
                        reader_state = {k: p + ck["reader_base"][k] for k, p in state.items()}
                    if arm == "D":
                        reader_state = {k: p - ck["prep"][k] + ck["reader_prep"][k]
                                        for k, p in state.items()}
                    row = sampled[init, seed, key, t, arm, a, b]
                    tokens, loss, task = measure(model, reader_state, data, a)
                    need(tokens == row["tokens"] and task == row["task_acc"],
                         f"Native output or task replay mismatch: {init} {key} {arm} {a} {b}")
                    err = max(abs(x-y) for x, y in zip(loss, row["nll"]))
                    maximum_nll_error = max(maximum_nll_error, err)
                    need(err < 1e-4, "Two-candidate NLL differs")
                    near(dist, row["path_length"], atol=1e-8)
                    compared += 1

            check("common", 0, z, 0.)
            for name, rule in itertools.product(OBJECTIVES, RULES):
                end, travel, measured_path = z, 0., 0.
                for step, batch in enumerate(batches, 1):
                    after, delta = runtime.update(model, end, batch, name, rule)
                    actual = sum((after[k] - v).double().square().sum()
                                 for k, v in end.items()).sqrt().item()
                    measured_path += actual
                    if step in (1, 64):
                        err = audit_gradient(model, end, batch, name, rule, after, delta)
                        maximum_step_error = max(maximum_step_error, err)
                        gradient_checks += 1
                    end, travel = after, travel + delta
                    if step in (16, 64):
                        check(name + "/" + rule, step, end, travel)
                        maximum_path_error = max(maximum_path_error, abs(travel - measured_path))
    need(maximum_path_error < 1e-4, "Actual and logged integrated parameter displacement differ")
    return dict(episodes_by_init=seeds_checked, paired_histories_per_arm=4,
                replayed_arm_endpoints=compared, greedy_sentences_exact=compared * 2,
                candidate_nll_max_abs_error=maximum_nll_error, checked_gradients=gradient_checks,
                objective_step_max_abs_coordinate_error=maximum_step_error,
                actual_vs_archive_max_path_length_error=maximum_path_error)


def main():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    result = json.loads((ROOT / "results.json").read_text())
    grid, sampled, raw_hashes, counts = load_grid(manifest, result)
    criteria = check_stats(grid, result["stats"])
    sampling = replay(manifest, sampled)
    verification = dict(frozen_files_verified=len(manifest["files"]), raw_sha256=raw_hashes,
                        manifest_sha256=digest(ROOT / "manifest.json"),
                        results_sha256=digest(ROOT / "results.json"),
                        rows_by_init=counts, primary_C_after_64=criteria,
                        complete_grid_rows=sum(counts.values()), all_summary_metrics_and_ci_verified=True,
                        summary_cells=len(TIMES) * len(SPLITS) * len(ARM),
                        replay=sampling, verifier_sha256=digest(Path(__file__)))
    (ROOT / "verification.json").write_text(json.dumps(verification, indent=2, allow_nan=False) + "\n")
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()

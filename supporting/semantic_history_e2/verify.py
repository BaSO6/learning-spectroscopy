"""Independently recompute E2 point estimates and replay a fixed sample of sealed endpoints."""

import hashlib
from itertools import product
import json
import math
from pathlib import Path
from statistics import fmean

import torch
import trajectory
from trajectory import core


ROOT = Path(__file__).resolve().parent
INITS = (501, 509, 521, 523, 541)
LENGTHS = (0, 1, 2, 4, 8, 16, 32, 64)
ARMS = "ABCD"
METRICS = ("exact", "four_exact", "nll", "task_acc")
GAINS = ("exact_gain", "four_exact_gain", "nll_improvement", "task_acc_gain")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read_predictions(seeds):
    lookup, hashes = {}, {}
    per_init = len(seeds) * len(ARMS) * len(LENGTHS) * 8
    for init in INITS:
        path = ROOT / f"predictions-{init}.json"
        raw = path.read_bytes()
        hashes[path.name] = hashlib.sha256(raw).hexdigest()
        rows = json.loads(raw)
        check(len(rows) == per_init, f"Wrong number of responses for {init}")
        for row in rows:
            key = tuple(row[k] for k in ("init", "episode", "arm", "length", "condition", "second", "q"))
            check(key not in lookup, f"Duplicate row {key}")
            check(key[0] == init and key[1] in seeds and key[2] in ARMS and key[3] in LENGTHS
                  and all(type(v) is int and v in (0, 1) for v in key[4:]), f"Unexpected row {key}")
            first, _, q = key[4:]
            for label, field in ((first, "reference"), (1-first, "other")):
                expected = [core.TOKENS[t] for t in core.ANSWERS[q][label]]
                check(row[field] == expected, f"Reference mismatch at {key}")
            check(math.isfinite(row["nll"]) and row["nll"] >= 0 and 0 <= row["task_acc"] <= 1,
                  f"Invalid score at {key}")
            lookup[key] = row
    for key in product(INITS, seeds, ARMS, LENGTHS, (0, 1), (0, 1), (0, 1)):
        check(key in lookup, f"Missing cell {key}")
    return lookup, hashes


def verify_summary(filename, fixed_second, lookup, seeds, hashes):
    path = ROOT / filename
    summary = json.loads(path.read_bytes())
    count = len(INITS) * len(seeds)
    check(summary["input_sha256"] == hashes and summary["n_records"] == count * 128,
          f"Sealed input bindings or denominators disagree for {filename}")
    means = {}
    errors = []
    for arm, length in product(ARMS, LENGTHS):
        cells = []
        for init, seed in product(INITS, seeds):
            rows = [lookup[init, seed, arm, length, c,
                           (1-c if fixed_second is None else fixed_second), q]
                    for c, q in product((0, 1), repeat=2)]
            hits = [r["generation"] == r["reference"] for r in rows]
            cells.append((fmean(hits), float(all(hits)), fmean(r["nll"] for r in rows),
                          fmean(r["task_acc"] for r in rows)))
        values = tuple(map(fmean, zip(*cells)))
        means[arm, length] = values
        reference = summary["by_length"][str(length)]["arms"][arm]
        errors.extend(abs(reference["means"][k] - v) for k, v in zip(METRICS, values))
        check(reference["n_exact_sentences"] == round(values[0] * 4 * count) and
              reference["n_four_exact_blocks"] == round(values[1] * count),
              f"Exact counts disagree at {filename} {arm} {length}")
    primary = {}
    for i, name in enumerate(GAINS):
        sign = -1 if name == "nll_improvement" else 1
        def gain(length):
            return sign * (means["D", length][i] - means["B", length][i])
        tail = fmean(gain(n) for n in (16, 32, 64))
        for metric, actual in (("tail_D_minus_B", tail),
                               ("tail_minus_zero_D_minus_B", tail - gain(0))):
            primary.setdefault(metric, {})[name] = actual
            errors.append(abs(actual - summary["primary"][metric]["means"][name]))
    check(max(errors) <= 1e-10, f"Point estimates disagree in {filename}: {max(errors)}")
    return dict(sha256=sha(path), compared_point_estimates=len(errors), max_abs_error=max(errors),
                core_estimates=primary, checked_exact_counts=2 * len(ARMS) * len(LENGTHS))


@torch.no_grad()
def single_query(model, state, q, first):
    # Score each complete candidate independently, one prefix at a time, in float64.
    scores = []
    for tokens in core.ANSWERS[q]:
        terms = []
        for k, token in enumerate(tokens):
            logits = core.report_logits(model, state, q, tokens[:k]).double()
            terms.append(logits[token] - torch.logsumexp(logits, dim=0))
        scores.append(torch.stack(terms).sum())
    scores = torch.stack(scores)
    nll = float(torch.logsumexp(scores, dim=0) - scores[first])
    generated = []
    limit = 2 + max(len(a) for answers in core.ANSWERS for a in answers)
    for _ in range(limit):
        logits = core.report_logits(model, state, q, tuple(generated))
        token = int(logits.argmax())
        generated.append(token)
        if token == core.EOS_ID:
            break
    return [core.TOKENS[t] for t in generated], nll


def replay(lookup, seeds):
    max_error = 0.
    tested = []
    for index, init in enumerate(INITS):
        seed = seeds[index * (len(seeds) - 1) // (len(INITS) - 1)]
        ck = torch.load(ROOT / f"checkpoint-{init}.pt", map_location="cpu", weights_only=True)
        check(ck["init"] == init and ck["steps"] == 320, f"Unexpected checkpoint for {init}")
        model = core.make_model(init)
        n = 0
        for prepared, first, second in product((False, True), (0, 1), (0, 1)):
            base = ck["base"]
            if prepared:
                base = {k: v + ck["prep"][k] for k, v in base.items()}
            states = trajectory.trace(model, base, seed, first, (0, 64), second_coupled=second)
            for length, end in states.items():
                for arm in ("CD" if prepared else "AB"):
                    state = end
                    if arm == "B":
                        state = {k: v + ck["reader_base"][k] for k, v in end.items()}
                    if arm == "D":
                        state = {k: v - ck["prep"][k] + ck["reader_prep"][k] for k, v in end.items()}
                    with torch.no_grad():
                        acc = float(core.normal_accuracy(model, state, core.episode(seed)))
                    for q in (0, 1):
                        key = init, seed, arm, length, first, second, q
                        row = lookup[key]
                        generation, nll = single_query(model, state, q, first)
                        check(generation == row["generation"] and acc == row["task_acc"],
                              f"Generation or numeric accuracy mismatch at {key}")
                        error = abs(nll - row["nll"])
                        check(error <= 3e-5, f"Candidate NLL mismatch at {key}: {error}")
                        max_error = max(max_error, error)
                        n += 1
        tested.append(dict(init=init, episode=seed, checked_reports=n))
    return dict(sample=tested, checked_reports=sum(r["checked_reports"] for r in tested),
                max_abs_nll_error=max_error, nll_tolerance=3e-5)


def verify():
    torch.set_num_threads(1)
    manifest_path = ROOT / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    seeds = manifest["evaluation_seeds"]
    check(tuple(manifest["initializations"]) == INITS and seeds == list(range(821000, 821032)),
          "Unexpected sealed initialization or episode grid")
    required = {f"checkpoint-{i}.pt" for i in INITS}
    check(set(manifest["checkpoints"]) == required and required.issubset(manifest["files"]),
          "The five replay checkpoints must be bound by the manifest")
    for path, expected in manifest["files"].items():
        check(sha(ROOT / path) == expected, f"Manifest digest mismatch: {path}")
    lookup, hashes = read_predictions(seeds)
    summaries = {name: verify_summary(name, second, lookup, seeds, hashes)
                 for name, second in (("summary.json", None), ("fixed-second-A.json", 0),
                                      ("fixed-second-B.json", 1))}
    report = dict(status="pass", manifest_sha256=sha(manifest_path), verified_inputs=len(manifest["files"]),
                  prediction_sha256=hashes, n_responses=len(lookup), reports_per_init=len(lookup)//len(INITS),
                  summaries=summaries, replay=replay(lookup, seeds), verification_script_sha256=sha(Path(__file__)))
    target = ROOT / "verification.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(target)
    print(target)


if __name__ == "__main__":
    verify()

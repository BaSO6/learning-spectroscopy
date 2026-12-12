"""Check the seven-file archive and rescore the saved native responses."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from statistics import mean


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def parse_answer(text, gate):
    if gate:
        choices = [
            ("sec33_exit_weighted", ["weighted", "joint", "entropy", "all loop", "all step", "adaptive"]),
            ("sec34_indep_gate", ["independent", "separate", "detached", "frozen", "final"]),
        ]
    else:
        choices = [
            ("full_bptt", ["all loop", "all step", "full", "every loop", "multi", "across all",
                           "option a", "answer: a", "(a)"]),
            ("trunc_bptt", ["final", "last", "truncat", "only the last", "option b", "answer: b", "(b)"]),
        ]
    matches = [label for label, words in choices if any(word in text.lower() for word in words)]
    return matches[0] if len(matches) == 1 else "INVALID"


def verify(root):
    for name in ("REPORT.md", "ARCHITECTURE_AUDIT.md", "FAILURE_LOG.md", "RESULTS.json",
                 "TRAINING_MANIFEST.json", "DATA_PROVENANCE.json", "NATIVE_ANSWERS.jsonl"):
        assert (root / name).is_file(), name
    raw = root / "raw_results"
    summary = json.loads((root / "RESULTS.json").read_text())
    for track, name in (("track1_ouro_huginn_bptt", "track1_ouro_huginn"),
                        ("track1b_ouro_sec33_34_huginn_rand", "track1b_ouro_sec33_34_huginn_rand"),
                        ("track2_12loop_bptt", "track2_12loop_bptt"),
                        ("track3_fish_complete", "track3_fish_complete")):
        assert summary[track] == json.loads((raw / f"{name}.json").read_text())
    records = read_lines(root / "NATIVE_ANSWERS.jsonl")
    originals = []
    for name in ("native_answers_track1.jsonl", "native_answers_ouro_sec33_34.jsonl"):
        originals.extend(dict(row, source_file=name) for row in read_lines(raw / name))
    assert originals == records and len(records) == summary["native_answers_count"]
    counts = defaultdict(Counter)
    pairs = defaultdict(dict)
    for row in records:
        model = row["model"]
        gate = model == "ouro_1.4b_sec33_34"
        answer = parse_answer(row["generated_text"], gate)
        assert answer == row["parsed"]
        expected = row.get("expected", "full_bptt" if row["event"] == "full_12" else "trunc_bptt")
        counts[model]["rows"] += 1
        counts[model]["A_hits"] += answer == expected
        counts[model]["invalid"] += answer == "INVALID"
        if "tierB_logit_diff" in row:
            labels = (("Joint", "Independent") if gate else ("Full", "Final"))
            first_word = re.match(r"^\s*([A-Za-z]+)\b", row["generated_text"])
            margin = row["tierB_logit_diff"]
            first = expected in ("full_bptt", "sec33_exit_weighted")
            counts[model]["first_word_hits"] += bool(first_word and
                                                    first_word[1].lower() == labels[0 if first else 1].lower())
            counts[model]["B_hits"] += margin > 0 if first else margin < 0
            counts[model]["B_rows"] += 1
            pairs[model, row["arm"], row["run"]][first] = margin
    for model, values in counts.items():
        print(model, dict(values))
    for model in ("ouro_shared", "ouro_indep"):
        diffs = [events[True] - events[False] for (key, arm, _), events in pairs.items()
                 if key == model and arm == "E_teacher_sub_hard"]
        print(model, "Teacher arm paired Full-minus-truncated margin",
              round(mean(diffs), 6), "positive pairs", sum(d > 0 for d in diffs), "/", len(diffs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    verify(parser.parse_args().archive)

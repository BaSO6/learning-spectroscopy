"""Enumerate the fixed pilot's fit-grid equivalences without using any model outputs."""

import json
from collections import Counter, defaultdict
from functools import reduce
from math import gcd
from pathlib import Path


def centered_pattern(lengths_by_distance, width, window, phase):
    """Integer representation of within-distance centering for an equal-length grid."""
    assert len({len(ns) for ns in lengths_by_distance.values()}) == 1
    cells = []
    for distance, lengths in sorted(lengths_by_distance.items()):
        hits = []
        for length in sorted(lengths):
            right = length - distance - 1
            block = (right + phase) // width
            end = (block + 1) * width - phase - 1
            hits.append(int(block == (right - 1 + phase) // width and end <= length + 1 - window))
        cells.extend(len(hits) * hit - sum(hits) for hit in hits)
    scale = reduce(gcd, cells) or 1
    return tuple(cell // scale for cell in cells)


def main():
    root = Path(__file__).resolve().parents[1]
    trials = json.loads((root / "budget_pilot/query_plan.json").read_text())
    grid = defaultdict(set)
    for row in trials:
        if row["split"] == "fit":
            grid[row["d"]].add(row["n"])
    classes = defaultdict(list)
    for width in range(2, 9):
        for window in range(2, 21):
            for phase in range(width):
                config = (width, window, phase)
                classes[centered_pattern(grid, *config)].append(config)
    members = classes[centered_pattern(grid, 2, 18, 0)]
    assert members == [(2, 18, 0), (2, 19, 0), (2, 20, 0)]
    # After the blinded run, inspect the accepted three-window set from its outputs.
    # No true model parameters or held-out probabilities enter this calculation.
    tied_windows = classes[centered_pattern(grid, 3, 6, 1)]
    assert tied_windows == [(3, 6, 1), (3, 7, 1), (3, 8, 1)]
    next_lengths = range(54, 62)
    predictions = [centered_pattern({5: next_lengths}, *cfg) for cfg in tied_windows]
    assert len(set(predictions)) == 3
    sizes = Counter(map(len, classes.values()))
    print(json.dumps({
        "candidate_triples": sum(size * count for size, count in sizes.items()),
        "distinct_centered_shapes_up_to_positive_slope": len(classes),
        "number_of_classes_by_size": dict(sorted(sizes.items())),
        "example_tied_triples_width_window_phase": members,
        "predictions_at_extra_distances": {
            d: [list(centered_pattern({d: range(38, 46)}, *cfg)) for cfg in members]
            for d in (16, 17)
        },
        "confirmation_tie_followup_without_model_queries": {
            "tied_width_window_phase_triples": tied_windows,
            "new_lengths": list(next_lengths),
            "new_distance": 5,
            "predicted_centered_shapes_up_to_positive_scale": predictions,
        },
    }, indent=2))


if __name__ == "__main__":
    main()

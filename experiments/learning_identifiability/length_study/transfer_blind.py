"""Observer: accepts one labelled reference bank and anonymous 36-scalar observations."""
import json
import math
import sys


def features(values):
    norm = math.sqrt(sum(x*x for x in values))
    direction = [x/norm for x in values] if norm else [0.0]*len(values)
    return {"norm": [norm], "raw": values, "direction": direction}


def classify(target, library, metric):
    scores = {}
    for label, reference in library:
        distance = math.dist(target[metric], reference[metric])
        scores[label] = min(scores.get(label, float("inf")), distance)
    if math.isclose(scores["sequence"], scores["token"], abs_tol=1e-12, rel_tol=1e-12):
        return "tie"
    return min(scores, key=scores.get)


def main():
    payload = json.load(sys.stdin)
    bank = [(r["rule"], features(r["readouts"])) for r in payload["library"]]
    predictions = {}
    for trial, response in payload["observations"].items():
        target = features(response)
        predictions[trial] = {metric: classify(target, bank, metric) for metric in target}
    json.dump(predictions, sys.stdout, sort_keys=True)


if __name__ == "__main__":
    main()

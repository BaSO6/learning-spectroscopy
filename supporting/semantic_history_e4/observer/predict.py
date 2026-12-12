"""Submit predictions for anonymous endpoint packets with a previously frozen observer."""
import argparse
import json
from pathlib import Path

import torch

from develop import ARMS, DESCS, ROOT, Reader, Report, d_only, digest, save_json


def load_frozen():
    manifest = json.loads((ROOT/"manifest.json").read_text())
    for filename, expected in manifest["files"].items():
        if digest(ROOT/filename) != expected:
            raise ValueError(f"Frozen file changed: {filename}")
    ck = torch.load(ROOT/"readers.pt", weights_only=True)
    readers = {}
    for arm in ARMS:
        readers[arm] = Reader().eval()
        readers[arm].load_state_dict(ck[arm])
    byte = Report().eval()
    byte.load_state_dict(ck["bytes"])
    return readers, byte, json.loads((ROOT/"calibration.json").read_text())


@torch.no_grad()
def read_one(packet, readers, byte, cals):
    if set(packet) != {"id","arm","theta","d"}:
        raise ValueError("The anonymous interface permits only id, arm, theta and d")
    arm = packet["arm"]
    d = torch.tensor(packet["d"], dtype=torch.float32)[None, :]
    theta = torch.tensor(packet["theta"], dtype=torch.float32)[None, :]
    if theta.shape != (1,32) or d.shape != (1,3) or not torch.isfinite(theta).all() or not torch.isfinite(d).all():
        raise ValueError("Malformed endpoint or descriptor")
    lo, hi = (0, -.8, -.75), (1, .8, .75)
    if any(x < a-1e-7 or x > b+1e-7 for x,a,b in zip(d[0].tolist(), lo, hi)):
        raise ValueError("Out-of-domain descriptor")
    model = readers[arm]
    # Posthoc offset is a fixed part of this particular readout.
    endpoint = theta + model.offset() if arm == "posthoc" else theta
    mean, scale = model(endpoint, d)
    c = cals[arm]
    radius = torch.tensor(c["quantiles"]) * scale[0]
    l, h = mean[0]-radius, mean[0]+radius
    known = any(torch.allclose(d[0], d.new_tensor(v), rtol=0, atol=1e-7) for v in DESCS)
    return dict(id=packet["id"], arm=arm, rho=float(mean[0,0]), cosine=float(mean[0,1]),
                rho_interval=[max(0., float(l[0])), float(h[0])],
                cosine_interval=[max(-1., float(l[1])), min(1., float(h[1]))],
                abstain=bool(scale.mean() > c["rejection_scale"]), novel_descriptor=not known,
                report=byte.generate(mean)[0], d_only=d_only(d, c["d_only"])[0].tolist(),
                train_mean=c["d_only"]["mean"])


def submit(src, dest):
    if dest.parent.resolve() != ROOT or dest.exists():
        raise ValueError("Expected a new prediction file inside the observer directory")
    readers, byte, cals = load_frozen()
    seen = set()
    # Repeated identical numeric packets are read independently of row order and ID.
    with src.open() as stream, dest.open("x") as out:
        for line in stream:
            row = json.loads(line)
            key = row["id"], row["arm"]
            if key in seen:
                raise ValueError("Repeated packet ID in the same arm")
            seen.add(key)
            result = read_one(row, readers, byte, cals)
            out.write(json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    if not seen:
        raise ValueError("No anonymous packets")
    seal = dict(observer_manifest_sha256=digest(ROOT/"manifest.json"), input_sha256=digest(src),
                output_sha256=digest(dest), records=len(seen), file=dest.name)
    save_json(dest.with_suffix(".sha256.json"), seal)
    print(json.dumps(seal), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("packets", type=Path)
    cli.add_argument("destination", type=Path, nargs="?", default=ROOT/"predictions.jsonl")
    args = cli.parse_args()
    submit(args.packets, args.destination)

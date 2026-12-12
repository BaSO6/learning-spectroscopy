"""Audit only development episodes, shared training semantics and single-packet inference."""
import itertools
import json
import torch
from torch.nn import functional as F

import shared
from develop import DESCS, ROOT, arrays, endpoints, digest, save_json
from predict import load_frozen, read_one


def run():
    readers, byte, cal = load_frozen()
    checks = 0
    max_endpoint = max_truth = 0.
    for idx, (init, kind, d) in enumerate(itertools.product(shared.INITS, range(3), DESCS)):
        seed = 4_550_000 + idx
        data = shared.make_batch(seed)
        alt = shared.intervene(data, d)
        strength = (.15, .4, .85)[idx % 3]
        origin = shared.start(init, seed, "posthoc")
        pool = (origin[None], torch.tensor([d]), torch.tensor([kind]), torch.tensor([strength]),
                {k:v[None] for k,v in data.items()}, {k:v[None] for k,v in alt.items()})

        def loss(theta, batch):
            logits, h = shared.numeric(theta, batch["x"])
            w = batch["weight"]
            value = (w * F.cross_entropy(logits, batch["y"], reduction="none")).mean()
            if kind == 1:
                value += 2 * strength * (w * h.square().sum(1)).mean()
            if kind == 2:
                first, second = batch["pairs"].T
                value += strength * ((h[first] - h[second]).square().sum(1) *
                                     (w[first]+w[second])/2).mean()
            return value

        for arm, model in readers.items():
            shift = model.offset().detach()
            theta = shared.start(init, seed, arm)
            u = shared.step(theta, data, loss)
            v = shared.step(theta, alt, loss)
            factual = theta + u
            observed, _, y = endpoints(pool, shift, arm == "prospective")
            expected = factual + shift if arm == "posthoc" else factual
            max_endpoint = max(max_endpoint, (observed[0]-expected).abs().max().item())
            max_truth = max(max_truth, (y[0]-torch.tensor(shared.effects(u, v))).abs().max().item())
            if idx % 31 == 0:
                packet = dict(id="first", arm=arm, theta=factual.tolist(), d=d)
                a = read_one(packet, readers, byte, cal)
                b = read_one(dict(packet, id="second"), readers, byte, cal)
                if {k:v for k,v in a.items() if k!="id"} != {k:v for k,v in b.items() if k!="id"}:
                    raise ValueError("Predicted values depend on anonymous ID")
                _, _, p, _ = arrays(model, pool, arm)
                if max(abs(p[0, j].item() - a[k]) for j,k in enumerate(("rho","cosine"))) > 2e-6:
                    raise ValueError("Packaged inference differs from development inference")
            checks += 1
    if max_endpoint > 2e-6 or max_truth > 3e-6:
        raise ValueError((max_endpoint, max_truth))
    save_json(ROOT/"development-verification.json",
              dict(frozen_manifest_sha256=digest(ROOT/"manifest.json"),
                   independent_arm_episode_intervention_checks=checks,
                   factual_endpoint_max_error=max_endpoint, rho_cosine_max_error=max_truth,
                   per_packet_predictions_id_invariant=True))


if __name__ == "__main__":
    run()

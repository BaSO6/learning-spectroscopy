"""Build a public reference bank, then simulate anonymized held-out trainers."""
from itertools import product
from pathlib import Path
import secrets

import numpy as np
import torch
from common import audit_readout, answer_loss, digest, make_item, observe
from runtime import ckpt, initialise, reset, write_json

OUT = Path("results")
RATES = {
    "reference": {"sgd": (1e-4, 2e-4), "adamw": (1e-5, 3e-5)},
    "test": {"sgd": (1.25e-4, 1.75e-4), "adamw": (1.5e-5, 2.5e-5)},
}
SEEDS = {"reference": range(51801, 51805), "test": range(61901, 61909)}
MOMENTA = {"reference": (0., .65), "test": (.25, .80)}


def specs(split):
    for optimizer, rates in RATES[split].items():
        for seed, rate, momentum, rule in product(SEEDS[split], rates, MOMENTA[split], ("sequence", "token")):
            yield dict(optimizer=optimizer, seed=seed, rate=rate, momentum=momentum, rule=rule)


def main():
    model, tok, active = initialise()
    params = list(active.values())
    start = ckpt(params)
    prompts, yes, no = audit_readout(model, tok)
    readout = (prompts[:3], yes, no)
    baseline = observe(model, readout)
    items = {}
    used = set()
    for seeds in SEEDS.values():
        for seed in seeds:
            rng = np.random.default_rng(seed)
            sequence = []
            while len(sequence) < 3:
                a, b = rng.integers(53, 149, size=2).tolist()
                key = tuple(sorted((a,b)))
                if key in used:
                    continue
                used.add(key)
                sequence.append(make_item(tok, a, b))
            items[seed] = sequence
    write_json(OUT/"transfer_items.json", {seed:[it[2] for it in seq] for seed,seq in items.items()})

    secret = list(specs("test"))
    secrets.SystemRandom().shuffle(secret)
    key = {"salt":secrets.token_hex(32), "trials":{secrets.token_hex(12):row for row in secret}}
    write_json(OUT/"transfer_commit.json", {"sha256":digest(key)})
    write_json(OUT/"transfer_private.json", key)

    def run(row):
        reset(params, start)
        if row["optimizer"] == "sgd":
            opt = torch.optim.SGD(params, lr=row["rate"], momentum=row["momentum"])
        else:
            opt = torch.optim.AdamW(params, lr=row["rate"], betas=(row["momentum"],.999), weight_decay=.01)
        weights = (.5,.5) if row["rule"]=="sequence" else (.2,.8)
        values = []
        for item in items[row["seed"]]:
            opt.zero_grad(set_to_none=True)
            loss = weights[0]*answer_loss(model,item,0,2) - weights[1]*answer_loss(model,item,1,8)
            loss.backward()
            opt.step()
            values.extend((observe(model,readout)-baseline).tolist())
        model.zero_grad(set_to_none=True)
        return values

    library = []
    for row in specs("reference"):
        library.append(dict(**row, readouts=run(row)))
        if len(library)%16 == 0:
            print("reference",len(library),flush=True)
    write_json(OUT/"transfer_library.json", library)
    support = {}
    for trial, row in key["trials"].items():
        source = "adamw" if row["optimizer"]=="sgd" else "sgd"
        support[trial] = dict(reference_optimizer=source, readouts=np.round(run(row),5).tolist())
        if len(support)%16 == 0:
            print("sealed",len(support),flush=True)
    write_json(OUT/"transfer_support.json", support)


if __name__ == "__main__":
    main()

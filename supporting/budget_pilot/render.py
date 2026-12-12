"""Single archival interface stage: render only the permitted observations."""

import json
import os
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = Path(os.environ.get("CHANNEL_AUDIT", str(HERE.parent / "channel_audit")))
GRID = [
    ("fit", range(38, 46), (3, 7, 11, 15, 19), range(32, 37)),
    ("test", range(47, 52), (2, 6, 8, 13, 17, 25), range(40, 44)),
]


def selected():
    old = json.loads((ARCHIVE / "fixture_hashes.json").read_text())
    index = {(t["split"], t["n"], t["d"]): i for i, t in enumerate(old)}
    items = [
        dict(split=sp, n=n, d=d, source=oi, cell=index[sp, n, d])
        for sp, ns, ds, ii in GRID
        for n in ns
        for d in ds
        for oi in ii
    ]
    assert len(items) == 320 and len({(t["cell"], t["source"]) for t in items}) == 320
    return items


def main():
    rows = selected()
    (HERE / "query_plan.json").write_text(json.dumps(rows, indent=2))
    dest = HERE / "observations"
    dest.mkdir(exist_ok=True)
    for file in sorted((ARCHIVE / "records").glob("*.npz")):
        with np.load(file) as raw:
            st = raw["prob"]
            p = np.stack([st[t["cell"], :, :, t["source"], :] for t in rows])
        ids = np.argsort(-p, axis=-1, kind="stable")[..., :5]
        val = np.take_along_axis(p, ids, axis=-1)
        top = ids[..., 0]
        assert p.shape == (320, 2, 3, 16) and np.array_equal(top, p.argmax(-1))
        np.savez_compressed(
            dest / f"{file.stem}-top5.npz", ids=ids.astype("uint8"), probability=val
        )
        np.savez_compressed(dest / f"{file.stem}-greedy.npz", token=top.astype("uint8"))
    assert len(list(dest.glob("*.npz"))) == 20


if __name__ == "__main__":
    main()

"""Score the matched-composition test and each last-event-matched test."""
import hashlib
import json
from pathlib import Path

import analysis


ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    manifest = json.loads((ROOT / "manifest.json").read_text())
    files = {}
    rows = []
    for init in manifest["initializations"]:
        p = ROOT / f"predictions-{init}.json"
        raw = p.read_bytes()
        files[p.name] = hashlib.sha256(raw).hexdigest()
        values = json.loads(raw)
        if {r["init"] for r in values} != {init} or {r["episode"] for r in values} != set(manifest["evaluation_seeds"]):
            raise ValueError("Unexpected initialization or episode")
        rows.extend(values)
    splits = {
        "summary.json": [r for r in rows if r["condition"] != r["second"]],
        "fixed-second-A.json": [r for r in rows if r["second"] == 0],
        "fixed-second-B.json": [r for r in rows if r["second"] == 1],
    }
    for name, selected in splits.items():
        result = analysis.analyze(selected)
        result["input_sha256"] = files
        if result["n_records"] != 20480:
            raise ValueError("Unexpected sealed grid")
        (ROOT / name).write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        print(name, len(selected))

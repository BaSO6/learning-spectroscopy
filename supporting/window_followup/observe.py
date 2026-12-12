"""The checkpoint runner only releases the Top-5 interface and a counted input ledger."""
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from common import HERE, OLD, ENDPOINT, NEW_SEED, LENGTHS, trials
import fixture
from position_builder import new_model

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    config = next(c for c in json.loads((OLD/"sealed_manifest.json").read_text())["truth"] if c["endpoint"] == ENDPOINT)
    checkpoint = OLD / "checkpoints" / (ENDPOINT + ".pt")
    model = new_model(config).eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
    fixture.SEED = NEW_SEED
    ids, probabilities, ledger = [], [], []
    with gzip.open(OLD / "input_ledger.jsonl.gz", "rt") as f:
        previous_hashes = {json.loads(line)[-1] for line in f}
    assert len(previous_hashes) == 1920

    batches = []
    for n in LENGTHS:
        rows, _ = fixture.fixture(n, 5)
        selected = list(trials(n))
        batch = rows.reshape(2,3,48,n+2,4)[:, :, selected].transpose(2,0,1,3,4).copy()
        for i, trial in enumerate(selected):
            for key in range(2):
                for edit in range(3):
                    record = batch[i,key,edit].astype("<i8")
                    sha = hashlib.sha256(record.tobytes()).hexdigest()
                    ledger.append(dict(n=n, d=5, trial=trial, key=key, edit=edit, sha256=sha))
        batches.append(batch.reshape(-1, n + 2, 4))
    hashes = {r["sha256"] for r in ledger}
    assert len(hashes) == len(ledger) == 78 and not hashes.intersection(previous_hashes)
    assert sum(len(b) for b in batches) == 78
    # One-shot marker prevents accidentally measuring the checkpoint a second time.
    with (HERE / "started.json").open("x") as f:
        json.dump(dict(checkpoint_sha256=digest(checkpoint), planned=78, cuda_device=torch.cuda.get_device_name()), f)
    for b in batches:
        full = model(torch.as_tensor(b, device="cuda")).float().softmax(-1).cpu().numpy().reshape(-1,2,3,16)
        ix = np.argsort(-full, axis=-1, kind="stable")[..., :5]
        ids.append(ix.astype("uint8"))
        probabilities.append(np.take_along_axis(full, ix, axis=-1))
    np.savez_compressed(HERE / "top5.npz", ids=np.concatenate(ids), probability=np.concatenate(probabilities))
    (HERE / "ledger.json").write_text(json.dumps(ledger, indent=2))
    (HERE / "receipt.json").write_text(json.dumps(dict(device=torch.cuda.get_device_name(), prior_queries=len(previous_hashes),
       new_single_answer_inputs=len(ledger), total_queries=len(hashes | previous_hashes),
       model_batches=len(batches), library_torch=torch.__version__, input_generator_sha256=digest(fixture.__file__),
       checkpoint_sha256=digest(checkpoint)), indent=2))

if __name__ == "__main__":
    main()

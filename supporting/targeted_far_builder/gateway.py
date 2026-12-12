"""Local two-way transport; the selection process receives only the anonymous interface."""
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HOST = "huawei-current"
REMOTE = "/home/ma-user/work/fish_targeted_far_20261202/targeted_far_builder"
PYTHON = "/home/ma-user/modelarts/user-job-dir/rsi_free_local/envs/qwen-vllm/bin/python"
COUNTS = {"fit": 160, "active": 36, "far": 136}


def endpoint_ids():
    return json.loads((HERE / "anonymous/endpoint_ids.json").read_bytes())


def request_stage(name, plans):
    """Retrieve Top-5 arrays by requested UID, stage, and literal row order."""
    if name not in COUNTS or set(plans) != set(endpoint_ids()):
        raise ValueError("Invalid stage or incomplete endpoint list.")
    ordered = {}
    for uid in sorted(plans):
        rows = [tuple(map(int, t)) for t in plans[uid]]
        if len(rows) != COUNTS[name] or len(rows) != len(set(rows)):
            raise ValueError(f"{name}: expected {COUNTS[name]} unique trajectories per endpoint.")
        ordered[uid] = rows
    local = HERE / "anonymous" / name
    local.mkdir(exist_ok=True)
    query_file = local / "requests.json"
    encoded = json.dumps(ordered, separators=(",", ":")).encode()
    if query_file.exists() and query_file.read_bytes() != encoded:
        raise ValueError("An immutable stage already has different requests.")
    query_file.write_bytes(encoded)
    sent_hash = hashlib.sha256(encoded).hexdigest()
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST]
    remote_stage = f"{REMOTE}/anonymous/{name}"
    subprocess.run([*ssh, f"mkdir -p {remote_stage}"], check=True)
    subprocess.run(["rsync", "-t", str(query_file), f"{HOST}:{remote_stage}/requests.incoming"], check=True)
    subprocess.run([*ssh, f"cd {REMOTE} && CUDA_VISIBLE_DEVICES=1 {PYTHON} serve.py {name} {sent_hash}"], check=True)
    subprocess.run(["rsync", "-rt", "--exclude=requests.incoming", f"{HOST}:{remote_stage}/", str(local) + "/"], check=True)
    response = {}
    for uid in sorted(plans):
        with np.load(local / f"{uid}.npz") as f:
            assert set(f.files) == {"ids", "probability"}
            ids, prob = f["ids"], f["probability"]
        assert ids.shape == prob.shape == (COUNTS[name], 2, 3, 5)
        response[uid] = (ids, prob)
    return response

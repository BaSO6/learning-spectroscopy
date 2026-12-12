"""Transport stage requests. Policy calculations and endpoint inference both run on Huawei."""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from targeted_far_builder.gateway import request_stage

REMOTE = "/home/ma-user/work/fish_targeted_far_20261202/targeted_far_policy"
PYTHON = "/home/ma-user/modelarts/user-job-dir/rsi_free_local/envs/qwen-vllm/bin/python"
HOST = "huawei-current"

for stage, action in [("fit", "select"), ("active", "seal"), ("far", "score")]:
    subprocess.run(["rsync", "-t", f"{HOST}:{REMOTE}/{stage}_requests.json", str(HERE)+"/"], check=True)
    plan = json.loads((HERE / f"{stage}_requests.json").read_text())
    request_stage(stage, plan)
    subprocess.run(["ssh", "-o", "BatchMode=yes", HOST,
                    f"cd {REMOTE} && sha256sum -c freeze.sha256 && {PYTHON} policy.py {action}"], check=True)
subprocess.run(["rsync", "-rt", "--exclude=__pycache__", f"{HOST}:{REMOTE}/", str(HERE)+"/"], check=True)

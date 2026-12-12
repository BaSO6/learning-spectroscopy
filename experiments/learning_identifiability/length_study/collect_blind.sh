#!/usr/bin/env bash
# Freeze public predictions locally before collecting the model-side truth labels.
set -euo pipefail
cd "$(dirname "$0")"
cloud="huawei-current:work/learning_identifiability_20261210/length_study"
subfolder=""
if [[ "${1:-}" == "--answer-first" ]]; then
    subfolder="answer_first/"
fi
dest="${subfolder}results"
for name in transfer_commit transfer_library transfer_support; do
    scp -q "$cloud/${dest}/${name}.json" "$dest/"
done
if [[ -n "$subfolder" ]]; then
    /usr/bin/python3 freeze.py --answer-first
else
    /usr/bin/python3 freeze.py
fi
for name in transfer_private transfer_items; do
    scp -q "$cloud/${dest}/${name}.json" "$dest/"
done
if [[ -n "$subfolder" ]]; then
    /opt/miniconda3/envs/grid/bin/python score_transfer.py --answer-first
else
    /opt/miniconda3/envs/grid/bin/python score_transfer.py
fi

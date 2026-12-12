#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD:$PWD/..:$HOME/work/fish_ouro_20261202/deps:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OURO_BASE="$HOME/.cache/huggingface/hub/models--ByteDance--Ouro-1.4B/snapshots/574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
exec "$HOME/modelarts/user-job-dir/rsi_free_local/envs/qwen-vllm/bin/python" -u "$@"

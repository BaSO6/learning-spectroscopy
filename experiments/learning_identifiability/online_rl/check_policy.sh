set -eu
export CUDA_VISIBLE_DEVICES=0
for arm in untouched task_only structured; do bash launch.sh verify_policy.py "$arm"; done

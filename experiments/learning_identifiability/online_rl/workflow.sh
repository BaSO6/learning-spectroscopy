#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/vendor:${PYTHONPATH:-}"
bash launch.sh -c "import scipy.optimize"
mkdir -p logs
bash launch.sh trainer.py seal
arm_fit() {
   bash launch.sh trainer.py "$1" && bash launch.sh observer.py "$1"
}
(CUDA_VISIBLE_DEVICES=0; export CUDA_VISIBLE_DEVICES; arm_fit untouched && arm_fit structured) >logs/fit0.log 2>&1 &
a=$!
(CUDA_VISIBLE_DEVICES=1; export CUDA_VISIBLE_DEVICES; arm_fit task_only) >logs/fit1.log 2>&1 &
b=$!
wait "$a"
wait "$b"
bash launch.sh observer.py freeze
evaluate_arm() {
    local arm=$1
    for ep in 0 1 2; do
        bash launch.sh predict.py "$arm" "$ep" && bash launch.sh score.py "$arm" "$ep" || return 1
    done
}
(CUDA_VISIBLE_DEVICES=0; export CUDA_VISIBLE_DEVICES; evaluate_arm untouched && evaluate_arm structured) >logs/test0.log 2>&1 &
a=$!
(CUDA_VISIBLE_DEVICES=1; export CUDA_VISIBLE_DEVICES; evaluate_arm task_only) >logs/test1.log 2>&1 &
b=$!
wait "$a"
wait "$b"
touch data/finished

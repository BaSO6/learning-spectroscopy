#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/vendor:${PYTHONPATH:-}"
fit() { bash launch.sh observer.py "$1"; }
(CUDA_VISIBLE_DEVICES=1; export CUDA_VISIBLE_DEVICES; fit task_only && fit structured) >logs/recover1.log 2>&1 &
pid1=$!
(CUDA_VISIBLE_DEVICES=0; export CUDA_VISIBLE_DEVICES; fit untouched) >logs/recover0.log 2>&1 &
pid0=$!
wait "$pid0"
wait "$pid1"
bash launch.sh observer.py freeze
test_one() { bash launch.sh predict.py "$1" "$2" && bash launch.sh score.py "$1" "$2"; }
(CUDA_VISIBLE_DEVICES=0; export CUDA_VISIBLE_DEVICES; test_one untouched 0 && test_one structured 0 && test_one task_only 1 && test_one untouched 2 && test_one task_only 2) >logs/test0.log 2>&1 &
pid0=$!
(CUDA_VISIBLE_DEVICES=1; export CUDA_VISIBLE_DEVICES; test_one task_only 0 && test_one untouched 1 && test_one structured 1 && test_one structured 2) >logs/test1.log 2>&1 &
pid1=$!
wait "$pid0"
wait "$pid1"
touch data/finished

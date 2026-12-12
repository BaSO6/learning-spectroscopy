set -eu
cd /home/ma-user/work/fish_mech_dec_20261202/probability_transport/tracer
export CUDA_VISIBLE_DEVICES="$1"
export HF_HUB_OFFLINE=1
export PYTHONPATH=/home/ma-user/work/fish_ouro_20261202/deps:/home/ma-user/work/fish_ouro_20261202/control/legacy_src
export OURO_BASE=$(echo /home/ma-user/.cache/huggingface/hub/models--ByteDance--Ouro-1.4B/snapshots/*)
PYBIN=/home/ma-user/modelarts/user-job-dir/rsi_free_local/envs/qwen-vllm/bin/python
sha256sum -c frozen.sha256
if [ "$1" = 0 ]; then arms='A B'; else arms='B0 C'; fi
for seed in 173 347 619; do
 for arm in $arms; do
  "$PYBIN" -u experiment.py train "$seed" "$arm"
  "$PYBIN" -u experiment.py evaluate "$seed" "$arm"
 done
done
if [ "$1" = 0 ]; then "$PYBIN" -u experiment.py evaluate 0 base; fi

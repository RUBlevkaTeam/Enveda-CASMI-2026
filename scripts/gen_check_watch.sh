#!/usr/bin/env bash
# Run scripts/gen_check.py on the training snapshot of step $1 once it appears (copied first: training keeps only two).
#   setsid nohup bash scripts/gen_check_watch.sh 16000 &
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd); G=/mnt/raid/ashot/gen; S=$G/ckpt/run1/mlm_training_step_$1.pt
until [ -f $S ] && [ $(( $(date +%s) - $(stat -c %Y $S) )) -gt 120 ]; do sleep 300; done
mkdir -p $G/ckpt/eval; cp $S $G/ckpt/eval/; cp $G/ckpt/run1/train.yaml $G/ckpt/eval/
OMP_NUM_THREADS=8 $G/venv/bin/python $ROOT/scripts/gen_check.py --ckpt $G/ckpt/eval/mlm_training_step_$1.pt > $G/logs/gen_check_$1.log 2>&1

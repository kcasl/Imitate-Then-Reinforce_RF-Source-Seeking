#!/usr/bin/env bash
set -euo pipefail
cd /data/jw_workspace/MIMO/MIMOPathFinder
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate MIMO
export CUDA_VISIBLE_DEVICES=0
LOGDIR=/data/jw_workspace/MIMO/MIMOPathFinder/outputs/split_fix
mkdir -p "$LOGDIR"
# Keep the DAgger clone that passed the easy gate; do not let PPO overwrite it.
if [[ -f checkpoints/adwa_split_best.pt && ! -f checkpoints/adwa_split_dagger_easy.pt ]]; then
  cp checkpoints/adwa_split_best.pt checkpoints/adwa_split_dagger_easy.pt
fi
exec python -u train_adwa_curriculum.py \
  --timesteps 70000 \
  --log-dir "$LOGDIR" \
  --init-checkpoint checkpoints/adwa_split_dagger_easy.pt \
  --eval-interval 10000 \
  --eval-episodes 6 \
  --critic-warmup 2 \
  --checkpoint-interval 20000 \
  2>&1 | tee "$LOGDIR/train.log" /data/jw_workspace/MIMO/MIMOPathFinder/outputs/train_adwa_split.log

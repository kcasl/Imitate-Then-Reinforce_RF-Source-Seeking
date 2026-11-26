#!/usr/bin/env bash
# Five independent training seeds (SAVN/MAGNet protocol).
# Remaining seeds run sequentially on the same GPU after the current seed finishes.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PY:-/home/robust_lab/anaconda3/envs/MIMO/bin/python}"
SEEDS=(7 11 23 29 31)

run_one() {
  local gpu="$1" memflag="$2" tag="$3" seed="$4"
  local dir="outputs/v5_protocol/${tag}_s${seed}"
  mkdir -p "$dir"
  if [[ -f "$dir/train.log" ]] && grep -q "saved .* phase=final\|best val=" "$dir/train.log"; then
    echo "skip finished $dir"
    return
  fi
  echo "GPU${gpu} $tag seed=${seed}"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" scripts/train.py --protocol v5 $memflag --seed "$seed" \
    --log-dir "$dir" --ckpt-prefix "adwa_v5_${tag}_s${seed}" \
    >> "$dir/train.log" 2>&1
}

# Usage: ./scripts/run_v5_seeds.sh nomem 0
#        ./scripts/run_v5_seeds.sh smt 1
tag="${1:?nomem or smt}"
gpu="${2:?gpu index}"
memflag="--no-memory"
if [[ "$tag" == "smt" ]]; then memflag=""; fi
for seed in "${SEEDS[@]}"; do
  run_one "$gpu" "$memflag" "$tag" "$seed"
done

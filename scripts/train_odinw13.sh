#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd -- "${AQPO_WORK_DIR:-$project_dir}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONHASHSEED=42
export PYTHONPATH="$project_dir${PYTHONPATH:+:$PYTHONPATH}"

seed=42
if [[ ${1:-} =~ ^[0-9]+$ ]]; then
    seed=$1
    shift
fi

exec python -Bu "$project_dir/main.py" \
    --config-file "$project_dir/configs/odinw13" \
    --model-config-file "$project_dir/groundingdino/config/GroundingDINO_SwinT_OGC_dt_aqpo.py" \
    --model-checkpoint-path groundingdino_swint_ogc.pth \
    --output-dir "output/odinw13" \
    --seed "$seed" \
    --num-gpus 1 --shuffle-tasks --lora-lr 0.001 --lora-weight-decay 0.01 "$@"

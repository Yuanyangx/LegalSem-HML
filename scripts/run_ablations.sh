#!/usr/bin/env bash
# Reproduce Full LegalSem-HML and Table 4 Ablation Variants (1)-(9)
set -euo pipefail

DATASET="${1:-goppc150}"
DATA_DIR="${2:-data/${DATASET}}"
CONFIG="configs/${DATASET}.yaml"
SEEDS=(42 43 44 45 46)

for SEED in "${SEEDS[@]}"; do
  python train.py --config "${CONFIG}" --data-dir "${DATA_DIR}" \
    --seed "${SEED}" --output-dir "outputs/${DATASET}_full_s${SEED}"

  for VARIANT in 1 2 3 4 5 6 7 8 9; do
    python train.py --config "${CONFIG}" --data-dir "${DATA_DIR}" \
      --ablation "${VARIANT}" --seed "${SEED}" \
      --output-dir "outputs/${DATASET}_abl${VARIANT}_s${SEED}"
  done
done

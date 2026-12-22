#!/bin/bash
# Ablation: 11 input configurations x 5 seeds on one split.
#   bash run_ablation.sh random   -> $CRG_RESULTS/cnn/random (per-split normalisation)
#   bash run_ablation.sh block    -> $CRG_RESULTS/cnn/block  (0.75 deg blocks, 0.3 deg buffer,
#                                    training statistics for normalisation)
# Optional: CONFIGS="B_dem E_all" SEEDS_OVERRIDE="42" to run a subset.
source "$(dirname "$0")/_common.sh"
SPLIT=${1:?usage: run_ablation.sh random|block}
case $SPLIT in
  random) NORM=per_split ;;
  block)  NORM=train ;;
  *) echo "unknown split $SPLIT"; exit 2 ;;
esac
read -r -a CFGS <<< "${CONFIGS:-${ABLATION_CONFIGS[*]}}"
read -r -a SDS <<< "${SEEDS_OVERRIDE:-${SEEDS[*]}}"
for CFG in "${CFGS[@]}"; do
  for SEED in "${SDS[@]}"; do
    $PY "$CNN_DIR/run_experiment.py" --config "$CFG" --seeds "$SEED" --split "$SPLIT" --norm-stats "$NORM" \
        --split-file "$REPO_DIR/splits/$SPLIT/seed_{seed}.npz" --out "$RES/$SPLIT" --skip-if-done
  done
done

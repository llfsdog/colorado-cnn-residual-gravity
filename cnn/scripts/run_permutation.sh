#!/bin/bash
# Permutation importance of E_all (5 seeds) on the random and blocked splits.
source "$(dirname "$0")/_common.sh"
for TREE in random block; do
  for SEED in "${SEEDS[@]}"; do
    $PY "$CNN_DIR/permutation_importance.py" --run-dir "$RES/$TREE/E_all/seed_$SEED/Uniform_Weights"
  done
done

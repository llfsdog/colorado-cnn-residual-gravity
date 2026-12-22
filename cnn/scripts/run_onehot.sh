#!/usr/bin/env bash
# Reviewer 1.4/1.12: two encodings, two splits, five fixed seeds (20 runs).
source "$(dirname "$0")/_common.sh"
for SPLIT in block random; do
  NORM=train
  if [[ "$SPLIT" == random ]]; then NORM=per_split; fi
  for CFG in D_dem_ref_lc_onehot E_all_onehot; do
    for SEED in "${SEEDS[@]}"; do
      "$PY" "$CNN_DIR/run_experiment.py" --config "$CFG" --seeds "$SEED"         --split "$SPLIT" --norm-stats "$NORM" --orientation fixed --landcover mode         --split-file "$REPO_DIR/splits/$SPLIT/seed_{seed}.npz"         --out "${CRG_RESULTS:-$REPO_DIR/results}/cnn_onehot/$SPLIT" --skip-if-done
    done
  done
done
"$PY" "$CNN_DIR/summarize_onehot.py"

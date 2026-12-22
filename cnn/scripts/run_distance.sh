#!/bin/bash
# Accuracy versus distance to the nearest training point: blocked splits WITHOUT buffer for
# block sizes 0.1, 0.25, 0.5 and 1.0 deg; A_pos_only, B_dem, E_all; seeds 42, 123, 456, 789, 2024.
# Output: $CRG_RESULTS/cnn/dist_b<deg>/<config>/seed_<s>/... (predictions.npz, split_indices.npz)
source "$(dirname "$0")/_common.sh"
for B in 0.1 0.25 0.5 1.0; do
  for CFG in A_pos_only B_dem E_all; do
    for SEED in 42 123 456 789 2024; do
      $PY "$CNN_DIR/run_experiment.py" --config "$CFG" --seeds "$SEED" --split block --block-deg "$B" --buffer-deg 0 \
          --norm-stats train --split-file "$REPO_DIR/splits/dist_b$B/seed_{seed}.npz" --out "$RES/dist_b$B" --skip-if-done
    done
  done
done

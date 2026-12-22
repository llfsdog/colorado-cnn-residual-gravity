#!/bin/bash
# Heteroscedastic head (mean + log-variance, Gaussian NLL) on the blocked split, B_dem and E_all,
# 5 seeds. Each run is followed by MC Dropout and validation-fitted temperature scaling for the
# total sigma and for its epistemic and aleatoric parts.
source "$(dirname "$0")/_common.sh"
for CFG in B_dem E_all; do
  for SEED in "${SEEDS[@]}"; do
    $PY "$CNN_DIR/run_experiment.py" --config "$CFG" --seeds "$SEED" --split block --norm-stats train --hetero \
        --split-file "$REPO_DIR/splits/block/seed_{seed}.npz" --out "$RES/block" --skip-if-done
    RUN=$RES/block/${CFG}_hetero/seed_$SEED/Uniform_Weights
    $PY "$CNN_DIR/mc_dropout_uq.py" --run-dir "$RUN" --mc-samples 100
    for K in pred_sigma sigma_epi sigma_ale; do
      $PY "$CNN_DIR/calibrate_mc_dropout.py" --mc-dir "$RUN/mc_dropout" --sigma-key "$K"
    done
  done
done

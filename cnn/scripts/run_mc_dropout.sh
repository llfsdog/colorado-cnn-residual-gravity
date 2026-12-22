#!/bin/bash
# MC Dropout (T = 100) on validation + test of B_dem and E_all (5 seeds) of one run tree, then
# temperature scaling fitted on validation. Run after run_ablation.sh for that split.
#   bash run_mc_dropout.sh random   (also maps the 576,000-node grid for B_dem, seed 42)
#   bash run_mc_dropout.sh block
source "$(dirname "$0")/_common.sh"
TREE=${1:?usage: run_mc_dropout.sh random|block}
for CFG in B_dem E_all; do
  for SEED in "${SEEDS[@]}"; do
    RUN=$RES/$TREE/$CFG/seed_$SEED/Uniform_Weights
    EXTRA=()
    [[ $TREE == random && $CFG == B_dem && $SEED == 42 ]] && EXTRA=(--grid)
    $PY "$CNN_DIR/mc_dropout_uq.py" --run-dir "$RUN" --mc-samples 100 ${EXTRA[@]+"${EXTRA[@]}"}
    $PY "$CNN_DIR/calibrate_mc_dropout.py" --mc-dir "$RUN/mc_dropout"
  done
done

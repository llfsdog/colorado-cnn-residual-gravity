#!/bin/bash
# Scan of the terrain-gradient regularizer weight on E_all (random split, 5 seeds):
# lambda = 0.1 1 3 10 30 100 1000 10000. beta is computed per seed from the unconstrained E_all
# model of the same seed (run run_ablation.sh random first), so every lambda of a seed shares one beta.
source "$(dirname "$0")/_common.sh"
TREE=${1:-random}
read -r -a LAMBDAS <<< "${LAMBDAS:-0.1 1 3 10 30 100 1000 10000}"
NORM=per_split; [[ $TREE == block ]] && NORM=train
for LAM in "${LAMBDAS[@]}"; do
  for SEED in "${SEEDS[@]}"; do
    $PY "$CNN_DIR/run_experiment.py" --config E_all --seeds "$SEED" --split "$TREE" --norm-stats "$NORM" \
        --split-file "$REPO_DIR/splits/$TREE/seed_{seed}.npz" --out "$RES/$TREE" \
        --phys-lambda "$LAM" --beta-mode ckpt \
        --beta-ckpt "$RES/$TREE/E_all/seed_{seed}/Uniform_Weights/best_model.pth" --skip-if-done
  done
done

#!/bin/bash
# Quick end-to-end check on CPU (300 points per split, 1 epoch; the numbers are meaningless).
# Output: $CRG_RESULTS/cnn_smoke
source "$(dirname "$0")/_common.sh"
OUT=${CRG_RESULTS:-$REPO_DIR/results}/cnn_smoke
SMOKE=(--subset 300 --epochs 1 --patience 1 --seeds 42)
$PY "$CNN_DIR/run_experiment.py" --config B_dem --split random --norm-stats per_split --out "$OUT/random" "${SMOKE[@]}"
$PY "$CNN_DIR/run_experiment.py" --config E_all --split random --norm-stats per_split --out "$OUT/random" "${SMOKE[@]}"
$PY "$CNN_DIR/run_experiment.py" --config E_all --split block --norm-stats train --out "$OUT/block" "${SMOKE[@]}"
$PY "$CNN_DIR/run_experiment.py" --config B_dem --split block --norm-stats train --hetero --out "$OUT/block" "${SMOKE[@]}"
$PY "$CNN_DIR/run_experiment.py" --config E_all --split random --norm-stats per_split --out "$OUT/random" \
    --phys-lambda 3 --beta-mode ckpt --beta-ckpt "$OUT/random/E_all/seed_{seed}/Uniform_Weights/best_model.pth" "${SMOKE[@]}"
$PY "$CNN_DIR/run_experiment.py" --config E_all --split random --norm-stats per_split --out "$OUT/random_auto" \
    --phys-lambda 0.1 "${SMOKE[@]}"
for RUN in "$OUT/random/B_dem/seed_42/Uniform_Weights" "$OUT/block/B_dem_hetero/seed_42/Uniform_Weights"; do
  $PY "$CNN_DIR/mc_dropout_uq.py" --run-dir "$RUN" --mc-samples 5
  $PY "$CNN_DIR/calibrate_mc_dropout.py" --mc-dir "$RUN/mc_dropout"
done
$PY "$CNN_DIR/calibrate_mc_dropout.py" --mc-dir "$OUT/block/B_dem_hetero/seed_42/Uniform_Weights/mc_dropout" --sigma-key sigma_ale
$PY "$CNN_DIR/permutation_importance.py" --run-dir "$OUT/random/E_all/seed_42/Uniform_Weights" --n-perm 2
$PY "$CNN_DIR/diagnose_phys_scale.py" --seed 42 --split random --out "$OUT/phys_geometry.json"
$PY "$CNN_DIR/aggregate_results.py" --out "$OUT/random"
$PY "$CNN_DIR/collect_tables.py" --res "$OUT"
echo "smoke test finished: $OUT"

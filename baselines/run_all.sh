#!/bin/bash
# Reference methods (training mean, kNN, LSC) on the random and blocked splits, full-grid LSC,
# and the distance-resolved comparison with the CNN.
#   Inputs : $CRG_DATA/sample.csv, $CRG_DATA/ggm/eigen-6c4.gfc, splits/ (repository),
#            CNN result tree under $CRG_RESULTS/cnn (only for distance/02_combine.py)
#   Outputs: $CRG_RESULTS/baselines/ and $CRG_RESULTS/baselines/distance/
# Usage: bash baselines/run_all.sh            (N_JOBS=24 worker processes by default)
set -e
cd "$(dirname "$0")"
PY=${PY:-python}
J=${N_JOBS:-24}
OUT=${CRG_RESULTS:-$(cd .. && pwd)/results}/baselines
mkdir -p "$OUT/logs" "$OUT/distance/logs"
$PY 00_ggm_error_degvar.py                                                              > "$OUT/logs/00.log" 2>&1
$PY 01_covariance.py                                                                     > "$OUT/logs/01.log" 2>&1
$PY 02_knn.py                                                                            > "$OUT/logs/02.log" 2>&1
$PY 02_knn.py --train-only                                                               > "$OUT/logs/02_trainonly.log" 2>&1
$PY 03_lsc_holdout.py --models covfit,tr4,gm2,hirvonen --noises 0.9,0.3 --tag main --n-jobs $J  > "$OUT/logs/03_main.log" 2>&1
$PY 03_lsc_holdout.py --models covfit --noises nugget --tag nugget --n-jobs $J                  > "$OUT/logs/03_nugget.log" 2>&1
$PY 03_lsc_holdout.py --models covfit --noises 0.9,0.3 --train-only --tag trainonly --n-jobs $J > "$OUT/logs/03_trainonly.log" 2>&1
for K in 100 200 800; do
  $PY 03_lsc_holdout.py --models covfit --noises 0.9 --seeds 42 --k $K --tag k$K --save-pred 0 --n-jobs $J > "$OUT/logs/03_k$K.log" 2>&1
done
# timing: run on an otherwise idle machine
$PY 04_lsc_grid_timing.py --model covfit --noise 0.9 --k 400 --n-jobs $J                > "$OUT/logs/04_grid_j$J.log" 2>&1
$PY 04_lsc_grid_timing.py --model covfit --noise 0.9 --k 400 --n-jobs 1 --subset 5000   > "$OUT/logs/04_grid_j1_sub.log" 2>&1
$PY 05_report.py                                                                         > "$OUT/logs/05.log" 2>&1
# distance-resolved study (block sizes 0.1-1.0 deg without buffer, and the random split)
$PY distance/01_baselines_distance.py --n-jobs $J                                         > "$OUT/distance/logs/01_trainonly.log" 2>&1
$PY distance/01_baselines_distance.py --use-val --noises 0.9 --n-jobs $J                  > "$OUT/distance/logs/01_trval.log" 2>&1
$PY distance/02_combine.py                                                                > "$OUT/distance/logs/02_combine.log" 2>&1
$PY distance/02_combine.py --suffix _trval                                                > "$OUT/distance/logs/02_combine_trval.log" 2>&1
echo ALL_DONE

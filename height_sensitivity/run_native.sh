#!/usr/bin/env bash
# Optional conditional datum audit. Eight sequential chunks; no scheduler assumptions.
# Full native TGF integration can be expensive. See docs/REPRODUCING.md.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=${PY:-python}
MATLAB=${MATLAB:-matlab}
: "${CRG_HEIGHT_RESULTS:?Set a new absolute output directory}"
: "${RTM_CACHE_DIR:?Set the production DEM_MASS cache directory}"
: "${GRAFLAB_DIR:?Set the external GrafLab directory}"
: "${TGF_DIR:?Set the external TGF directory}"
: "${GL_GGM:?Set the EIGEN-6C4 coefficient path}"
export HEIGHT_DRIVER="$HERE/run_chunk.m"
"$PY" "$HERE/prepare.py"
for chunk in 0 1 2 3 4 5 6 7; do
    export SLURM_ARRAY_TASK_ID="$chunk"
    "$MATLAB" -batch "run(getenv('HEIGHT_DRIVER'))"
done
"$PY" "$HERE/analyze.py"
"$PY" "$HERE/plot_diagnostics.py"

#!/usr/bin/env bash
# GrafLab on the 576,000 grid nodes, 24 chunks (inputs written by 01_grid_nodes.py / 04_make_gsa_inputs.py).
#   STAGE=zeta : Height_anomaly_ell (22), d/o 2190, input lat lon H            (graflab/in/zeta_cNN.dat)
#   STAGE=gsa  : Gravity_sa (17),        d/o 2159, input lat lon h = H + zeta  (graflab/in/gsa_cNN.dat)
# Usage: STAGE=zeta GL_GGM=/path/eigen-6c4.gfc GRAFLAB_DIR=/path/to/GrafLab bash run_graflab.sh [chunk ...]
# Chunks are independent and can be run in parallel (e.g. one cluster array task per chunk).
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RESULTS="${CRG_RESULTS:-$HERE/../../results}"
GL="$RESULTS/grid_restore/graflab"
mkdir -p "$GL/out"
case "${STAGE:?set STAGE=zeta or STAGE=gsa}" in
  zeta) export GL_FUN=22 GL_NMAX=2190 ;;
  gsa)  export GL_FUN=17 GL_NMAX=2159 ;;
  *) echo "bad STAGE"; exit 1 ;;
esac
: "${GL_GGM:?set GL_GGM to the eigen-6c4.gfc file}" "${GRAFLAB_DIR:?set GRAFLAB_DIR to the folder with GrafLab.m}"
export GL_GGM
CHUNKS=("$@"); [ ${#CHUNKS[@]} -eq 0 ] && CHUNKS=($(seq 0 23))
for c in "${CHUNKS[@]}"; do
  C=$(printf "%02d" "$c")
  export GL_IN="$GL/in/${STAGE}_c${C}.dat" GL_OUT="$GL/out/${STAGE}_c${C}"
  matlab -batch "addpath('$GRAFLAB_DIR'); run('$HERE/run_graflab_chunk.m')"
done

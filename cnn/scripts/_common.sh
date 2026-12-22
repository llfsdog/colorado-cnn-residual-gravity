# Sourced by the run scripts. Set CRG_DATA (inputs) and CRG_RESULTS (outputs) beforehand;
# PY selects the Python interpreter (default: python).
set -euo pipefail
CNN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_DIR="$(dirname "$CNN_DIR")"
PY=${PY:-python}
export PYTHONDONTWRITEBYTECODE=1
RES=${CRG_RESULTS:-$REPO_DIR/results}/cnn
SEEDS=(42 123 456 789 2024)
ABLATION_CONFIGS=(A_pos_only B_dem C_dem_ref D_dem_ref_lc E_all F_drop_ref F_drop_dem F_drop_landcover F_drop_crsthk F_drop_sediment F_drop_moho)

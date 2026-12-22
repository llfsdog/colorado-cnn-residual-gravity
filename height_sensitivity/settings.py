"""Portable locations for the optional conditional height experiment."""
import os
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE.parent))
from common.paths import DATA, RESULTS, SPLITS
ROOT = Path(os.environ.get('CRG_HEIGHT_RESULTS', RESULTS / 'height_sensitivity'))
INPUTS = DATA / 'height_sensitivity'
REDUCTION = Path(os.environ.get('CRG_REDUCTION', DATA / 'reduction'))
GGM_DATA = DATA / 'ggm'
GRAFLAB = Path(os.environ.get('GRAFLAB_DIR', CODE.parent / 'external/GrafLab'))
TGF = Path(os.environ.get('TGF_DIR', CODE.parent / 'external/TGF'))
for directory in ['outputs','points','audit','cached_tgf']:
    (ROOT / directory).mkdir(parents=True, exist_ok=True)

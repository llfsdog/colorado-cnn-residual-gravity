"""Input and output locations.

Set CRG_DATA to the directory that holds the input data (see data/README.md) and CRG_RESULTS
to the directory that receives all outputs. Both default to folders inside the repository.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('CRG_DATA', REPO / 'data'))
RESULTS = Path(os.environ.get('CRG_RESULTS', REPO / 'results'))
SPLITS = REPO / 'splits'

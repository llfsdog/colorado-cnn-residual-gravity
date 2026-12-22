#!/usr/bin/env python3
"""Wait for a complete numerical result, then verify, summarize and plot."""
from pathlib import Path
import runpy
import time

# Warm imports while the RTM job completes on the shared filesystem.
import numpy
import pandas
import scipy.stats
import sklearn.model_selection

from settings import ROOT as root, DATA, SPLITS, CODE, INPUTS, REDUCTION, GGM_DATA, GRAFLAB, TGF
deadline = time.monotonic()+1800
print('Postprocessing dependencies ready; waiting for complete RTM output.',flush=True)
while True:
    cached = (root/'outputs/cached_rtm/SUCCESS').exists()
    native = all((root/f'outputs/chunk_{i}/SUCCESS').exists() for i in range(8))
    if cached or native:
        break
    if time.monotonic()>deadline:
        raise TimeoutError('RTM not complete; source results preserved, no partial summary produced.')
    time.sleep(5)
runpy.run_path(str(CODE/'analyze.py'),run_name='__main__')
(root/'audit/ANALYSIS_SUCCESS').write_text('All paired numerical checks passed.\n')
runpy.run_path(str(CODE/'plot_diagnostics.py'),run_name='__main__')
(root/'audit/POSTPROCESS_SUCCESS').write_text('Analysis and diagnostic figure complete.\n')
print('POSTPROCESSING COMPLETE',flush=True)

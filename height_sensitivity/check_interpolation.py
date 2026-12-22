#!/usr/bin/env python3
"""Check interpolation dependence without changing the primary scenarios."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import map_coordinates

from settings import ROOT as root, DATA, SPLITS, CODE, INPUTS, REDUCTION, GGM_DATA, GRAFLAB, TGF
d = pd.read_csv(root / 'outputs/heights_all_stations.csv')
with rasterio.open(INPUTS / 'us_nga_egm96_15.tif') as f:
    col, row = (~f.transform) * (d.longitude.values, d.latitude.values)
    a = f.read(1).astype(float)
    linear = map_coordinates(a, [row-.5, col-.5], order=1, prefilter=False)
    cubic = map_coordinates(a, [row-.5, col-.5], order=3, prefilter=True)
    delta = cubic-linear
result = {'EGM96': dict(
    purpose='diagnostic only: cubic B-spline minus bilinear interpolation on the same grid; not an uncertainty bound',
    mean_m=float(delta.mean()), sd_m=float(delta.std(ddof=1)),
    rms_m=float(np.sqrt(np.mean(delta**2))), max_abs_m=float(np.abs(delta).max()),
    p95_abs_m=float(np.quantile(np.abs(delta), .95)))}
(root / 'audit/interpolation_sensitivity.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))

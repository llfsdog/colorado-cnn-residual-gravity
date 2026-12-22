#!/usr/bin/env python3
"""Completed EGM96-only diagnostic; NAVD88 RTM is analyzed separately."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

from settings import ROOT as root, DATA, SPLITS, CODE, INPUTS, REDUCTION, GGM_DATA, GRAFLAB, TGF

sys.path.insert(0, str(CODE.parent / 'common'))
from spatial_split import remove_outliers_iteratively

baseline = pd.read_csv(DATA / 'sample.csv')
clean = remove_outliers_iteratively(baseline)
heights = pd.read_csv(root / 'outputs/heights_all_stations.csv').set_index('row_index')
parts = []
for chunk in range(8):
    idx = np.loadtxt(root / f'points/rows_{chunk}.txt', dtype=int)
    g = np.loadtxt(root / f'outputs/chunk_{chunk}/ggm_all.txt')
    n = len(idx)
    assert g.shape == (3*n, 4)
    assert np.max(np.abs(g[:n,3]-baseline.g_2159.values[idx])) < 1e-4
    parts.append(pd.DataFrame({'row_index':idx, 'delta_residual':g[:n,3]-g[n:2*n,3]}))
d = pd.concat(parts).set_index('row_index').sort_index()
d = d.join(heights[['H_original','roughness','longitude','latitude']])
d['original_residual'] = baseline.res_g.loc[d.index]
d['scenario_residual'] = d.original_residual+d.delta_residual
d['retained_original_cleaning'] = d.index.isin(clean.index)
result = {}
for label, table in [('all_2000',d),('original_cleaning',d.loc[d.retained_original_cleaning])]:
    result[label] = dict(n=len(table),
        residual_sd_before=float(table.original_residual.std()),
        residual_sd_after=float(table.scenario_residual.std()),
        corr_residual_height_before=float(table.original_residual.corr(table.H_original)),
        corr_residual_height_after=float(table.scenario_residual.corr(table.H_original)),
        corr_shift_height=float(table.delta_residual.corr(table.H_original)),
        corr_shift_roughness=float(table.delta_residual.corr(table.roughness)),
        corr_shift_original_residual=float(table.delta_residual.corr(table.original_residual)))
d.to_csv(root / 'outputs/egm96_only_diagnostic.csv')
(root / 'outputs/egm96_only_diagnostic.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))

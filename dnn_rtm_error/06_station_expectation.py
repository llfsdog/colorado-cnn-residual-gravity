#!/usr/bin/env python
"""Step 6: expected DNN-RTM error level at the 57,187 NGS gravity stations (after 3-sigma rejection),
obtained by re-weighting the test-set error by the stations' terrain-roughness distribution.
(The DNN-RTM error itself is NOT evaluated at the stations; this is an expectation only.)
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import DATA, RESULTS
import json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = str(RESULTS / 'dnn_rtm_error')
# Archived expectation used the pre-correction labels (not the final training labels).

df = pd.read_csv(DATA / 'reduction/sample_legacy_ellRTM.csv')
d = df.copy()
while True:  # identical to Project7/experiments_ivb/data_loading.remove_outliers_iteratively
    z = (d.res_g - d.res_g.mean()) / d.res_g.std()
    if (np.abs(z) > 3).sum() == 0:
        break
    d = d[np.abs(z) <= 3]
rough = np.load(os.path.join(RES, 'roughness_30s_full.npy')).astype(float)  # north-corrected, row 0 = 33N
i = np.floor((d.latitude.values - 33) * 120).astype(int); j = np.floor((d.longitude.values + 112) * 120).astype(int)
r_st = rough[i, j]

out = {'n_stations': int(len(d)), 'res_g_mean': float(d.res_g.mean()), 'res_g_std': float(d.res_g.std()),
       'station_roughness_median_m': float(np.median(r_st))}
for tag in ['test20k', 'unsampled100k']:
    t = pd.read_csv(os.path.join(RES, f'error_table_{tag}.csv'))
    edges = np.r_[-np.inf, np.percentile(t.rough, np.arange(10, 100, 10)), np.inf]
    bt = np.digitize(t.rough, edges) - 1; bs = np.digitize(r_st, edges) - 1
    ms = np.array([np.mean(t.e.values[bt == b] ** 2) for b in range(10)])
    mean_b = np.array([np.mean(t.e.values[bt == b]) for b in range(10)])
    w = np.bincount(bs, minlength=10) / len(bs)
    out[tag] = {'station_fraction_per_test_roughness_decile': w.round(4).tolist(),
                'expected_rmse_at_stations': float(np.sqrt(np.sum(w * ms))),
                'expected_mean_e_at_stations': float(np.sum(w * mean_b)),
                'rmse_on_set': float(np.sqrt(np.mean(t.e ** 2)))}
out['median_roughness_test20k_m'] = float(np.median(pd.read_csv(os.path.join(RES, 'error_table_test20k.csv')).rough))
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(RES, 'station_expectation.json'), 'w'), indent=1)

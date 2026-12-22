#!/usr/bin/env python3
"""Step 3 - LSC residual from the random-split training data (seed 42) on the canonical exact-30" nodes.

Same settings as baselines/04_lsc_grid_timing.py:
  data   = train+val of the random split, seed 42 (45,691 points of the label table after iterative
           3 sigma), mean removed/restored
  cov    = baselines cov/cov_random_42.json, model 'covfit', sigma_n = 0.9 mGal, k = 400 neighbours
Nodes: lat = 35 + i/120, lon = -110 + j/120 (exact 30", = CNN grid).
Also predicts at all 57,114 stations (for the restore check in 05_restore.py; train+val points are in-sample).
This grid is the held-out check of the restore; the final product is 03b_lsc_alldata.py.
"""
import os
import json
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'baselines'))
import numpy as np

from lsc_lib import load_clean_sample, get_split, make_table, lsc_predict  # noqa: E402
from inputs import GRID, SAMPLE, COVARIANCE  # noqa: E402

NJ = int(os.environ.get('NJOBS', '24'))

g = np.load(os.path.join(GRID, 'grid_nodes.npz'))
LON, LAT = np.meshgrid(g['lon'], g['lat'])
d = load_clean_sample(SAMPLE)
tr, te = get_split(d, 42, 'random', use_val=True)
y = d.res_g.values[tr]
mu = float(y.mean())
cov = json.load(open(os.path.join(COVARIANCE, 'cov_random_42.json')))
tab = make_table('covfit', cov['models']['covfit']['params'])
t0 = time.time()
s, sig, _ = lsc_predict(LON.ravel(), LAT.ravel(), d.longitude.values[tr], d.latitude.values[tr], y - mu, tab,
                        noise_sd=0.9, k=400, n_jobs=NJ)
t1 = time.time()
ss, ssig, _ = lsc_predict(d.longitude.values, d.latitude.values, d.longitude.values[tr], d.latitude.values[tr],
                          y - mu, tab, noise_sd=0.9, k=400, n_jobs=NJ)
in_trval = np.zeros(len(d), bool)
in_trval[tr] = True
np.savez_compressed(os.path.join(GRID, 'lsc_nodes.npz'), lat=g['lat'], lon=g['lon'],
                    res_pred=(s + mu).reshape(LAT.shape).astype(np.float32),
                    sigma_lsc=sig.reshape(LAT.shape).astype(np.float32), mu=mu)
np.savez_compressed(os.path.join(GRID, 'lsc_stations.npz'), sample_index=d.index.values,
                    longitude=d.longitude.values, latitude=d.latitude.values, res_obs=d.res_g.values,
                    res_pred=ss + mu, sigma_lsc=ssig, in_trval=in_trval)
print(json.dumps(dict(n_data=int(len(tr)), n_stations=int(len(d)), mu=mu, t_grid_s=t1 - t0,
                      t_sta_s=time.time() - t1, res_min=float(s.min() + mu), res_max=float(s.max() + mu)), indent=1))

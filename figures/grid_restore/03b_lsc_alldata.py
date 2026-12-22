#!/usr/bin/env python3
"""Step 3b - final-product LSC grid from all 57,114 cleaned stations (variant of
baselines/04_lsc_grid_timing.py + the covfit part of baselines/01_covariance.py).

  data       = all stations of the label table after iterative 3 sigma, mean removed / restored
  covariance = empirical covariance of all data (0.25-km fine bins -> 0.5-km bins), refitted with the same
               'covfit' model (alpha * EIGEN-6C4 error degree variances n<=2159 + TR model 4 n>=2160, NNLS for
               alpha/A, bounded 1-D search for the Bjerhammar depth, fit range = empirical first zero clipped to 30-100 km)
  LSC        = sigma_n = 0.9 mGal, k = 400 nearest neighbours, moving window, 24 workers
  nodes      = canonical exact-30" nodes (grid_nodes.npz)
Outputs (inputs.GRID): cov_alldata.json/.npz, lsc_nodes_alldata.npz, lsc_stations_alldata.npz (in-sample).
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
from scipy.optimize import minimize_scalar, nnls

from lsc_lib import (load_clean_sample, xyz_km, empirical_cov, rebin, cov_landmarks, LegendreBank,  # noqa: E402
                     legendre_sum, tr_degree_variances, make_table, lsc_predict, R_EARTH)
from inputs import GRID, SAMPLE, EIGEN6C4_ERROR  # noqa: E402

EPS_FILE = str(EIGEN6C4_ERROR)
NJ = int(os.environ.get('NJOBS', '24'))
eps = np.load(EPS_FILE)

d = load_clean_sample(SAMPLE)
assert len(d) == 57114, len(d)
y = d.res_g.values
mu = float(y.mean())
t0 = time.time()
X = xyz_km(d.longitude.values, d.latitude.values)
ec = empirical_cov(X, y - mu, dmax_km=600.0, h_km=0.25)
dd, cc, nn = rebin(ec, 0.5, 600.0)
xi_e, z_e = cov_landmarks(dd, cc, ec['C0'])
fmax = float(np.clip(z_e, 30, 100))
m = dd <= fmax
df, cf = dd[m], cc[m]
bank = LegendreBank(df, nmax=400000)
E = legendre_sum(df / R_EARTH, eps['eps'], int(eps['n'][0]))


def fit(D):
    T, trunc = bank.tr_cov(1.0, D)
    coef, rn = nnls(np.c_[E, T], cf)
    return rn ** 2, coef, trunc


grid = np.geomspace(0.2, 40, 41)
sse = [fit(D)[0] for D in grid]
k = int(np.argmin(sse))
D = minimize_scalar(lambda D: fit(D)[0], bounds=(grid[max(0, k - 1)], grid[min(len(grid) - 1, k + 1)]),
                    method='bounded', options={'xatol': 1e-3}).x
sse, coef, trunc = fit(D)
p = {'A': float(coef[1]), 'depth_km': float(D), 'R_B_km': R_EARTH - float(D), 'B': 24.0, 'nmin': 2160,
     'series_truncated': bool(trunc), 'alpha': float(coef[0]), 'eps_file': EPS_FILE}
dgrid = np.arange(3001) * 0.05
curve = make_table('covfit', p, dmax_km=150.0, step_km=0.05)['c']
xi_m, z_m = cov_landmarks(dgrid[1:], curve[1:], curve[0])
cov = {'n_data': int(len(y)), 'mean_removed': mu,
       'empirical': {'C0': ec['C0'], 'C_first_bin': float(cc[0]), 'xi_km': xi_e, 'first_zero_km': z_e, 'bin_km': 0.5},
       'fit_range_km': fmax,
       'models': {'covfit': {'params': p, 'C0_model': float(curve[0]), 'xi_km': xi_m, 'first_zero_km': z_m,
                             'sse': float(sse), 'rms_misfit': float(np.sqrt(sse / len(df))),
                             'implied_nugget_var': ec['C0'] - float(curve[0])}}}
json.dump(cov, open(os.path.join(GRID, 'cov_alldata.json'), 'w'), indent=1)
np.savez(os.path.join(GRID, 'cov_alldata.npz'), d_emp=dd, c_emp=cc, n_emp=nn, C0=ec['C0'], dgrid=dgrid,
         model_covfit=curve)
print(f'cov: n={len(y)} mu={mu:.3f} C0emp={ec["C0"]:.3f} xi_emp={xi_e:.2f} zero={z_e:.1f} | covfit C0={curve[0]:.2f} '
      f'xi={xi_m:.2f} rms={np.sqrt(sse / len(df)):.3f} alpha={p["alpha"]:.3f} A={p["A"]:.2f} depth={D:.3f} km '
      f'| {time.time() - t0:.0f}s', flush=True)

tab = make_table('covfit', p)
g = np.load(os.path.join(GRID, 'grid_nodes.npz'))
LON, LAT = np.meshgrid(g['lon'], g['lat'])
t1 = time.time()
s, sig, _ = lsc_predict(LON.ravel(), LAT.ravel(), d.longitude.values, d.latitude.values, y - mu, tab,
                        noise_sd=0.9, k=400, n_jobs=NJ)
t2 = time.time()
ss, ssig, _ = lsc_predict(d.longitude.values, d.latitude.values, d.longitude.values, d.latitude.values, y - mu, tab,
                          noise_sd=0.9, k=400, n_jobs=NJ)
np.savez_compressed(os.path.join(GRID, 'lsc_nodes_alldata.npz'), lat=g['lat'], lon=g['lon'],
                    res_pred=(s + mu).reshape(LAT.shape).astype(np.float32),
                    sigma_lsc=sig.reshape(LAT.shape).astype(np.float32), mu=mu)
np.savez_compressed(os.path.join(GRID, 'lsc_stations_alldata.npz'), longitude=d.longitude.values,
                    latitude=d.latitude.values, res_obs=y, res_pred=ss + mu, sigma_lsc=ssig)
e = ss + mu - y
print(json.dumps(dict(t_grid_s=t2 - t1, t_sta_s=time.time() - t2, res_min=float(s.min() + mu), res_max=float(s.max() + mu),
                      sigma_mean=float(sig.mean()), insample_rms=float(np.sqrt(np.mean(e ** 2))),
                      insample_bias=float(e.mean())), indent=1))

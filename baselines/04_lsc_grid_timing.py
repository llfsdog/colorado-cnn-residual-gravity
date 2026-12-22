"""Step 4 - full-grid moving-window LSC prediction and its wall-clock time.

Grid: the 600 x 960 node grid of the restore step (lat 35..40, lon -110..-102,
endpoints inclusive, np.linspace; --grid-npz may supply 'lons'/'lats' instead).  Data: all non-test points of the random split
(seed) i.e. train+val, mean removed and restored.  Covariance model/params from
out/cov/cov_random_<seed>.json.  Timing = neighbour search + covariance assembly +
Cholesky solves + sigma for all nodes (table construction reported separately).

Usage: python 04_lsc_grid_timing.py --sample sample.csv --out DIR [--model covfit --noise 0.9 --k 400 --n-jobs 24]
       [--subset N]  -> time only N randomly chosen nodes and extrapolate
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common.paths import DATA, RESULTS  # noqa: E402
import json, time
import numpy as np
from lsc_lib import load_clean_sample, get_split, make_table, lsc_predict, dump_json

ap = argparse.ArgumentParser()
ap.add_argument('--sample', default=str(DATA / 'sample.csv'))
ap.add_argument('--out', default=str(RESULTS / 'baselines'))
ap.add_argument('--grid-npz', default=None)
ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--model', default='covfit')
ap.add_argument('--noise', type=float, default=0.9)
ap.add_argument('--k', type=int, default=400)
ap.add_argument('--n-jobs', type=int, default=24)
ap.add_argument('--subset', type=int, default=0)
a = ap.parse_args()
od = os.path.join(a.out, 'grid')
os.makedirs(od, exist_ok=True)

if a.grid_npz and os.path.exists(a.grid_npz):
    g = np.load(a.grid_npz)
    glon, glat = g['lons'], g['lats']
else:
    glon, glat = np.linspace(-110, -102, 960), np.linspace(35, 40, 600)
LON, LAT = np.meshgrid(glon, glat)
qlon, qlat = LON.ravel(), LAT.ravel()
n_all = len(qlon)
sel = np.arange(n_all)
if a.subset:
    sel = np.sort(np.random.default_rng(0).choice(n_all, a.subset, replace=False))

d = load_clean_sample(a.sample)
tr, te = get_split(d, a.seed, 'random', use_val=True)
y = d.res_g.values[tr]
mu = float(y.mean())
cov = json.load(open(os.path.join(a.out, 'cov', f'cov_random_{a.seed}.json')))
t0 = time.time()
tab = make_table(a.model, cov['models'][a.model]['params'])
t_tab = time.time() - t0
t1 = time.time()
s, sig, rad = lsc_predict(qlon[sel], qlat[sel], d.longitude.values[tr], d.latitude.values[tr], y - mu, tab,
                          noise_sd=a.noise, k=a.k, n_jobs=a.n_jobs)
t_pred = time.time() - t1
info = {'n_nodes_total': int(n_all), 'n_nodes_timed': int(len(sel)), 'grid_shape': [len(glat), len(glon)],
        'lon_range': [float(glon.min()), float(glon.max())], 'lat_range': [float(glat.min()), float(glat.max())],
        'n_data': int(len(tr)), 'model': a.model, 'noise': a.noise, 'k': a.k, 'n_jobs': a.n_jobs,
        'cpu_count': os.cpu_count(), 't_table_s': t_tab, 't_predict_s': t_pred,
        't_predict_extrapolated_full_grid_s': t_pred * n_all / len(sel),
        'ms_per_node_wall': 1e3 * t_pred / len(sel)}
try:
    info['cpu_model'] = [l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')][0]
except Exception:
    pass
tag = f'{a.model}_{a.noise}_k{a.k}_j{a.n_jobs}' + (f'_sub{a.subset}' if a.subset else '')
dump_json(info, os.path.join(od, f'timing_{tag}.json'))
if not a.subset:
    np.savez_compressed(os.path.join(od, f'lsc_grid_{tag}.npz'), lons=glon, lats=glat,
                        res_pred=(s + mu).reshape(LAT.shape).astype(np.float32),
                        sigma_lsc=sig.reshape(LAT.shape).astype(np.float32))
print(json.dumps(info, indent=1))

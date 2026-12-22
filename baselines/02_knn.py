"""Step 2 - kNN and trivial baselines on identical splits.

Distance-weighted kNN (k = 5, 20) on 3-D Cartesian km coordinates on the sphere
R = 6371 km (chord distance; equals great-circle distance to <1e-5 relative at
these ranges), plus the 'training-mean' predictor.  Trained on train+val (default)
or train only (--train-only).  Output: <out>/knn/knn_per_seed[_trainonly].csv

Usage: python 02_knn.py --sample sample.csv --out DIR
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common.paths import DATA, RESULTS  # noqa: E402
import numpy as np, pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from lsc_lib import load_clean_sample, get_split, xyz_km, metrics, SEEDS, SCHEMES

ap = argparse.ArgumentParser()
ap.add_argument('--sample', default=str(DATA / 'sample.csv'))
ap.add_argument('--out', default=str(RESULTS / 'baselines'))
ap.add_argument('--ks', default='5,20')
ap.add_argument('--train-only', action='store_true')
a = ap.parse_args()
od = os.path.join(a.out, 'knn')
os.makedirs(od, exist_ok=True)
d = load_clean_sample(a.sample)
X = xyz_km(d.longitude.values, d.latitude.values)
y = d.res_g.values
rows = []
for scheme in SCHEMES:
    for seed in SEEDS:
        tr, te = get_split(d, seed, scheme, use_val=not a.train_only)
        r = metrics(y[te], np.full(len(te), y[tr].mean()))
        rows.append(dict(method='train-mean', scheme=scheme, seed=seed, n_train=len(tr), **r))
        for k in map(int, a.ks.split(',')):
            m = KNeighborsRegressor(n_neighbors=k, weights='distance', n_jobs=24).fit(X[tr], y[tr])
            r = metrics(y[te], m.predict(X[te]))
            rows.append(dict(method=f'kNN-{k} (IDW)', scheme=scheme, seed=seed, n_train=len(tr), **r))
            print(scheme, seed, k, f"RMSE={r['rmse']:.3f} R2={r['r2']:.3f}", flush=True)
df = pd.DataFrame(rows)
tag = '_trainonly' if a.train_only else ''
df.to_csv(os.path.join(od, f'knn_per_seed{tag}.csv'), index=False)
agg = df.groupby(['method', 'scheme']).agg(rmse_mean=('rmse', 'mean'), rmse_std=('rmse', 'std'),
                                          r2_mean=('r2', 'mean'), r2_std=('r2', 'std'),
                                          n_test=('n', 'mean')).reset_index()
agg.to_csv(os.path.join(od, f'knn_summary{tag}.csv'), index=False)
print(agg.to_string(index=False))

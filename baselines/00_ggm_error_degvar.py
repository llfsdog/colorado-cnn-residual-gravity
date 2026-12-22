"""EIGEN-6C4 gravity-anomaly error degree variances eps_n (n=2..2159), input for the
COVFIT-style covariance model (scaled GGM commission error + Tscherning-Rapp model 4).

eps_n = (GM/r^2)^2 (n-1)^2 (a/r)^(2n+4) sum_m (sigC^2 + sigS^2)   [mGal^2]
r = geocentric radius of GRS80 at the mean data latitude + mean data height.
Usage: python 00_ggm_error_degvar.py --gfc FILE --sample sample.csv --out DIR
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common.paths import DATA, RESULTS  # noqa: E402
import numpy as np, pandas as pd
from lsc_lib import load_clean_sample  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--gfc', default=str(DATA / 'ggm' / 'eigen-6c4.gfc'))
ap.add_argument('--sample', default=str(DATA / 'sample.csv'))
ap.add_argument('--out', default=str(RESULTS / 'baselines'))
ap.add_argument('--nmax', type=int, default=2159)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

GM, A = 0.3986004415e15, 0.6378136460e7
with open(a.gfc, encoding='latin-1') as f:
    for i, line in enumerate(f):
        if line.startswith('end_of_head'):
            skip = i + 1
            break
g = pd.read_csv(a.gfc, skiprows=skip, sep=r'\s+', header=None, encoding='latin-1',
                names=['key', 'n', 'm', 'C', 'S', 'sC', 'sS'])
for c in ['sC', 'sS']:   # degrees > 370 use Fortran 'D' exponents
    g[c] = g[c].astype(str).str.replace('D', 'E').astype(float)
g = g[(g.n >= 2) & (g.n <= a.nmax)]
s2 = (g.sC ** 2 + g.sS ** 2).groupby(g.n).sum()
n = s2.index.values.astype(float)

d = load_clean_sample(a.sample)
lat = np.radians(d.latitude.mean())
ae, be = 6378137.0, 6356752.314140
rg = np.sqrt(((ae**2*np.cos(lat))**2 + (be**2*np.sin(lat))**2) / ((ae*np.cos(lat))**2 + (be*np.sin(lat))**2))
r = rg + d.height.mean()
eps = (GM / r**2)**2 * (n - 1)**2 * (A / r)**(2*n + 4) * s2.values * 1e10   # (m/s^2)^2 -> mGal^2
np.savez(os.path.join(a.out, 'eigen6c4_err_degvar.npz'), n=n, eps=eps, r_m=r)
print(f'r = {r:.1f} m; total commission error variance (n=2..{a.nmax}) = {eps.sum():.3f} mGal^2 '
      f'(n<=370: {eps[n<=370].sum():.3f}, n>370: {eps[n>370].sum():.3f})')

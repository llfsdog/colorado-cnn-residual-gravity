"""Distance study, step 1: LSC / kNN / train-mean predictions on the distance splits.

Splits (identical to the CNN 'dist_b<B>' and 'random' runs; read from splits/):
  block: splits/dist_b<B>/seed_<s>.npz  (blocks of B degrees, no buffer), B in --blocks
  random: splits/random/seed_<s>.npz  (stratified random 72/8/20 split)
Training set: TRAIN ONLY by default (= the CNN's fitting set; val is used by the CNN only for
early stopping), or train+val with --use-val.
LSC: COVFIT-like covariance (alpha * EIGEN-6C4 error degree variances + Tscherning-Rapp model 4,
n >= 2160) fitted per split to the empirical covariance of the mean-reduced training residuals
(same procedure as ../01_covariance.py), moving-window k=400, sigma_n = 0.9 and 0.3 mGal.
Output: <out>/preds/<split>_s<seed><suffix>.npz with test_idx, y, d_train_km and one array per method.

Usage: python 01_baselines_distance.py --sample sample.csv --out DIR [--use-val] [--blocks 0.1,0.25,0.5,1.0]
       [--seeds 42,123,456] [--eps-file <results>/baselines/eigen6c4_err_degvar.npz]
"""
import argparse, os, sys, json, time
import numpy as np
from scipy.optimize import minimize_scalar, nnls
from scipy.spatial import cKDTree
from sklearn.neighbors import KNeighborsRegressor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common.paths import DATA, RESULTS  # noqa: E402
from lsc_lib import (load_clean_sample, load_split, xyz_km, chord_to_arc_km, empirical_cov, rebin,
                     cov_landmarks, LegendreBank, legendre_sum, make_table, lsc_predict, R_EARTH, dump_json)

ap = argparse.ArgumentParser()
ap.add_argument('--sample', default=str(DATA / 'sample.csv'))
ap.add_argument('--out', default=str(RESULTS / 'baselines' / 'distance'))
ap.add_argument('--blocks', default='0.1,0.25,0.5,1.0')
ap.add_argument('--seeds', default='42,123,456,789,2024')
ap.add_argument('--with-random', type=int, default=1)
ap.add_argument('--use-val', action='store_true')
ap.add_argument('--noises', default='0.9,0.3')
ap.add_argument('--k', type=int, default=400)
ap.add_argument('--eps-file', default=str(RESULTS / 'baselines' / 'eigen6c4_err_degvar.npz'),
                help='EIGEN-6C4 error degree variances from ../00_ggm_error_degvar.py (label independent)')
ap.add_argument('--n-jobs', type=int, default=24)
a = ap.parse_args()
suffix = '_trval' if a.use_val else ''
os.makedirs(os.path.join(a.out, 'preds'), exist_ok=True)
os.makedirs(os.path.join(a.out, 'cov'), exist_ok=True)
eps = np.load(a.eps_file)
d = load_clean_sample(a.sample)
lon, lat, y = d.longitude.values, d.latitude.values, d.res_g.values
X = xyz_km(lon, lat)
print(f'sample {a.sample}: N={len(d)}; training set = {"train+val" if a.use_val else "train only"}', flush=True)


def fit_covfit(Xtr, yc):
    """COVFIT-like fit, identical procedure to ../01_covariance.py (model 'covfit')."""
    ec = empirical_cov(Xtr, yc, dmax_km=600.0, h_km=0.25)
    dd, cc, _ = rebin(ec, 0.5, 600.0)
    xi_e, z_e = cov_landmarks(dd, cc, ec['C0'])
    fmax = float(np.clip(z_e, 30, 100)) if np.isfinite(z_e) else 100.0
    m = dd <= fmax
    df, cf = dd[m], cc[m]
    bank = LegendreBank(df, nmax=400000)
    E = legendre_sum(df / R_EARTH, eps['eps'], int(eps['n'][0]))

    def sse(D):
        T, _ = bank.tr_cov(1.0, D)
        coef, rn = nnls(np.c_[E, T], cf)
        return rn ** 2, coef
    grid = np.geomspace(0.2, 40, 41)
    s = [sse(D)[0] for D in grid]
    k = int(np.argmin(s))
    D = minimize_scalar(lambda D: sse(D)[0], bounds=(grid[max(0, k - 1)], grid[min(40, k + 1)]),
                        method='bounded', options={'xatol': 1e-3}).x
    r, coef = sse(D)
    p = {'A': float(coef[1]), 'depth_km': float(D), 'alpha': float(coef[0]), 'eps_file': os.path.abspath(a.eps_file)}
    return p, {'C0_emp': ec['C0'], 'xi_emp_km': xi_e, 'first_zero_emp_km': z_e, 'fit_range_km': fmax,
               'rms_misfit': float(np.sqrt(r / len(df)))}


splits = [('block', float(B)) for B in a.blocks.split(',')] + ([('random', None)] if a.with_random else [])
for scheme, B in splits:
    for seed in map(int, a.seeds.split(',')):
        t0 = time.time()
        if scheme == 'block':
            sp = load_split(f'dist_b{B}', seed)   # directory names: dist_b0.1, ..., dist_b1.0
            name = f'b{B:g}'
        else:
            sp = load_split('random', seed)
            name = 'random'
        tr = np.r_[sp['train'], sp['val']] if a.use_val else sp['train']
        te = sp['test']
        dtr = chord_to_arc_km(cKDTree(X[tr]).query(X[te], workers=a.n_jobs)[0])
        mu = float(y[tr].mean())
        out = {'test_idx': te, 'train_idx': tr, 'y': y[te], 'd_train_km': dtr, 'train_mean': np.full(len(te), mu)}
        for k in (5, 20):
            out[f'knn{k}'] = KNeighborsRegressor(n_neighbors=k, weights='distance', n_jobs=a.n_jobs).fit(X[tr], y[tr]).predict(X[te])
        p, info = fit_covfit(X[tr], y[tr] - mu)
        tab = make_table('covfit', p)
        for ns in map(float, a.noises.split(',')):
            s, sig, rad = lsc_predict(lon[te], lat[te], lon[tr], lat[tr], y[tr] - mu, tab, noise_sd=ns, k=a.k, n_jobs=a.n_jobs)
            out[f'lsc_{ns:g}'] = s + mu
            out[f'lsc_{ns:g}_sigma'] = sig
        np.savez_compressed(os.path.join(a.out, 'preds', f'{name}_s{seed}{suffix}.npz'), **out)
        dump_json({'split': name, 'seed': seed, 'n_train': int(len(tr)), 'n_test': int(len(te)), 'mean': mu,
                   'params': p, **info}, os.path.join(a.out, 'cov', f'{name}_s{seed}{suffix}.json'))
        rm = lambda q: float(np.sqrt(np.mean((q - y[te]) ** 2)))
        print(f'[{name} s{seed}{suffix}] ntr={len(tr)} nte={len(te)} d50={np.median(dtr):.1f}km xi={info["xi_emp_km"]:.2f} '
              f'| mean {rm(out["train_mean"]):.3f} knn5 {rm(out["knn5"]):.3f} knn20 {rm(out["knn20"]):.3f} '
              + ' '.join(f'lsc{ns} {rm(out["lsc_" + ns]):.3f}' for ns in [f'{float(n):g}' for n in a.noises.split(',')])
              + f' | {time.time() - t0:.0f}s', flush=True)

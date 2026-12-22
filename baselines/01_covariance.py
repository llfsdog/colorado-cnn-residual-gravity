"""Step 1 - empirical covariance + analytical covariance fits.

For every scheme x seed the training residuals (train+val unless --train-only) are
reduced by their mean, the isotropic empirical covariance C(psi) is pair-binned
(EMPCOV-like), and four analytical models are fitted:
  tr4      Tscherning-Rapp (1974) model 4, degrees n >= 2160 only (strict reading).
  covfit   GRAVSOFT-COVFIT-like: alpha * EIGEN-6C4 error degree variances (n=2..2159)
           + TR model 4 (n >= 2160); free alpha, A, Bjerhammar depth.
  gm2      2nd-order Gauss-Markov  C0 (1 + d/a) exp(-d/a)
  hirvonen C0 / (1 + (d/d0)^2)
Fits use the 0.5-km bins with 0 < d <= fit range (default: empirical first zero),
unweighted least squares.  Output: <out>/cov/cov_<scheme>_<seed>.json/.npz

Usage: python 01_covariance.py --sample sample.csv --out DIR [--schemes random,block] [--seeds ...]
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common.paths import DATA, RESULTS  # noqa: E402
import time
import numpy as np
from scipy.optimize import minimize_scalar, curve_fit, nnls
from lsc_lib import (load_clean_sample, get_split, xyz_km, empirical_cov, rebin, cov_landmarks,
                     LegendreBank, legendre_sum, tr_degree_variances, gm2_cov, hirvonen_cov,
                     make_table, R_EARTH, SEEDS, dump_json)

ap = argparse.ArgumentParser()
ap.add_argument('--sample', default=str(DATA / 'sample.csv'))
ap.add_argument('--out', default=str(RESULTS / 'baselines'))
ap.add_argument('--schemes', default='random,block')
ap.add_argument('--seeds', default=','.join(map(str, SEEDS)))
ap.add_argument('--train-only', action='store_true')
ap.add_argument('--fit-max-km', type=float, default=0.0, help='0 = empirical first zero (clipped to 30-100 km)')
ap.add_argument('--bin-km', type=float, default=0.5)
ap.add_argument('--eps-file', default=None, help='default <out>/eigen6c4_err_degvar.npz')
a = ap.parse_args()
eps_file = a.eps_file or os.path.join(a.out, 'eigen6c4_err_degvar.npz')
eps = np.load(eps_file)
od = os.path.join(a.out, 'cov')
os.makedirs(od, exist_ok=True)
d = load_clean_sample(a.sample)
print(f'sample: {a.sample}  N={len(d)}', flush=True)

NBANK = 400000


def model_landmarks(dist, c):
    return cov_landmarks(dist[1:], c[1:], c[0])


for scheme in a.schemes.split(','):
    for seed in map(int, a.seeds.split(',')):
        t0 = time.time()
        tr, te = get_split(d, seed, scheme, use_val=not a.train_only)
        y = d.res_g.values[tr]
        mu = float(y.mean())
        X = xyz_km(d.longitude.values[tr], d.latitude.values[tr])
        ec = empirical_cov(X, y - mu, dmax_km=600.0, h_km=0.25)
        dd, cc, nn = rebin(ec, a.bin_km, 600.0)
        xi_e, z_e = cov_landmarks(dd, cc, ec['C0'])
        fmax = a.fit_max_km if a.fit_max_km > 0 else float(np.clip(z_e, 30, 100))
        m = dd <= fmax
        df, cf = dd[m], cc[m]
        res = {'scheme': scheme, 'seed': seed, 'n_data': int(len(tr)), 'mean_removed': mu,
               'empirical': {'C0': ec['C0'], 'C_first_bin': float(cc[0]), 'd_first_bin_km': float(dd[0]),
                             'xi_km': xi_e, 'first_zero_km': z_e, 'bin_km': a.bin_km},
               'fit_range_km': fmax, 'models': {}}
        # dense distance grid for reporting model curves / landmarks
        dgrid = np.arange(3001) * 0.05   # 0..150 km, same nodes as make_table(...,150,0.05)

        # ---- TR model 4 (strict, n>=2160) and COVFIT-like (alpha*eps + TR4)
        bank = LegendreBank(df, nmax=NBANK)
        E = legendre_sum(df / R_EARTH, eps['eps'], int(eps['n'][0]))

        def fit_tr(D, with_eps):
            T, trunc = bank.tr_cov(1.0, D)
            if with_eps:
                M = np.c_[E, T]
                coef, rn = nnls(M, cf)
                return rn ** 2, coef, trunc
            A = max(0.0, (T @ cf) / (T @ T))
            return float(np.sum((A * T - cf) ** 2)), np.array([0.0, A]), trunc

        for name, we in [('tr4', False), ('covfit', True)]:
            grid = np.geomspace(0.2, 40, 41)
            sse = [fit_tr(D, we)[0] for D in grid]
            k = int(np.argmin(sse))
            lo, hi = grid[max(0, k - 1)], grid[min(len(grid) - 1, k + 1)]
            D = minimize_scalar(lambda D: fit_tr(D, we)[0], bounds=(lo, hi), method='bounded',
                                options={'xatol': 1e-3}).x
            sse, coef, trunc = fit_tr(D, we)
            p = {'A': float(coef[1]), 'depth_km': float(D), 'R_B_km': R_EARTH - float(D),
                 'B': 24.0, 'nmin': 2160, 'series_truncated': bool(trunc)}
            if we:
                p.update({'alpha': float(coef[0]), 'eps_file': os.path.abspath(eps_file)})
            tab = make_table(name, p, dmax_km=150.0, step_km=0.05)
            cg = tab['c']
            xi, z0 = model_landmarks(dgrid, cg)
            n_, s_ = tr_degree_variances(p['A'], D)
            entry = {'params': p, 'C0_model': float(cg[0]), 'xi_km': xi, 'first_zero_km': z0,
                     'sse': sse, 'rms_misfit': float(np.sqrt(sse / len(df))),
                     'implied_nugget_var': ec['C0'] - float(cg[0]),
                     'tr4_part_var': float(s_.sum()), 'n_terms': int(len(n_))}
            if we:
                entry['ggm_err_part_var'] = float(coef[0] * eps['eps'].sum())
            res['models'][name] = entry
            res['models'][name]['_curve'] = cg

        # ---- GM2 and Hirvonen
        for name, f, p0, keys in [('gm2', gm2_cov, [cf[0], 2.0], ('C0', 'alpha_km')),
                                  ('hirvonen', hirvonen_cov, [cf[0], 3.0], ('C0', 'd0_km'))]:
            pp, _ = curve_fit(f, df, cf, p0=p0, bounds=([0, 0.01], [1e4, 1e3]))
            cg = f(dgrid, *pp)
            xi, z0 = model_landmarks(dgrid, cg)
            sse = float(np.sum((f(df, *pp) - cf) ** 2))
            res['models'][name] = {'params': dict(zip(keys, map(float, pp))), 'C0_model': float(pp[0]),
                                   'xi_km': xi, 'first_zero_km': z0, 'sse': sse,
                                   'rms_misfit': float(np.sqrt(sse / len(df))),
                                   'implied_nugget_var': ec['C0'] - float(pp[0]), '_curve': cg}
        curves = {k: v.pop('_curve') for k, v in res['models'].items()}
        tag = f'{scheme}_{seed}' + ('_trainonly' if a.train_only else '')
        np.savez(os.path.join(od, f'cov_{tag}.npz'), d_emp=dd, c_emp=cc, n_emp=nn, C0=ec['C0'],
                 dgrid=dgrid, **{f'model_{k}': v for k, v in curves.items()})
        dump_json(res, os.path.join(od, f'cov_{tag}.json'))
        msg = ' | '.join(f"{k}: C0={v['C0_model']:.2f} xi={v['xi_km']:.2f} rms={v['rms_misfit']:.3f}"
                         for k, v in res['models'].items())
        print(f"[{tag}] n={len(tr)} mu={mu:.3f} C0emp={ec['C0']:.3f} C(bin1)={cc[0]:.2f} xi_emp={xi_e:.2f} "
              f"zero_emp={z_e:.1f} fit<= {fmax:.1f} km | {msg} | {time.time()-t0:.0f}s", flush=True)

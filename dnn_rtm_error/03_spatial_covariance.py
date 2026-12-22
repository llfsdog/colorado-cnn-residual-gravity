#!/usr/bin/env python
"""Step 3: empirical isotropic (cross-)covariance of the DNN-RTM error vs spherical distance,
plus a moving-window (CNN-scale) test of spatially coherent error against a permutation null.

Covariance: C(d) = sum_{i!=j, d_ij in bin} (a_i - mean a)(b_j - mean b) / N_pairs, with d the
great-circle distance on a sphere of R = 6371 km. Pair sums are obtained exactly (all pairs) via
weighted cKDTree.count_neighbors on 3-D Cartesian coordinates with arc->chord converted bin edges.
"""
import json
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common.paths import RESULTS  # noqa: E402
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.optimize import curve_fit

RES = str(RESULTS / 'dnn_rtm_error')
R = 6371.0


def xyz(lon, lat):
    lo, la = np.radians(lon), np.radians(lat)
    return np.c_[R * np.cos(la) * np.cos(lo), R * np.cos(la) * np.sin(lo), R * np.sin(la)]


def chord(d_arc):
    return 2 * R * np.sin(np.asarray(d_arc) / (2 * R))


def cov_function(P, a, b, edges):
    """Return (centres, pair counts, C_ab per bin) excluding self pairs; edges in km (arc)."""
    tree = cKDTree(P)
    a = a - a.mean(); b = b - b.mean()
    r = chord(edges)
    ones = np.ones(len(a))
    cnt = tree.count_neighbors(tree, r, weights=(ones, ones), cumulative=True).astype(float)
    s = tree.count_neighbors(tree, r, weights=(a, b), cumulative=True)
    # remove self pairs (distance 0 <= every edge)
    cnt -= len(a); s -= np.sum(a * b)
    n_bin = np.diff(cnt); s_bin = np.diff(s)
    with np.errstate(invalid='ignore', divide='ignore'):
        C = s_bin / n_bin
    # mean pair distance per bin is approximated by bin centre
    return 0.5 * (edges[1:] + edges[:-1]), n_bin, C


def half_length(d, C, C0):
    """First distance where C falls to C0/2 (linear interpolation); NaN if never."""
    target = 0.5 * C0
    prev_d, prev_c = 0.0, C0
    for di, ci in zip(d, C):
        if np.isfinite(ci) and ci <= target:
            return prev_d + (target - prev_c) * (di - prev_d) / (ci - prev_c)
        if np.isfinite(ci):
            prev_d, prev_c = di, ci
    return np.nan


def fit_exp_nugget(d, C, n, dmax=100):
    m = (d <= dmax) & np.isfinite(C) & (n > 0)
    f = lambda x, c1, L: c1 * np.exp(-x / L)
    p, _ = curve_fit(f, d[m], C[m], p0=[C[m][0], 10.0], sigma=1 / np.sqrt(n[m]), maxfev=20000,
                     bounds=([0, 0.1], [np.inf, 1000]))
    return p  # c1 (spatially correlated variance), L (km)


def window_mean_test(P, e, radii, n_perm=20, seed=0):
    """std of the neighbourhood mean of e within radius r (self excluded) vs. a spatial-permutation null."""
    tree = cKDTree(P)
    rng = np.random.default_rng(seed)
    out = []
    for r in radii:
        nb = tree.query_ball_point(P, chord(r), workers=24)
        lens = np.array([len(x) for x in nb])
        idx = np.concatenate(nb).astype(np.int64)
        own = np.repeat(np.arange(len(P)), lens)
        keep = idx != own
        idx, own = idx[keep], own[keep]
        cnt = np.bincount(own, minlength=len(P)).astype(float)

        def wstd(v):
            m = np.bincount(own, weights=v[idx], minlength=len(P)) / np.maximum(cnt, 1)
            return np.std(m[cnt > 0]), m
        s_obs, m_obs = wstd(e)
        s_null = np.array([wstd(rng.permutation(e))[0] for _ in range(n_perm)])
        out.append({'radius_km': r, 'mean_neighbours': cnt.mean(), 'std_windowmean_obs': s_obs,
                    'std_windowmean_null_mean': s_null.mean(), 'std_windowmean_null_p95': np.percentile(s_null, 95),
                    'var_fraction_obs': s_obs ** 2 / e.var(),
                    'excess_var_fraction': (s_obs ** 2 - s_null.mean() ** 2) / e.var()})
        print(out[-1])
    return pd.DataFrame(out)


def main():
    t20 = pd.read_csv(os.path.join(RES, 'error_table_test20k.csv'))
    tun = pd.read_csv(os.path.join(RES, 'error_table_unsampled100k.csv'))
    t120 = pd.concat([t20, tun], ignore_index=True)
    edges_fine = np.r_[np.arange(0, 20.01, 1.0), np.arange(22, 100.01, 2.0)]  # 119k set: lags to 100 km (cost ~ r^2)
    edges_20k = np.r_[np.arange(0, 100.01, 2.0), np.arange(110, 300.01, 10.0)]
    summary = {}
    for tag, t, edges in [('test20k', t20, edges_20k), ('all120k', t120, edges_fine)]:
        P = xyz(t.lon.values, t.lat.values)
        rows = {}
        for name, a, b in [('e_e', t.e, t.e), ('dg_dg', t.dg_true, t.dg_true), ('dh_dh', t.dh, t.dh),
                           ('e_dg', t.e, t.dg_true), ('e_dh', t.e, t.dh), ('abse_abse', t.e.abs(), t.e.abs())]:
            d, n, C = cov_function(P, a.values.astype(float), b.values.astype(float), edges)
            rows[name] = C
        df = pd.DataFrame({'d_km': d, 'n_pairs': n, **rows})
        df.to_csv(os.path.join(RES, f'covariance_{tag}.csv'), index=False, float_format='%.6g')
        s = {}
        for name, key in [('e', 'e_e'), ('dg_true', 'dg_dg'), ('dh', 'dh_dh')]:
            C0 = t[name].values.var()
            Cn = df[key].values
            c1, L = fit_exp_nugget(df.d_km.values, Cn, df.n_pairs.values)
            s[name] = {'C0': C0, 'C_first_bin': Cn[0], 'first_bin_centre_km': df.d_km.values[0],
                       'C_first_over_C0': Cn[0] / C0, 'half_length_empirical_km': half_length(df.d_km.values, Cn, C0),
                       'exp_fit_c1': c1, 'exp_fit_L_km': L, 'exp_fit_nugget': C0 - c1,
                       'exp_fit_correlated_fraction': c1 / C0, 'exp_fit_half_length_km': L * np.log(2)}
        # normalised cross-correlation at short lags
        s['cross_e_dg_first_bin_corr'] = df.e_dg.values[0] / np.sqrt(t.e.var() * t.dg_true.var())
        s['cross_e_dh_first_bin_corr'] = df.e_dh.values[0] / np.sqrt(t.e.var() * t.dh.var())
        summary[tag] = s
        print(tag, json.dumps(s, indent=1, default=float))
        wm = window_mean_test(P, t.e.values, [5, 10, 20, 33.4],
                              n_perm=20 if tag == 'test20k' else 5)
        wm.to_csv(os.path.join(RES, f'window_mean_test_{tag}.csv'), index=False, float_format='%.5g')
    json.dump(summary, open(os.path.join(RES, 'covariance_summary.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()

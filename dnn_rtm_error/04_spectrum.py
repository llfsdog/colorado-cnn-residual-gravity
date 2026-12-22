#!/usr/bin/env python
"""Step 4: radially averaged power spectra of the DNN-RTM error and of the RTM signal.

Method (scattered points -> regular grid -> 2-D FFT):
 1. Cell-average the point values onto a regular lon/lat grid over 35-40N, 110-102W
    (0.05 deg cells for the 119,494-point set; 0.10 deg for the 20,000-point test set).
    Empty cells are filled by linear (then nearest) interpolation of the cell means.
 2. Convert cell sizes to km at 37.5N, remove mean and best-fit plane, apply a 2-D Tukey window (alpha=0.2).
 3. 2-D FFT; PSD normalised so that its integral over wavenumber equals the windowed field variance (Parseval).
 4. Average in rings of |k| (cycles/km); band variances are sums of the 2-D PSD over the ring
    (i.e. variance contributed by the band). Magnitude-squared coherence between e and dg_true and
    between e and (h - ref) is ring-averaged from the cross-spectra.
Cell averaging is a low-pass filter applied identically to e and dg_true; uncorrelated (nugget)
error within a cell is averaged down and cannot be resolved spectrally (quantified as 'resolved fraction').
"""
import json
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common.paths import RESULTS  # noqa: E402
import numpy as np, pandas as pd
from scipy.interpolate import griddata
from scipy.signal.windows import tukey

RES = str(RESULTS / 'dnn_rtm_error')
LON0, LON1, LAT0, LAT1 = -110.0, -102.0, 35.0, 40.0
KM_DEG = 111.195
BANDS = [(0, 18.5), (18.5, 67), (67, 200), (200, np.inf)]  # km; 18.5 km = 40,000 km / 2160 (RTM/GGM join), 67 km = 0.6 deg


def cell_grid(t, col, cell):
    nx, ny = int(round((LON1 - LON0) / cell)), int(round((LAT1 - LAT0) / cell))
    j = np.clip(((t.lon.values - LON0) / cell).astype(int), 0, nx - 1)
    i = np.clip(((t.lat.values - LAT0) / cell).astype(int), 0, ny - 1)
    k = i * nx + j
    n = np.bincount(k, minlength=nx * ny)
    s = np.bincount(k, weights=t[col].values, minlength=nx * ny)
    g = np.full(nx * ny, np.nan); g[n > 0] = s[n > 0] / n[n > 0]
    g = g.reshape(ny, nx)
    yy, xx = np.mgrid[0:ny, 0:nx]
    m = np.isfinite(g)
    if (~m).any():
        fill = griddata((yy[m], xx[m]), g[m], (yy[~m], xx[~m]), method='linear')
        g[~m] = fill
        m2 = np.isfinite(g)
        if (~m2).any():
            g[~m2] = griddata((yy[m2], xx[m2]), g[m2], (yy[~m2], xx[~m2]), method='nearest')
    # sampling-noise variance of a cell mean: within-cell variance / n, averaged over cells with n >= 2.
    # Sub-cell signal sampled at random points aliases into the grid as (approximately) white noise.
    ss = np.bincount(k, weights=t[col].values ** 2, minlength=nx * ny)
    ok = n >= 2
    wvar = (ss[ok] - s[ok] ** 2 / n[ok]) / (n[ok] - 1)
    noise_var = float(np.mean(wvar / n[ok]))
    return g, n.reshape(ny, nx), noise_var


def prep(g, dx, dy):
    ny, nx = g.shape
    y, x = np.mgrid[0:ny, 0:nx]
    A = np.c_[np.ones(g.size), x.ravel(), y.ravel()]
    coef, *_ = np.linalg.lstsq(A, g.ravel(), rcond=None)
    r = g - (A @ coef).reshape(g.shape)
    w = np.outer(tukey(ny, 0.2), tukey(nx, 0.2))
    return r * w, np.mean(w ** 2)


def spectra(fields, dx, dy, noise=None, nbins=28):
    ny, nx = next(iter(fields.values())).shape
    F, wn = {}, None
    for k, g in fields.items():
        r, wn = prep(g, dx, dy)
        F[k] = np.fft.fft2(r)
    kx = np.fft.fftfreq(nx, dx); ky = np.fft.fftfreq(ny, dy)
    KX, KY = np.meshgrid(kx, ky); K = np.hypot(KX, KY)
    dk = (1 / (nx * dx)) * (1 / (ny * dy))
    norm = dx * dy / (nx * ny) / wn  # PSD [unit^2 km^2]; sum(PSD)*dk = variance
    P = {k: (np.abs(v) ** 2) * norm for k, v in F.items()}
    knyq = min(0.5 / dx, 0.5 / dy)
    kmin = 1 / min(nx * dx, ny * dy)
    edges = np.logspace(np.log10(kmin), np.log10(knyq), nbins + 1)
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (K >= a) & (K < b)
        row = {'k_lo': a, 'k_hi': b, 'k_c': np.sqrt(a * b), 'lambda_km': 1 / np.sqrt(a * b), 'n_modes': int(m.sum())}
        for k in P:
            row[f'P_{k}'] = P[k][m].mean()
            if noise is not None:
                row[f'Pnoise_{k}'] = noise[k] * dx * dy  # white-noise PSD level
                row[f'Pcorr_{k}'] = row[f'P_{k}'] - row[f'Pnoise_{k}']
        for k1, k2 in [('e', 'dg'), ('e', 'dh'), ('dg', 'dh')]:
            cr = np.sum(F[k1][m] * np.conj(F[k2][m]))
            row[f'coh2_{k1}_{k2}'] = np.abs(cr) ** 2 / (np.sum(np.abs(F[k1][m]) ** 2) * np.sum(np.abs(F[k2][m]) ** 2))
            row[f'corr_{k1}_{k2}'] = np.real(cr) / np.sqrt(np.sum(np.abs(F[k1][m]) ** 2) * np.sum(np.abs(F[k2][m]) ** 2))
        rows.append(row)
    ring = pd.DataFrame(rows)
    # band variances (wavelength bands); K==0 removed by detrending anyway
    lam = np.where(K > 0, 1 / np.where(K > 0, K, 1), np.inf)
    band = []
    for lo, hi in BANDS:
        m = (lam >= lo) & (lam < hi) & (K > 0) & (K <= knyq * np.sqrt(2))
        row = {'band_km': f'{lo}-{hi}'}
        for k in P:
            row[f'var_{k}'] = P[k][m].sum() * dk
            if noise is not None:
                row[f'varnoise_{k}'] = noise[k] * m.sum() / K.size  # white noise spread evenly over all modes
                row[f'varcorr_{k}'] = row[f'var_{k}'] - row[f'varnoise_{k}']
        band.append(row)
    band = pd.DataFrame(band)
    for k in P:
        band[f'frac_{k}'] = band[f'var_{k}'] / band[f'var_{k}'].sum()
    band['err_over_signal_var'] = band.var_e / band.var_dg
    band['err_over_signal_rms'] = np.sqrt(band.err_over_signal_var)
    if noise is not None:
        band['err_over_signal_var_corr'] = band.varcorr_e / band.varcorr_dg
        band['err_over_signal_rms_corr'] = np.sqrt(band.err_over_signal_var_corr.clip(lower=0))
    return ring, band, knyq


def main():
    t20 = pd.read_csv(os.path.join(RES, 'error_table_test20k.csv'))
    tun = pd.read_csv(os.path.join(RES, 'error_table_unsampled100k.csv'))
    t120 = pd.concat([t20, tun], ignore_index=True)
    out = {}
    for tag, t, cell in [('all120k_0p05deg', t120, 0.05), ('test20k_0p10deg', t20, 0.10)]:
        dx = cell * KM_DEG * np.cos(np.radians(37.5)); dy = cell * KM_DEG
        fields, counts, noise = {}, None, {}
        for key, col in [('e', 'e'), ('dg', 'dg_true'), ('dh', 'dh')]:
            fields[key], counts, noise[key] = cell_grid(t, col, cell)
        np.savez_compressed(os.path.join(RES, f'grids_{tag}.npz'), **fields, counts=counts, cell=cell)
        ring, band, knyq = spectra(fields, dx, dy, noise)
        ring.to_csv(os.path.join(RES, f'spectrum_ring_{tag}.csv'), index=False, float_format='%.6g')
        band.to_csv(os.path.join(RES, f'spectrum_bands_{tag}.csv'), index=False, float_format='%.6g')
        info = {'cell_deg': cell, 'dx_km': dx, 'dy_km': dy, 'nyquist_wavelength_km': 1 / knyq,
                'empty_cell_fraction': float(np.mean(counts == 0)), 'mean_points_per_cell': float(counts.mean()),
                'var_e_points': float(t.e.var()), 'var_e_grid': float(np.var(fields['e'])),
                'resolved_fraction_e': float(np.var(fields['e']) / t.e.var()),
                'cell_noise_var_e': noise['e'], 'cell_noise_var_dg': noise['dg'], 'cell_noise_var_dh': noise['dh'],
                'resolved_fraction_e_noisecorr': float((np.var(fields['e']) - noise['e']) / t.e.var()),
                'resolved_fraction_dg_noisecorr': float((np.var(fields['dg']) - noise['dg']) / t.dg_true.var()),
                'var_dg_points': float(t.dg_true.var()), 'var_dg_grid': float(np.var(fields['dg'])),
                'resolved_fraction_dg': float(np.var(fields['dg']) / t.dg_true.var()),
                'grid_corr_e_dg': float(np.corrcoef(fields['e'].ravel(), fields['dg'].ravel())[0, 1]),
                'grid_corr_e_dh': float(np.corrcoef(fields['e'].ravel(), fields['dh'].ravel())[0, 1])}
        out[tag] = info
        print(tag, json.dumps(info, indent=1))
        print(band.to_string(float_format=lambda v: f'{v:.4g}'))
        print(ring[['lambda_km', 'n_modes', 'P_e', 'Pnoise_e', 'P_dg', 'Pnoise_dg', 'corr_e_dg', 'corr_e_dh']].to_string(float_format=lambda v: f'{v:.3g}'))
    json.dump(out, open(os.path.join(RES, 'spectrum_summary.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

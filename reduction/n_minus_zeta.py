#!/usr/bin/env python3
"""Geoid-quasigeoid separation N - zeta at the 59,303 Colorado gravity stations (Section II-A-3).

  N - zeta  ~=  dg_B * H / gamma_bar                      (Heiskanen & Moritz 1967, Eq. 8-102)
  dg_FA     =  g - gamma_0(phi) + 0.3086 H                (conventional free-air anomaly; H = NGS
                                                           orthometric height, gamma_0 = WGS84
                                                           Somigliana on the ellipsoid)
  dg_B      =  dg_FA - 2 pi G rho H,  rho = 2670 kg/m^3   (simple Bouguer anomaly, 0.1119 mGal/m)
  gamma_bar =  gamma_0 - 0.1543 H                          (mean normal gravity between ellipsoid
                                                           and H; 0.3086/2 mGal/m)
Induced gravity effect: 0.3086 * (N - zeta) mGal (free-air gradient times the height error that
results from using h = H + zeta instead of h = H + N).

Also: DEM consistency at the stations (MERIT_2017R1 3", MERIT_2160), terrain descriptors,
correlations. Writes $CRG_RESULTS/reduction/n_minus_zeta_stations.csv and n_minus_zeta_summary.txt.
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import merit_io  # noqa: E402
from common.paths import DATA, RESULTS  # noqa: E402

HERE = str(RESULTS / 'reduction')
G_NEWTON = 6.67430e-11
RHO = 2670.0
BOUGUER = 2 * np.pi * G_NEWTON * RHO * 1e5      # mGal per m  (0.11197)


def gamma0_wgs84(lat):
    ge, k, e2 = 9.7803253359, 0.001931851353, 0.00669437999014
    s2 = np.sin(np.radians(lat)) ** 2
    return ge * (1 + k * s2) / np.sqrt(1 - e2 * s2) * 1e5   # mGal


def st(x):
    x = np.asarray(x)
    return (f'mean={x.mean():+.4f} std={x.std():.4f} min={x.min():+.4f} '
            f'p1={np.percentile(x, 1):+.4f} median={np.median(x):+.4f} p99={np.percentile(x, 99):+.4f} '
            f'max={x.max():+.4f}')


def main():
    out_lines = []

    def P(s=''):
        print(s)
        out_lines.append(s)

    os.makedirs(HERE, exist_ok=True)
    g = np.loadtxt(DATA / 'gravity' / 'Colorado_gravity_data.dat')
    lat, lon, H, gobs = g[:, 0], g[:, 1] - 360.0, g[:, 2], g[:, 3]
    zeta = np.loadtxt(DATA / 'ggm' / 'Colorado_obsrvd_points_height_anomaly.txt')[:, 3]
    h = np.loadtxt(DATA / 'ggm' / 'caculate_points_ell_h.dat')[:, 2]
    smp = pd.read_csv(DATA / 'sample.csv')

    g0 = gamma0_wgs84(lat)
    dFA = gobs - g0 + 0.3086 * H
    # cross-check with the free-air anomaly file (WGS84, -0.3086 H), if supplied
    fa_path = DATA / 'gravity' / 'Colorado_free_air_anomaly.txt'
    fa_file = np.loadtxt(fa_path, comments='#')[:, 5] if fa_path.exists() else None
    dB = dFA - BOUGUER * H
    gbar = g0 - 0.1543 * H
    nz = dB * H / gbar                 # metres (mGal*m/mGal)
    eff = 0.3086 * nz                  # mGal

    P('=== N - zeta at the 59,303 NGS stations (H&M 1967 Eq. 8-102) ===')
    if fa_file is not None:
        P(f'free-air anomaly dg_FA = g - gamma0_WGS84(phi) + 0.3086 H ; max|dg_FA - Colorado_free_air_anomaly.txt col6| = '
          f'{np.abs(dFA - fa_file).max():.2e} mGal')
    P(f'2*pi*G*rho = {BOUGUER:.5f} mGal/m (rho=2670 kg/m^3, G=6.67430e-11)')
    P(f'H [m]            : {st(H)}')
    P(f'zeta [m] (GrafLab EIGEN-6C4 0-2190): {st(zeta)}')
    P(f'dg_FA [mGal]     : {st(dFA)}')
    P(f'dg_B  [mGal]     : {st(dB)}')
    P(f'N - zeta [m]     : {st(nz)}')
    P(f'|N - zeta| > 0.3 m: {np.mean(np.abs(nz) > 0.3) * 100:.1f}% ; > 0.5 m: {np.mean(np.abs(nz) > 0.5) * 100:.2f}% ;'
      f' > 0.7 m: {np.mean(np.abs(nz) > 0.7) * 100:.2f}%')
    P(f'0.3086*(N-zeta) [mGal]: {st(eff)}')
    P('  sign: h_used = H + zeta = h_true - (N - zeta); g_2159 evaluated too low by (N-zeta) when N-zeta>0,')
    P('  i.e. error in res_g = -[g_2159(h_used) - g_2159(h_true)] ~= -0.3086*(N-zeta) (normal free-air gradient)')
    for q in (50, 90, 99):
        P(f'  |0.3086(N-zeta)| percentile {q}: {np.percentile(np.abs(eff), q):.4f} mGal')

    # ---- DEM consistency + terrain descriptors ----
    la3, lo3, Z3 = merit_io.merit3_mosaic(lat.min() - 0.05, lat.max() + 0.05, lon.min() - 0.05, lon.max() + 0.05)
    dem = merit_io.interp(la3, lo3, Z3, lat, lon)
    rough = merit_io.local_std(la3, lo3, Z3, lat, lon, half=5)   # 11x11 x 3" ~ 0.9 x 0.75 km
    la2, lo2, Z2 = merit_io.merit2160_mosaic(lat.min() - 0.1, lat.max() + 0.1, lon.min() - 0.1, lon.max() + 0.1)
    ref = merit_io.interp(la2, lo2, Z2, lat, lon, method='cubic')
    del Z3
    rtm_elev = dem - ref
    P('')
    P('=== Station heights vs MERIT (orthometric, EGM96) at the stations (bilinear 3") ===')
    P(f'H - DEM [m]      : {st(H - dem)}')
    P(f'h - DEM [m]      : {st(h - dem)}   (ellipsoidal h = H + zeta against the orthometric DEM)')
    P(f'H - REF(MERIT_2160) [m]: {st(H - ref)}')
    P(f'h below REF (harmonic-correction branch in TGF): {np.mean(h < ref) * 100:.2f}% of stations; '
      f'H below REF: {np.mean(H < ref) * 100:.2f}%')
    P(f'h below DEM: {np.mean(h < dem) * 100:.1f}% ; H below DEM: {np.mean(H < dem) * 100:.1f}%')
    P(f'RTM elevation DEM-REF [m]: {st(rtm_elev)}')
    P(f'roughness (std of 3" DEM, 11x11) [m]: {st(rough)}')

    P('')
    P('=== Correlations of N - zeta (Pearson r / Spearman rho) ===')
    feats = {
        'H': H,
        'DEM-REF (RTM elevation)': rtm_elev,
        '|DEM-REF|': np.abs(rtm_elev),
        'roughness (local std)': rough,
        'dg_B': dB,
        'rtm_ga (labels, at H)': smp['rtm_ga'].values,
        'res_g (labels)': smp['res_g'].values,
    }
    for k, v in feats.items():
        P(f'  corr(N-zeta, {k:28s}) r={np.corrcoef(nz, v)[0, 1]:+.3f}  rho={spearmanr(nz, v)[0]:+.3f}')
    # partial view: variability of N-zeta not explained by H alone
    A = np.column_stack([np.ones_like(H), H, H ** 2])
    resid = nz - A @ np.linalg.lstsq(A, nz, rcond=None)[0]
    P(f'  N-zeta after removing a quadratic in H: std={resid.std():.4f} m ; '
      f'corr with roughness r={np.corrcoef(resid, rough)[0, 1]:+.3f}, with DEM-REF r={np.corrcoef(resid, rtm_elev)[0, 1]:+.3f}')

    # ---- alternative using station-height bands ----
    P('')
    P('=== N - zeta by height band ===')
    for lo_, hi_ in [(0, 1500), (1500, 2000), (2000, 2500), (2500, 3000), (3000, 3500), (3500, 5000)]:
        m = (H >= lo_) & (H < hi_)
        if m.any():
            P(f'  H {lo_:4d}-{hi_:4d} m: n={m.sum():6d}  N-zeta mean={nz[m].mean():+.3f} m  '
              f'min={nz[m].min():+.3f}  0.3086(N-zeta) mean={eff[m].mean():+.3f} mGal')

    pd.DataFrame({'latitude': lat, 'longitude': lon, 'H': H, 'h_used': h, 'zeta': zeta,
                  'dg_FA': dFA, 'dg_B': dB, 'N_minus_zeta': nz, 'grav_effect_mGal': eff,
                  'N_est': zeta + nz, 'h_HplusN': H + zeta + nz,
                  'DEM_MERIT3s': dem, 'REF_MERIT2160': ref, 'roughness': rough}).to_csv(
        os.path.join(HERE, 'n_minus_zeta_stations.csv'), index=False, float_format='%.6f')
    with open(os.path.join(HERE, 'n_minus_zeta_summary.txt'), 'w') as f:
        f.write('\n'.join(out_lines) + '\n')


if __name__ == '__main__':
    main()

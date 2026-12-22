#!/usr/bin/env python3
"""Build the station table sample.csv (training labels) from the source files.

    res_g = g - g_2159 - rtm_ga

  g        observed gravity, Colorado_gravity_data.dat col4 (mGal)
  g_2159   GrafLab gravity (Gravity_sa), EIGEN-6C4 d/o 0-2159, evaluated at the ellipsoidal
           height h = H + zeta (caculate_points_ell_h_g_sa_n2159_lon_249_259_lat_34_41.txt col4)
  rtm_ga   RTM gravity effect from TGF (col7 of the TGF output: lon lat H N xi eta dg), --rtm,
           computed at the orthometric station height H relative to MERIT / MERIT_2160
  height   ellipsoidal height h = H + zeta (caculate_points_ell_h.dat col3); --height-out ortho
           writes the NGS orthometric H instead
  normal_gravity  WGS84 Somigliana (ge=9.7803253359, k=0.001931851353,
           e2=0.00669437999014) - 0.3086*height  [mGal]. Not used by the CNN pipeline.
  RTM      auxiliary column carried along for compatibility of the table layout (not used as a
           label or input); copied from --rtm-column-from if given, otherwise NaN.

--rtm-height {ortho,ell} declares the height at which the RTM file was evaluated (ortho for the
labels; ell only for the height-sensitivity check). The script checks it against the RTM file's col3
(and checks lon/lat row alignment) and aborts on mismatch.

Usage
  python build_labels.py --out sample.csv [--rtm FILE] [--rtm-height ortho] [--rtm-column-from CSV]
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common.paths import DATA  # noqa: E402

SRC = dict(
    grav=DATA / 'gravity' / 'Colorado_gravity_data.dat',
    zeta=DATA / 'ggm' / 'Colorado_obsrvd_points_height_anomaly.txt',
    ellh=DATA / 'ggm' / 'caculate_points_ell_h.dat',
    g2159=DATA / 'ggm' / 'caculate_points_ell_h_g_sa_n2159_lon_249_259_lat_34_41.txt',
)
RTM_H = DATA / 'rtm' / 'W110N35_dg.dat'
COLS = ['latitude', 'longitude', 'height', 'g', 'normal_gravity', 'rtm_ga', 'g_2159', 'res_g', 'RTM']


def normal_gravity_wgs84(lat_deg, height):
    ge, k, e2 = 9.7803253359, 0.001931851353, 0.00669437999014
    s2 = np.sin(np.radians(lat_deg)) ** 2
    return ge * (1 + k * s2) / np.sqrt(1 - e2 * s2) * 1e5 - 0.3086 * height


def iterative_3sigma(x, thr=3.0):
    """Same rule as common.spatial_split.remove_outliers_iteratively."""
    s = pd.Series(x)
    while True:
        z = (s - s.mean()) / s.std()
        bad = np.abs(z) > thr
        if not bad.any():
            return s
        s = s[~bad]


def build(rtm_file, rtm_height='ortho', height_out='ell', rtm_column_from=None):
    g = np.loadtxt(SRC['grav'])
    zeta = np.loadtxt(SRC['zeta'])
    e = np.loadtxt(SRC['ellh'])
    g2 = np.loadtxt(SRC['g2159'])
    r = np.loadtxt(rtm_file)
    n = g.shape[0]
    for name, arr in [('zeta', zeta), ('ellh', e), ('g2159', g2), ('rtm', r)]:
        if arr.shape[0] != n:
            sys.exit(f'row count mismatch: {name} has {arr.shape[0]} rows, gravity file {n}')

    lat, lon360, H, gobs = g[:, 0], g[:, 1], g[:, 2], g[:, 3]
    lon = lon360 - 360.0
    h = e[:, 2]

    # ---- consistency checks between sources (row alignment + height definitions) ----
    chk = {}
    chk['zeta file lat/lon/H vs gravity file'] = max(np.abs(zeta[:, 0] - lat).max(),
                                                     np.abs(zeta[:, 1] - lon360).max(),
                                                     np.abs(zeta[:, 2] - H).max())
    chk['h file - (H+zeta) [m] (h file has 7 sig. digits)'] = np.abs(h - (H + zeta[:, 3])).max()
    chk['g2159 file lat/lon/h vs h file'] = max(np.abs(g2[:, 0] - e[:, 0]).max(),
                                                np.abs(g2[:, 1] - e[:, 1]).max(),
                                                np.abs(g2[:, 2] - h).max())
    rlon = r[:, 0].copy()
    rlon[rlon > 180] -= 360
    chk['RTM file lon/lat vs stations [deg]'] = max(np.abs(rlon - lon).max(), np.abs(r[:, 1] - lat).max())
    href = h if rtm_height == 'ell' else H
    chk[f'RTM file col3 - {rtm_height} height [m]'] = np.abs(r[:, 2] - href).max()
    for k, v in chk.items():
        print(f'  check: {k}: max abs = {v:.3g}')
    if chk['RTM file lon/lat vs stations [deg]'] > 1e-4:
        sys.exit('RTM file rows are not aligned with the stations')
    if chk[f'RTM file col3 - {rtm_height} height [m]'] > 0.05:
        sys.exit(f'RTM file col3 does not match the declared --rtm-height {rtm_height}')

    height = h if height_out == 'ell' else H
    df = pd.DataFrame({
        'latitude': np.round(lat, 8),      # cosmetic: avoid -107.03666999999999
        'longitude': np.round(lon, 8),
        'height': height,
        'g': gobs,
        'normal_gravity': normal_gravity_wgs84(lat, height),
        'rtm_ga': r[:, 6],
        'g_2159': g2[:, 3],
    })
    df['res_g'] = df['g'] - df['g_2159'] - df['rtm_ga']
    if rtm_column_from:
        aux = pd.read_csv(rtm_column_from)
        if len(aux) != n or np.abs(aux.latitude.values - lat).max() > 1e-6:
            sys.exit('--rtm-column-from table is not row-aligned with the stations')
        df['RTM'] = aux['RTM'].values
    else:
        df['RTM'] = np.nan
    return df[COLS]


def summarize(df, label):
    x = df['res_g']
    c = iterative_3sigma(x.values)
    print(f'  {label}: res_g all N={len(x)} mean={x.mean():.3f} std={x.std():.3f} | '
          f'after iterative 3-sigma N={len(c)} mean={c.mean():.3f} std={c.std():.3f} mGal')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rtm', default=str(RTM_H), help='TGF output (lon lat H N xi eta dg), 59,303 rows in station order')
    ap.add_argument('--rtm-height', choices=['ortho', 'ell'], default='ortho', help='height used in the RTM run')
    ap.add_argument('--height-out', choices=['ell', 'ortho'], default='ell',
                    help="value written to the 'height' column (default ell)")
    ap.add_argument('--rtm-column-from', default=None, help="table whose auxiliary 'RTM' column is carried over")
    ap.add_argument('--out', required=True, help='output CSV path')
    a = ap.parse_args()

    print(f'Building from RTM={a.rtm} (rtm-height={a.rtm_height}, height-out={a.height_out})')
    df = build(a.rtm, a.rtm_height, a.height_out, a.rtm_column_from)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f'  wrote {a.out}  ({len(df)} rows)')
    summarize(df, 'table')


if __name__ == '__main__':
    main()

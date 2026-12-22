#!/usr/bin/env python3
"""Sensitivity of the RTM and of the residual to the station height system (Section IV-G-1).

The labels use the RTM computed with TGF at the orthometric station height H, consistent with the
orthometric MERIT surfaces. This script compares it with the RTM computed at the ellipsoidal height
h = H + zeta, which would place the stations about |zeta| (18-20 m) below the modeled terrain:
  * difference RTM(h) - RTM(H): mean and standard deviation;
  * regression of the difference on zeta, against the Bouguer-slab gradient 4 pi G rho;
  * residual mean and standard deviation after iterative 3-sigma cleaning for both cases.

Inputs (read-only): $CRG_DATA/rtm/W110N35_dg.dat (TGF at H), $CRG_DATA/rtm/W110N35_dg_ell_h.dat
(TGF at h), $CRG_DATA/ggm/Colorado_obsrvd_points_height_anomaly.txt (zeta), $CRG_DATA/sample.csv.
Output: $CRG_RESULTS/reduction/rtm_height_sensitivity.txt
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common.paths import DATA, RESULTS  # noqa: E402

G_NEWTON = 6.67430e-11
RHO = 2670.0


def stats(d):
    return (f'mean={d.mean():+.4f} std={d.std():.4f} min={d.min():+.4f} max={d.max():+.4f}')


def iterative_3sigma(x, thr=3.0):
    s = pd.Series(x)
    while True:
        z = (s - s.mean()) / s.std()
        bad = np.abs(z) > thr
        if not bad.any():
            return s
        s = s[~bad]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rtm-H', default=str(DATA / 'rtm' / 'W110N35_dg.dat'))
    ap.add_argument('--rtm-h', default=str(DATA / 'rtm' / 'W110N35_dg_ell_h.dat'))
    ap.add_argument('--zeta', default=str(DATA / 'ggm' / 'Colorado_obsrvd_points_height_anomaly.txt'))
    ap.add_argument('--sample', default=str(DATA / 'sample.csv'))
    ap.add_argument('--out', default=str(RESULTS / 'reduction'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lines = []

    def P(s=''):
        print(s)
        lines.append(s)

    rH, rh = np.loadtxt(a.rtm_H), np.loadtxt(a.rtm_h)
    zeta = np.loadtxt(a.zeta)[:, 3]
    smp = pd.read_csv(a.sample)
    n = len(smp)
    assert len(rH) == len(rh) == len(zeta) == n
    assert max(np.abs(rH[:, 0] - rh[:, 0]).max(), np.abs(rH[:, 1] - rh[:, 1]).max()) < 1e-4, 'rows not aligned'
    assert np.abs(smp.rtm_ga.values - rH[:, 6]).max() < 1e-9, 'sample.csv rtm_ga is not the RTM at H'

    d = rh[:, 6] - rH[:, 6]
    P(f'height difference col3: h - H [m]: {stats(rh[:, 2] - rH[:, 2])}')
    P(f'RTM(h) - RTM(H) [mGal]: {stats(d)}')
    A = np.column_stack([np.ones(n), zeta])
    c = np.linalg.lstsq(A, d, rcond=None)[0]
    P(f'regression RTM(h) - RTM(H) = a + b*zeta: a={c[0]:+.4f} mGal, b={c[1]:.4f} mGal/m '
      f'(Bouguer slab 4*pi*G*rho = {4 * np.pi * G_NEWTON * RHO * 1e5:.4f} mGal/m, rho={RHO:.0f} kg/m^3)')
    res_H = smp.res_g.values
    res_h = res_H - d                      # res = g - g_2159 - RTM
    for lab, r in [('RTM at H (labels)', res_H), ('RTM at h', res_h)]:
        cl = iterative_3sigma(r)
        P(f'residual, {lab}: after iterative 3-sigma N={len(cl)} mean={cl.mean():.3f} std={cl.std():.3f} mGal')
    with open(os.path.join(a.out, 'rtm_height_sensitivity.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
